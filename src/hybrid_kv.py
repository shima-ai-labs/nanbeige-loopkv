"""Hybrid Sliding-Window KV Cache, Loop-KV Sharing, and Exact GQA Head Merging for Nanbeige4.3-3B.

Operates directly on a loaded `NanbeigeForCausalLM` instance (44 logical KV slots:
22 physical layers x 2 loops) without modifying the cached Hugging Face files.

Key correctness guarantees:
1. Tracks true `seen_tokens` independently of layer 0's truncated cache length
   (fixes the `past_key_values.get_seq_length()` RoPE / cache_position bug when
   layer 0 uses a sliding window).
2. Tracks exact absolute token positions `k_abs_pos` per cached slot so chunked
   prefill, attention sinks, and sliding windows are 100% exact.
3. Supports loop-KV sharing (e.g., loop 1 slot `22+l` reusing loop 0 slot `l`'s
   K/V tensor without allocating duplicate KV cache).
4. Supports exact globally-optimal activation-clustered GQA KV-head reduction
   (8 -> 4 via exact matching over 105 partitions; 8 -> 2 via exact bipartition
   over 35 partitions), jointly optimized across both loop passes.
"""

from __future__ import annotations

import itertools
import math
import types
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutputWithPast


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class HybridKVConfig:
    """Per-logical-slot KV policy for Nanbeige4.3-3B (default: 22 physical x 2 loops = 44 slots)."""

    num_physical_layers: int = 22
    num_loops: int = 2
    window_sizes: List[Optional[int]] = field(default_factory=lambda: [None] * 44)
    sink_tokens: int = 0
    shared_kv_from: List[Optional[int]] = field(default_factory=lambda: [None] * 44)

    @property
    def num_logical_layers(self) -> int:
        return self.num_physical_layers * self.num_loops

    def __post_init__(self) -> None:
        n = self.num_logical_layers
        if len(self.window_sizes) != n:
            raise ValueError(f"window_sizes must have length {n}, got {len(self.window_sizes)}")
        if len(self.shared_kv_from) != n:
            raise ValueError(f"shared_kv_from must have length {n}, got {len(self.shared_kv_from)}")
        for slot, src in enumerate(self.shared_kv_from):
            if src is not None and not (0 <= src < slot):
                raise ValueError(f"shared_kv_from[{slot}]={src} must satisfy 0 <= src < slot")
        for slot, w in enumerate(self.window_sizes):
            if w is not None and w <= self.sink_tokens:
                raise ValueError(f"window_size[{slot}]={w} must be > sink_tokens={self.sink_tokens}")

    @classmethod
    def all_global(cls, num_physical_layers: int = 22, num_loops: int = 2) -> "HybridKVConfig":
        n = num_physical_layers * num_loops
        return cls(
            num_physical_layers=num_physical_layers,
            num_loops=num_loops,
            window_sizes=[None] * n,
            sink_tokens=0,
            shared_kv_from=[None] * n,
        )

    @classmethod
    def from_global_slots(
        cls,
        global_slots: Sequence[int],
        window_size: int = 2048,
        sink_tokens: int = 0,
        shared_kv_from: Optional[List[Optional[int]]] = None,
        num_physical_layers: int = 22,
        num_loops: int = 2,
    ) -> "HybridKVConfig":
        n = num_physical_layers * num_loops
        gset = set(global_slots)
        windows: List[Optional[int]] = [None if i in gset else window_size for i in range(n)]
        shared = list(shared_kv_from) if shared_kv_from is not None else [None] * n
        return cls(
            num_physical_layers=num_physical_layers,
            num_loops=num_loops,
            window_sizes=windows,
            sink_tokens=sink_tokens,
            shared_kv_from=shared,
        )

    @classmethod
    def uniform_pattern(
        cls,
        global_every: int = 4,
        offset: int = 3,
        window_size: int = 2048,
        sink_tokens: int = 0,
        num_physical_layers: int = 22,
        num_loops: int = 2,
    ) -> "HybridKVConfig":
        n = num_physical_layers * num_loops
        gslots = [i for i in range(n) if (i % global_every) == (offset % global_every)]
        return cls.from_global_slots(
            gslots,
            window_size=window_size,
            sink_tokens=sink_tokens,
            num_physical_layers=num_physical_layers,
            num_loops=num_loops,
        )

    def global_slots(self) -> List[int]:
        """Slots that maintain their own global (unbounded) KV cache."""
        return [
            i for i in range(self.num_logical_layers)
            if self.shared_kv_from[i] is None and self.window_sizes[i] is None
        ]

    def summary_stats(self, num_kv_heads: int = 8, head_dim: int = 128) -> Dict[str, float]:
        """Analytical KV cache footprint in GiB for q4_0 (0.5625 B/elem) and bf16 (2 B/elem)."""
        n_global = 0
        n_local = 0
        n_shared = 0
        local_tok_sum = 0
        for i in range(self.num_logical_layers):
            if self.shared_kv_from[i] is not None:
                n_shared += 1
            elif self.window_sizes[i] is None:
                n_global += 1
            else:
                n_local += 1
                local_tok_sum += self.window_sizes[i]

        elems_per_tok_per_layer = 2 * num_kv_heads * head_dim
        out = {
            "global_slots": n_global,
            "local_slots": n_local,
            "shared_slots": n_shared,
            "kv_head_layers_global": n_global * num_kv_heads,
        }
        for label, ctx in (("128k", 131072), ("256k", 262144), ("512k", 524288)):
            total_elems = (n_global * ctx + local_tok_sum) * elems_per_tok_per_layer
            out[f"q4_0_gib_{label}"] = total_elems * (18.0 / 32.0) / (1024 ** 3)
            out[f"q8_0_gib_{label}"] = total_elems * (34.0 / 32.0) / (1024 ** 3)
            out[f"bf16_gib_{label}"] = total_elems * 2.0 / (1024 ** 3)
        return out


# ---------------------------------------------------------------------------
# True Bounded Hybrid Sliding-Window Cache
# ---------------------------------------------------------------------------

class HybridSlidingCache:
    """Per-slot bounded KV cache supporting global, sliding+sink, and loop-KV sharing.

    Unlike HF `DynamicCache`, `seen_tokens` is tracked explicitly so truncating layer 0
    to a sliding window never corrupts `position_ids` / `cache_position` for global layers.
    """

    def __init__(self, kv_config: HybridKVConfig):
        self.kv_config = kv_config
        n = kv_config.num_logical_layers
        # Each stored slot holds (k, v, abs_pos) where k/v are [B, H_kv, T, D] and abs_pos is [T] long
        self.keys: List[Optional[torch.Tensor]] = [None] * n
        self.values: List[Optional[torch.Tensor]] = [None] * n
        self.abs_pos: List[Optional[torch.Tensor]] = [None] * n
        self._seen_tokens: int = 0
        # Transient full-active K/V for the current chunk, used by loop-KV sharing slots
        self._chunk_active: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def reset_chunk(self) -> None:
        self._chunk_active.clear()

    def get_seq_length(self, layer_idx: Optional[int] = None) -> int:
        # Always report true seen tokens when layer_idx is omitted or 0 (matches HF forward assumption)
        if layer_idx is None:
            return self._seen_tokens
        return self._seen_tokens

    @property
    def seen_tokens(self) -> int:
        return self._seen_tokens

    def advance(self, n_tokens: int) -> None:
        self._seen_tokens += n_tokens

    def memory_bytes(self) -> int:
        total = 0
        for k, v in zip(self.keys, self.values):
            if k is not None:
                total += k.numel() * k.element_size()
            if v is not None:
                total += v.numel() * v.element_size()
        return total

    def slot_lengths(self) -> List[int]:
        return [0 if k is None else int(k.shape[-2]) for k in self.keys]

    def _evict(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        pos: torch.Tensor,
        window_size: Optional[int],
        sink_tokens: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if window_size is None or k.shape[-2] <= window_size:
            return k, v, pos
        recent_len = window_size - sink_tokens
        if sink_tokens <= 0:
            return k[:, :, -recent_len:, :].contiguous(), v[:, :, -recent_len:, :].contiguous(), pos[-recent_len:].contiguous()

        # Keep tokens with pos < sink_tokens OR in the last `recent_len` tokens (deduped)
        # Since pos is strictly increasing:
        sink_mask = pos < sink_tokens
        n_sink = int(sink_mask.sum().item())
        total = k.shape[-2]
        rec_start = max(n_sink, total - recent_len)
        if n_sink == 0:
            return k[:, :, rec_start:, :].contiguous(), v[:, :, rec_start:, :].contiguous(), pos[rec_start:].contiguous()
        k_out = torch.cat([k[:, :, :n_sink, :], k[:, :, rec_start:, :]], dim=-2).contiguous()
        v_out = torch.cat([v[:, :, :n_sink, :], v[:, :, rec_start:, :]], dim=-2).contiguous()
        pos_out = torch.cat([pos[:n_sink], pos[rec_start:]], dim=0).contiguous()
        return k_out, v_out, pos_out

    def append_and_get_active(
        self,
        slot: int,
        new_k: torch.Tensor,
        new_v: torch.Tensor,
        new_pos: torch.Tensor,
        store_for_sharing: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Append new chunk to `slot`, return active (k, v, abs_pos) for attention over this chunk,
        and evict stored KV down to `<= window_size` immediately after.
        Note: Caller computes attention using the returned tensors (which stay alive during attention).
        """
        old_k = self.keys[slot]
        old_v = self.values[slot]
        old_p = self.abs_pos[slot]

        if old_k is None:
            k_act, v_act, p_act = new_k, new_v, new_pos
        else:
            k_act = torch.cat([old_k, new_k], dim=-2)
            v_act = torch.cat([old_v, new_v], dim=-2)
            p_act = torch.cat([old_p, new_pos], dim=0)

        # Store transient full-active K/V for any downstream loop-KV-sharing consumer in this chunk
        if store_for_sharing:
            self._chunk_active[slot] = (k_act, v_act, p_act)

        # Evict immediately for the persistent cache (tensors returned as k_act/v_act remain valid)
        w = self.kv_config.window_sizes[slot]
        s = self.kv_config.sink_tokens
        k_keep, v_keep, p_keep = self._evict(k_act, v_act, p_act, w, s)
        self.keys[slot] = k_keep
        self.values[slot] = v_keep
        self.abs_pos[slot] = p_keep
        return k_act, v_act, p_act

    def get_shared_active(self, src_slot: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if src_slot in self._chunk_active:
            return self._chunk_active[src_slot]
        raise RuntimeError(f"Shared KV source slot {src_slot} was not computed in this chunk.")


# ---------------------------------------------------------------------------
# Mask & SDPA helpers
# ---------------------------------------------------------------------------

def _build_window_mask(
    q_pos: torch.Tensor,
    k_pos: torch.Tensor,
    window_size: Optional[int],
    sink_tokens: int,
) -> Optional[torch.Tensor]:
    """Return boolean mask [1, 1, Q, K] where True = attend, False = mask out.
    Returns None if every (q, k) pair is valid (single-token decode with already-evicted cache).
    """
    q_len = q_pos.shape[0]
    kv_len = k_pos.shape[0]
    # Fast path for single-token decode when cache is already evicted to <= window
    if q_len == 1:
        if window_size is None:
            return None
        # Check whether any key in k_pos falls outside the window for q_pos[0]
        qp = int(q_pos[0].item())
        kp_min = int(k_pos[0].item())
        recent_len = window_size - sink_tokens
        if kp_min > qp - recent_len:
            return None
        # With sinks, check the first non-sink token
        if sink_tokens > 0 and kv_len > sink_tokens:
            # Find first index where k_pos >= sink_tokens
            if int(k_pos[sink_tokens].item()) > qp - recent_len:
                return None

    qp_col = q_pos.unsqueeze(1)  # [Q, 1]
    kp_row = k_pos.unsqueeze(0)  # [1, K]
    mask = kp_row <= qp_col
    if window_size is not None:
        recent_len = window_size - sink_tokens
        in_window = kp_row > (qp_col - recent_len)
        if sink_tokens > 0:
            in_window = in_window | (kp_row < sink_tokens)
        mask = mask & in_window
    return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, Q, K]


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def _apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# ---------------------------------------------------------------------------
# Model patching (non-destructive, reversible)
# ---------------------------------------------------------------------------

def patch_nanbeige_hybrid_kv(model: nn.Module, kv_config: Optional[HybridKVConfig] = None) -> None:
    """Attach hybrid sliding-window KV & loop-KV-sharing support to a loaded NanbeigeForCausalLM.

    Stores controller state on `model.model._hybrid_kv_state` so configs can be swapped
    in microseconds without re-patching or reloading weights.
    """
    inner = model.model
    num_physical = len(inner.layers)
    num_loops = getattr(model.config, "num_loops", 2)
    if kv_config is None:
        kv_config = HybridKVConfig.all_global(num_physical_layers=num_physical, num_loops=num_loops)

    # Precompute which slots are referenced as a KV-sharing source
    def _build_sources(cfg: HybridKVConfig) -> set[int]:
        return {s for s in cfg.shared_kv_from if s is not None}

    state = {
        "config": kv_config,
        "sources": _build_sources(kv_config),
        "enabled": True,
        "record_attn_stats": False,
        "attn_stats": {},  # slot -> tensor [num_heads] mean outside-window mass
        "record_kv_acts": False,
        "kv_acts": {},  # physical_layer -> {"k": list[Tensor], "v": list[Tensor]}
        "window_for_stats": 2048,
        "stats_chunk_queries": 256,
        "flex_attn": None,
        "flex_block_mask": None,
        "flex_q_len": None,
    }
    inner._hybrid_kv_state = state

    def set_hybrid_kv_config(self_model, new_cfg: HybridKVConfig) -> None:
        st = self_model.model._hybrid_kv_state
        st["config"] = new_cfg
        st["sources"] = _build_sources(new_cfg)

    model.set_hybrid_kv_config = types.MethodType(set_hybrid_kv_config, model)

    # Patch each physical layer's attention forward
    for p_idx, decoder_layer in enumerate(inner.layers):
        attn = decoder_layer.self_attn
        if not hasattr(attn, "_orig_forward"):
            attn._orig_forward = attn.forward

        def make_patched_attn_forward(physical_idx: int):
            def patched_forward(
                self_attn,
                hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.LongTensor] = None,
                past_key_value=None,
                output_attentions: bool = False,
                use_cache: bool = False,
                cache_position: Optional[torch.LongTensor] = None,
                **kwargs,
            ):
                st = inner._hybrid_kv_state
                if not st["enabled"]:
                    return self_attn._orig_forward(
                        hidden_states=hidden_states,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        past_key_value=past_key_value,
                        output_attentions=output_attentions,
                        use_cache=use_cache,
                        cache_position=cache_position,
                        **kwargs,
                    )

                cfg: HybridKVConfig = st["config"]
                slot = kwargs.get("cache_layer_idx", physical_idx)
                src_slot = cfg.shared_kv_from[slot]
                w = cfg.window_sizes[slot]
                sink = cfg.sink_tokens
                bsz, q_len, _ = hidden_states.size()

                q = self_attn.q_proj(hidden_states).view(bsz, q_len, self_attn.num_heads, self_attn.head_dim).transpose(1, 2)
                cos, sin = self_attn.rotary_emb(q, position_ids)

                # Determine absolute query positions (1D tensor of length q_len)
                if cache_position is not None:
                    q_pos = cache_position.view(-1)
                elif position_ids is not None:
                    q_pos = position_ids[0].view(-1)
                else:
                    q_pos = torch.arange(q_len, device=hidden_states.device)

                if src_slot is not None:
                    # Loop-KV sharing: reuse K/V directly from `src_slot` (skip k_proj/v_proj & RoPE on K!)
                    q_rot = _apply_rotary_pos_emb(q, q[:, :1, :, :], cos, sin)[0]
                    if isinstance(past_key_value, HybridSlidingCache):
                        k_act, v_act, k_pos = past_key_value.get_shared_active(src_slot)
                    else:
                        k_act, v_act, k_pos = st["_transient_shared"][src_slot]
                else:
                    k = self_attn.k_proj(hidden_states).view(bsz, q_len, self_attn.num_key_value_heads, self_attn.head_dim).transpose(1, 2)
                    v = self_attn.v_proj(hidden_states).view(bsz, q_len, self_attn.num_key_value_heads, self_attn.head_dim).transpose(1, 2)

                    # Optionally collect pre-RoPE K/V activations (for exact GQA head clustering)
                    if st["record_kv_acts"]:
                        rec = st["kv_acts"].setdefault(physical_idx, {"k": [], "v": []})
                        # Subsample evenly to keep RAM/VRAM tiny
                        step = max(1, q_len // 512)
                        rec["k"].append(k[:, :, ::step, :].detach().float().cpu())
                        rec["v"].append(v[:, :, ::step, :].detach().float().cpu())

                    q_rot, k_rot = _apply_rotary_pos_emb(q, k, cos, sin)
                    is_source = slot in st["sources"]
                    if isinstance(past_key_value, HybridSlidingCache):
                        k_act, v_act, k_pos = past_key_value.append_and_get_active(
                            slot, k_rot, v, q_pos, store_for_sharing=is_source
                        )
                    else:
                        k_act, v_act, k_pos = k_rot, v, q_pos
                        if is_source:
                            st["_transient_shared"][slot] = (k_act, v_act, k_pos)

                # Training fast path: compiled block-sparse flex_attention for
                # sliding-window+sink layers (low memory at 8K+ sequences).
                flex_fn = st.get("flex_attn")
                use_flex = (
                    flex_fn is not None
                    and self_attn.training
                    and w is not None
                    and past_key_value is None
                    and q_len == st.get("flex_q_len")
                    and k_act.shape[-2] == q_len
                    and q_pos.numel() == q_len
                    and int(q_pos[0].item()) == 0
                )

                if use_flex:
                    k_rep = v_rep = None
                    attn_output = flex_fn(
                        q_rot, k_act, v_act,
                        block_mask=st["flex_block_mask"],
                        enable_gqa=True,
                    )
                else:
                    k_rep = _repeat_kv(k_act, self_attn.num_key_value_groups)
                    v_rep = _repeat_kv(v_act, self_attn.num_key_value_groups)

                    # Optionally record long-range attention mass outside `window_for_stats` (one forward pass!)
                    if st["record_attn_stats"] and bsz == 1 and q_len > st["window_for_stats"]:
                        ws = st["window_for_stats"]
                        q_tail = st["stats_chunk_queries"]
                        n_samples = min(q_tail, q_len - ws)
                        idxs = torch.linspace(ws, q_len - 1, steps=n_samples, device=q_rot.device).long()
                        q_sub = q_rot[:, :, idxs, :]
                        qp_sub = q_pos[idxs]
                        scores = torch.matmul(q_sub.float(), k_rep.float().transpose(-2, -1)) / math.sqrt(self_attn.head_dim)
                        causal = k_pos.unsqueeze(0) <= qp_sub.unsqueeze(1)
                        scores = scores.masked_fill(~causal.unsqueeze(0).unsqueeze(0), float("-inf"))
                        probs = F.softmax(scores, dim=-1)
                        outside = (k_pos.unsqueeze(0) <= (qp_sub.unsqueeze(1) - ws)).float()
                        outside_no_sink = ((k_pos.unsqueeze(0) <= (qp_sub.unsqueeze(1) - ws)) & (k_pos.unsqueeze(0) >= 16)).float()
                        mass_all = (probs * outside.unsqueeze(0).unsqueeze(0)).sum(dim=-1).mean(dim=-1).squeeze(0).cpu()
                        mass_nosink = (probs * outside_no_sink.unsqueeze(0).unsqueeze(0)).sum(dim=-1).mean(dim=-1).squeeze(0).cpu()
                        st["attn_stats"][slot] = {
                            "outside_mass": mass_all,
                            "outside_no_sink_mass": mass_nosink,
                        }
                        del scores, probs, outside, outside_no_sink

                    # Compute attention with exact causal + sliding (+ sink) mask
                    kv_len = k_rep.shape[-2]
                    use_is_causal = False
                    attn_mask = None
                    if w is None and past_key_value is None and q_len == kv_len and attention_mask is None:
                        use_is_causal = True
                    elif w is None and isinstance(past_key_value, HybridSlidingCache) and q_len == kv_len:
                        use_is_causal = True
                    else:
                        attn_mask = _build_window_mask(q_pos, k_pos, w, sink)

                    if attn_mask is not None and q_rot.device.type == "cuda":
                        q_rot = q_rot.contiguous()
                        k_rep = k_rep.contiguous()
                        v_rep = v_rep.contiguous()

                    if (use_is_causal and attn_mask is None
                            and self_attn.num_heads != self_attn.num_key_value_heads
                            and past_key_value is None):
                        # Native GQA causal SDPA (flash / memory-efficient kernel)
                        attn_output = F.scaled_dot_product_attention(
                            q_rot, k_act, v_act, is_causal=True, enable_gqa=True
                        )
                    else:
                        attn_output = F.scaled_dot_product_attention(
                            q_rot,
                            k_rep,
                            v_rep,
                            attn_mask=attn_mask,
                            dropout_p=self_attn.attention_dropout if self_attn.training else 0.0,
                            is_causal=use_is_causal,
                        )

                attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, self_attn.num_heads * self_attn.head_dim)
                attn_output = self_attn.o_proj(attn_output)
                return attn_output, None, past_key_value

            return patched_forward

        attn.forward = types.MethodType(make_patched_attn_forward(p_idx), attn)

    # Patch inner NanbeigeModel.forward to pass `cache_layer_idx` even when use_cache=False
    # AND to track true `seen_tokens` for HybridSlidingCache.
    if not hasattr(inner, "_orig_forward"):
        inner._orig_forward = inner.forward

    def patched_model_forward(
        self_inner,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        st = self_inner._hybrid_kv_state
        if not st["enabled"]:
            return self_inner._orig_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                cache_position=cache_position,
                **kwargs,
            )

        use_cache = use_cache if use_cache is not None else self_inner.config.use_cache
        return_dict = return_dict if return_dict is not None else self_inner.config.use_return_dict

        if inputs_embeds is None:
            inputs_embeds = self_inner.embed_tokens(input_ids)

        q_len = inputs_embeds.shape[1]
        num_loops_local = getattr(self_inner.config, "num_loops", 2)
        num_phys = len(self_inner.layers)

        if use_cache:
            if past_key_values is None:
                past_key_values = HybridSlidingCache(st["config"])
            elif not isinstance(past_key_values, HybridSlidingCache):
                raise TypeError(f"Expected HybridSlidingCache or None, got {type(past_key_values)}")
            past_key_values.reset_chunk()
            past_seen_tokens = past_key_values.seen_tokens
        else:
            past_seen_tokens = 0
            st["_transient_shared"] = {}

        if cache_position is None:
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + q_len, device=inputs_embeds.device
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        hidden_states = inputs_embeds
        all_hidden = () if output_hidden_states else None
        skip_norm = getattr(self_inner.config, "skip_loop_final_norm", False)

        for loop_idx in range(num_loops_local):
            loop_hidden = () if output_hidden_states else None
            for layer_idx, decoder_layer in enumerate(self_inner.layers):
                if output_hidden_states:
                    loop_hidden += (hidden_states,)
                slot = loop_idx * num_phys + layer_idx
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=None,
                    position_ids=position_ids,
                    past_key_value=past_key_values if use_cache else None,
                    output_attentions=False,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    cache_layer_idx=slot,
                )
                hidden_states = layer_outputs[0]
            if not skip_norm:
                hidden_states = self_inner.norm(hidden_states)
            if output_hidden_states:
                loop_hidden += (hidden_states,)
                all_hidden = loop_hidden

        if skip_norm:
            hidden_states = self_inner.norm(hidden_states)
            if output_hidden_states and all_hidden is not None:
                all_hidden = all_hidden[:-1] + (hidden_states,)

        if use_cache:
            past_key_values.advance(q_len)
            past_key_values.reset_chunk()
        else:
            st["_transient_shared"] = {}

        if not return_dict:
            return tuple(v for v in [hidden_states, past_key_values if use_cache else None, all_hidden] if v is not None)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden,
            attentions=None,
        )

    inner.forward = types.MethodType(patched_model_forward, inner)


def enable_flex_training_attention(model: nn.Module, seq_len: int) -> None:
    """Enable compiled block-sparse flex_attention for sliding-window training.

    Only active while the model is in train() mode, with a full prefill
    (past_key_value=None, q_len == flex_q_len, positions 0..seq_len-1).
    Eval/incremental decoding keeps using the exact dense/cache path.
    """
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask

    st = model.model._hybrid_kv_state
    cfg: HybridKVConfig = st["config"]
    windows = {int(w) for w in cfg.window_sizes if w is not None}
    if len(windows) != 1:
        raise ValueError(f"flex training path expects one sliding window size, got {sorted(windows)}")
    w = next(iter(windows))
    s = int(cfg.sink_tokens)
    recent = w - s
    if recent <= 0:
        raise ValueError(f"window {w} must be > sink_tokens {s}")

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & ((kv_idx > (q_idx - recent)) | (kv_idx < s))

    bm = create_block_mask(
        mask_mod, B=None, H=None, Q_LEN=int(seq_len), KV_LEN=int(seq_len), device="cuda"
    )
    st["flex_block_mask"] = bm
    st["flex_attn"] = torch.compile(flex_attention, fullgraph=True)
    st["flex_q_len"] = int(seq_len)


# ---------------------------------------------------------------------------
# Exact Activation-Clustered GQA KV-Head Reduction (8 -> 4 or 8 -> 2)
# ---------------------------------------------------------------------------

def backup_attention_weights(model: nn.Module) -> List[Dict[str, torch.Tensor]]:
    """Save CPU copies of original q/k/v/o projection weights for reversible GQA sweeps."""
    backups = []
    for layer in model.model.layers:
        a = layer.self_attn
        backups.append({
            "q": a.q_proj.weight.detach().cpu().clone(),
            "k": a.k_proj.weight.detach().cpu().clone(),
            "v": a.v_proj.weight.detach().cpu().clone(),
            "o": a.o_proj.weight.detach().cpu().clone(),
            "num_key_value_heads": a.num_key_value_heads,
            "num_key_value_groups": a.num_key_value_groups,
        })
    return backups


def restore_attention_weights(model: nn.Module, backups: List[Dict[str, torch.Tensor]]) -> None:
    """Restore original q/k/v/o projection weights saved by `backup_attention_weights`."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    for layer, b in zip(model.model.layers, backups):
        a = layer.self_attn
        a.num_key_value_heads = b["num_key_value_heads"]
        a.num_key_value_groups = b["num_key_value_groups"]
        for name, key in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("o_proj", "o")):
            w = b[key].to(device=device, dtype=dtype)
            lin = nn.Linear(w.shape[1], w.shape[0], bias=False, device=device, dtype=dtype)
            with torch.no_grad():
                lin.weight.copy_(w)
            setattr(a, name, lin)
    model.config.num_key_value_heads = backups[0]["num_key_value_heads"]


def _best_balanced_partition(sim_matrix: torch.Tensor, num_groups: int) -> List[List[int]]:
    """Find the globally optimal balanced partition of `n` heads into `num_groups` groups
    maximizing total intra-group cosine similarity.
    Exact brute-force for (n=8, g=4 -> 105 matchings) and (n=8, g=2 -> 35 bipartitions).
    """
    n = sim_matrix.shape[0]
    gsize = n // num_groups
    assert n % num_groups == 0

    best_score = -1e18
    best_groups: List[List[int]] = []

    if num_groups == 2 and gsize == 4:
        for comb in itertools.combinations(range(1, n), gsize - 1):
            g0 = (0,) + comb
            g1 = tuple(i for i in range(n) if i not in g0)
            s = sum(float(sim_matrix[i, j]) for grp in (g0, g1) for i, j in itertools.combinations(grp, 2))
            if s > best_score:
                best_score = s
                best_groups = [list(g0), list(g1)]
        return best_groups

    if num_groups == 4 and gsize == 2:
        def rec(remaining: List[int], chosen: List[List[int]], cur_score: float):
            nonlocal best_score, best_groups
            if not remaining:
                if cur_score > best_score:
                    best_score = cur_score
                    best_groups = [list(p) for p in chosen]
                return
            first = remaining[0]
            for idx in range(1, len(remaining)):
                partner = remaining[idx]
                next_rem = [remaining[k] for k in range(1, len(remaining)) if k != idx]
                chosen.append([first, partner])
                rec(next_rem, chosen, cur_score + float(sim_matrix[first, partner]))
                chosen.pop()

        rec(list(range(n)), [], 0.0)
        return best_groups

    # Fallback: contiguous grouping
    return [list(range(g * gsize, (g + 1) * gsize)) for g in range(num_groups)]


def _pairwise_head_cosine(acts: List[torch.Tensor]) -> torch.Tensor:
    """`acts` is a list of [B, H, T, D] float CPU tensors. Returns [H, H] mean cosine similarity."""
    parts = [t.permute(1, 0, 2, 3).reshape(t.shape[1], -1, t.shape[-1]) for t in acts]
    x = torch.cat(parts, dim=1)  # [H, N, D]
    x = F.normalize(x, dim=-1, eps=1e-6)
    # Mean token-wise cosine similarity between head i and head j:
    # sum_n <x_i,n, x_j,n> / N = einsum('ind,jnd->ij') / N
    sim = torch.einsum("ind,jnd->ij", x, x) / x.shape[1]
    return sim


def compress_gqa_heads(
    model: nn.Module,
    target_kv_heads: int,
    method: str = "mean",
    kv_acts: Optional[Dict[int, Dict[str, List[torch.Tensor]]]] = None,
    weight_k_v_ratio: float = 0.5,
) -> List[List[List[int]]]:
    """Reduce `num_key_value_heads` (8 -> 4 or 8 -> 2) across all physical layers.

    For `method == "cluster_act"`, finds the exact globally-optimal balanced partition
    of KV heads maximizing combined K+V activation cosine similarity across BOTH loops,
    permutes Q/K/V/O heads consistently, and averages each cluster's K/V projections.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    all_partitions: List[List[List[int]]] = []

    for p_idx, layer in enumerate(model.model.layers):
        a = layer.self_attn
        n_q = a.num_heads
        n_kv = a.num_key_value_heads
        hd = a.head_dim
        old_groups = n_q // n_kv
        if n_kv % target_kv_heads != 0:
            raise ValueError(f"Cannot reduce {n_kv} KV heads to {target_kv_heads}")
        merge_size = n_kv // target_kv_heads

        if method == "mean":
            groups = [list(range(g * merge_size, (g + 1) * merge_size)) for g in range(target_kv_heads)]
        elif method == "cluster_act":
            assert kv_acts is not None and p_idx in kv_acts, f"Missing kv_acts for layer {p_idx}"
            sim_k = _pairwise_head_cosine(kv_acts[p_idx]["k"])
            sim_v = _pairwise_head_cosine(kv_acts[p_idx]["v"])
            sim = weight_k_v_ratio * sim_k + (1.0 - weight_k_v_ratio) * sim_v
            groups = _best_balanced_partition(sim, target_kv_heads)
        else:
            raise ValueError(f"Unknown GQA compression method: {method}")

        all_partitions.append(groups)
        perm_kv = [h for grp in groups for h in grp]

        with torch.no_grad():
            in_dim = a.q_proj.weight.shape[1]
            # Reshape K, V: [n_kv, hd, in_dim]
            wk = a.k_proj.weight.detach().float().view(n_kv, hd, in_dim)
            wv = a.v_proj.weight.detach().float().view(n_kv, hd, in_dim)
            # Reshape Q: [n_kv, old_groups, hd, in_dim]
            wq = a.q_proj.weight.detach().float().view(n_kv, old_groups, hd, in_dim)
            # Reshape O: [hidden, n_kv, old_groups, hd]
            wo = a.o_proj.weight.detach().float().view(a.o_proj.weight.shape[0], n_kv, old_groups, hd)

            # Permute Q and O heads to match the KV cluster ordering
            idx_t = torch.tensor(perm_kv, device=wk.device, dtype=torch.long)
            wq_new = wq[idx_t].reshape(n_q * hd, in_dim).to(dtype=dtype, device=device)
            wo_new = wo[:, idx_t, :, :].reshape(wo.shape[0], n_q * hd).to(dtype=dtype, device=device)

            # Merge K and V weights per cluster (mean pooling)
            wk_list = [wk[grp].mean(dim=0) for grp in groups]
            wv_list = [wv[grp].mean(dim=0) for grp in groups]
            wk_new = torch.stack(wk_list, dim=0).reshape(target_kv_heads * hd, in_dim).to(dtype=dtype, device=device)
            wv_new = torch.stack(wv_list, dim=0).reshape(target_kv_heads * hd, in_dim).to(dtype=dtype, device=device)

            # Replace linear layers
            for name, w_tensor in (("q_proj", wq_new), ("k_proj", wk_new), ("v_proj", wv_new), ("o_proj", wo_new)):
                new_lin = nn.Linear(w_tensor.shape[1], w_tensor.shape[0], bias=False, device=device, dtype=dtype)
                new_lin.weight.copy_(w_tensor)
                setattr(a, name, new_lin)

            a.num_key_value_heads = target_kv_heads
            a.num_key_value_groups = n_q // target_kv_heads

    model.config.num_key_value_heads = target_kv_heads
    return all_partitions
