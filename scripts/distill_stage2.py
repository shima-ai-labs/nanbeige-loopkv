#!/usr/bin/env python3
"""Stage 2: Offline Self-Distillation for Nanbeige4.3-3B Hybrid Sliding KV (+ optional GQA 8->4 / 8->2).

Fits comfortably on a single RTX 5060 Ti 16 GB GPU by:
1. Caching unmodified full-KV teacher top-K logprobs (+ residual tail mass) offline to disk
   (so teacher and student never occupy VRAM simultaneously).
2. Training on sequences >= 4096 tokens (strictly > W=2048 so the student MUST route
   long-range dependencies through its global layers).
3. Using chunked `lm_head` + manual `grad_h` backward accumulation (never allocates full
   [B, 4096, 166144] fp32 logits).
4. Training full-rank `k_proj`/`v_proj` (tiny when GQA is 8->2 or 8->4!) + LoRA on
   `q_proj, o_proj, gate_proj, up_proj, down_proj` with `bitsandbytes.optim.AdamW8bit`,
   and merging everything cleanly back into standard BF16 `NanbeigeForCausalLM` weights.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as ckpt_fn
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hybrid_kv import (
    HybridKVConfig,
    HybridSlidingCache,
    compress_gqa_heads,
    patch_nanbeige_hybrid_kv,
)

MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Excluded from training so held-out eval stays strictly clean
EXCLUDED_PY = {"modeling_utils.py", "utils.py", "cache_utils.py"}


# ---------------------------------------------------------------------------
# LoRA Linear Wrapper (zero extra dependencies, exact merge into nn.Linear)
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        in_f, out_f = base.in_features, base.out_features
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((r, in_f), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        # Keep activations in native dtype (BF16) to cut activation VRAM in half;
        # master weights lora_A / lora_B remain fp32 for optimizer stability.
        xd = self.dropout(x)
        delta = F.linear(F.linear(xd, self.lora_A.to(xd.dtype)), self.lora_B.to(xd.dtype)) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        delta = (self.lora_B @ self.lora_A) * self.scaling
        self.base.weight.add_(delta.to(self.base.weight.dtype))
        self.base.weight.requires_grad_(False)
        return self.base


def apply_lora_and_unfreeze(
    model: nn.Module,
    lora_r: int = 32,
    lora_alpha: float = 64.0,
    train_kv_full: bool = True,
    lora_mlp: bool = True,
) -> List[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)

    trainable: List[nn.Parameter] = []
    for layer in model.model.layers:
        a = layer.self_attn
        if train_kv_full:
            for name in ("k_proj", "v_proj"):
                lin = getattr(a, name)
                lin.weight.requires_grad_(True)
                trainable.append(lin.weight)
        else:
            for name in ("k_proj", "v_proj"):
                wrapped = LoRALinear(getattr(a, name), r=lora_r, alpha=lora_alpha)
                setattr(a, name, wrapped)
                trainable.extend([wrapped.lora_A, wrapped.lora_B])

        for name in ("q_proj", "o_proj"):
            wrapped = LoRALinear(getattr(a, name), r=lora_r, alpha=lora_alpha)
            setattr(a, name, wrapped)
            trainable.extend([wrapped.lora_A, wrapped.lora_B])

        if lora_mlp:
            m = layer.mlp
            for name in ("gate_proj", "up_proj", "down_proj"):
                wrapped = LoRALinear(getattr(m, name), r=max(16, lora_r // 2), alpha=max(32.0, lora_alpha / 2))
                setattr(m, name, wrapped)
                trainable.extend([wrapped.lora_A, wrapped.lora_B])

    # Keep layernorms trainable (tiny!) to absorb distribution shifts after windowing/GQA merge
    for name, mod in model.named_modules():
        if "norm" in name.lower() and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
            mod.weight.requires_grad_(True)
            trainable.append(mod.weight)

    return trainable


def merge_all_lora(model: nn.Module) -> None:
    for layer in model.model.layers:
        for parent, names in (
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for name in names:
                mod = getattr(parent, name)
                if isinstance(mod, LoRALinear):
                    setattr(parent, name, mod.merge_to_linear())


# ---------------------------------------------------------------------------
# Training Corpus Builder (strictly disjoint from eval_tokens & NIAH test seeds)
# ---------------------------------------------------------------------------

def _make_synthetic_retrieval_seq(tokenizer, seq_len: int, rng: random.Random) -> List[int]:
    """Chat-templated AND raw multi-fact long-range retrieval placed strictly > W=2048 apart.
    Uses varied entity names/formats completely disjoint from the held-out Orion vault eval!
    """
    topics = [
        "Distributed consensus nodes exchange heartbeat messages across racks to detect transient packet drops before initiating leader election.",
        "Oceanographic buoys record salinity gradients and surface wind vectors to validate coupled atmosphere-ocean forecast simulations.",
        "Industrial robotics cells combine vision pose estimation with compliant torque control for precision fastener insertion tasks.",
        "Historical archivists digitized municipal zoning ledgers, indexing parcel boundaries against early railway right-of-way surveys.",
        "Semiconductor metrology teams measure thin-film thickness uniformity across wafer edges using spectroscopic ellipsometry sweeps.",
        "Urban forestry analysts monitor canopy density and soil compaction near stormwater bioswales during multi-year drought cycles.",
        "Biochemical assays track enzyme reaction kinetics across pH buffers to characterize competitive inhibitor binding affinities.",
        "Avionics verification engineers replay recorded bus telemetry through hardware-in-the-loop simulators under fault-injection schedules.",
    ]
    entities = ["Harbor", "Cypress", "Meridian", "Basalt", "Quarry", "Falcon", "Tundra", "Lantern", "Cobalt", "Summit", "Estuary", "Helix"]
    fields = ["serial code", "clearance PIN", "build hash", "gate identifier", "batch ticket", "license key"]

    # 70% chat-templated QA (keeps <think> / <|im_end|> / non-thinking formatting rock-solid!)
    if rng.random() < 0.70:
        ent = rng.choice(entities)
        fld = rng.choice(fields)
        code = f"{rng.randint(100000, 999999)}"
        if rng.random() < 0.5:
            fact = f" [LOG NOTE] The assigned {fld} for project {ent} is: {code}. "
        else:
            fact = f" [INTERNAL MEMO] Project {ent} uses {fld} {code} for deployment. "
        n_before = rng.randint(15, 75)
        before = " ".join(rng.choice(topics) for _ in range(n_before))
        # Ensure at least ~140 sentences (~2800+ tokens) AFTER the fact so it's strictly past W=2048!
        n_after = max(125, int((seq_len - 250) / 21) - n_before)
        after = " ".join(rng.choice(topics) for _ in range(n_after))
        doc = before + fact + after
        msgs = [
            {
                "role": "user",
                "content": (
                    f"Review the following document carefully.\n\n{doc}\n\n"
                    f"What is the exact {fld} for project {ent}? Reply with ONLY the digits."
                ),
            },
            {"role": "assistant", "content": code},
        ]
        ids = tokenizer.apply_chat_template(
            msgs, add_generation_prompt=False, enable_thinking=False, tokenize=True
        )
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        if len(ids) > 0 and isinstance(ids[0], list):
            ids = ids[0]
        seq = list(ids)
        if len(seq) > seq_len:
            # Trim excess from the MIDDLE of `after` so both the early fact and the final QA stay intact!
            overflow = len(seq) - seq_len
            keep_head = max(1200, min(1800, seq_len - 600))
            seq = seq[:keep_head] + seq[keep_head + overflow :]
        elif len(seq) < seq_len:
            pad_fill = tokenizer.encode(" " + rng.choice(topics), add_special_tokens=False)
            # Pad just before the end or at the very end
            while len(seq) < seq_len:
                seq.extend(pad_fill)
        return seq[:seq_len]

    n_facts = rng.randint(3, 5)
    fact_lines = []
    qa_lines = []
    tags = ["ALPHA", "BRAVO", "DELTA", "OMEGA", "ZETA", "KAPPA", "SIGMA", "THETA", "NOVA", "IRIS"]
    chosen_tags = rng.sample(tags, n_facts)
    for tag in chosen_tags:
        val = f"{rng.randint(1000, 9999)}-{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(10, 99)}"
        if rng.random() < 0.5:
            fact_lines.append(f"Registry entry {tag}: token_id = \"{val}\" (status: verified).")
            qa_lines.append(f"Question: What is token_id for registry entry {tag}? Answer: {val}.")
        else:
            fact_lines.append(f"const CONFIG_{tag} = \"{val}\"; // immutable service key")
            qa_lines.append(f"What is CONFIG_{tag}? It is \"{val}\".")

    parts = []
    for fl in fact_lines:
        filler = " ".join(rng.choice(topics) for _ in range(rng.randint(2, 5)))
        parts.append(filler + "\n" + fl + "\n")
    early_ids = tokenizer.encode("\n".join(parts), add_special_tokens=False)
    if len(early_ids) > 1800:
        early_ids = early_ids[:1800]

    mid_target = seq_len - len(early_ids) - 450
    mid_ids = []
    while len(mid_ids) < max(2200, mid_target):
        mid_ids.extend(tokenizer.encode(rng.choice(topics) + " ", add_special_tokens=False))
    mid_ids = mid_ids[: max(2200, mid_target)]

    rng.shuffle(qa_lines)
    late_ids = tokenizer.encode("\n\nSummary check:\n" + "\n".join(qa_lines) + "\n", add_special_tokens=False)
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    seq = bos + early_ids + mid_ids + late_ids
    if len(seq) < seq_len:
        pad_fill = tokenizer.encode(" " + rng.choice(topics), add_special_tokens=False)
        while len(seq) < seq_len:
            seq.extend(pad_fill)
    return seq[:seq_len]


def build_train_sequences(tokenizer, n_seqs: int, seq_len: int, seed: int = 1234) -> torch.Tensor:
    cache_path = RESULTS_DIR / f"train_seqs_n{n_seqs}_L{seq_len}_s{seed}.pt"
    if cache_path.exists():
        t = torch.load(cache_path, weights_only=True)
        if tuple(t.shape) == (n_seqs, seq_len):
            return t

    rng = random.Random(seed)
    n_synth = max(1, int(n_seqs * 0.35))
    n_code = max(1, int(n_seqs * 0.25))
    n_prose = n_seqs - n_synth - n_code

    print(f"Building training corpus: {n_seqs} seqs x {seq_len} tok "
          f"(prose={n_prose}, code={n_code}, synth_retrieval={n_synth})")

    # 1. Real prose from wikitext-2-raw-v1 TRAIN split (strictly disjoint from TEST eval!)
    prose_texts: List[str] = []
    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        for row in ds["text"]:
            if row and row.strip():
                prose_texts.append(row.strip())
    except Exception as e:
        print(f"[warn] wikitext train failed: {e}")

    # Stream extra diverse web/educational prose if available
    try:
        from datasets import load_dataset
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        for i, row in enumerate(ds_fw):
            if i >= 800:
                break
            txt = row.get("text", "")
            if len(txt) > 500:
                prose_texts.append(txt[:16000])
    except Exception as e:
        print(f"[warn] fineweb-edu stream skipped: {e}")

    rng.shuffle(prose_texts)
    prose_ids: List[int] = []
    for txt in prose_texts:
        prose_ids.extend(tokenizer.encode(txt + "\n\n", add_special_tokens=False))
        if len(prose_ids) >= (n_prose + 2) * seq_len:
            break

    # 2. Real Python code from installed packages (strictly excluding eval files!)
    code_files: List[Path] = []
    import torch as _t
    for pkg_root in (Path(_t.__file__).parent, Path(sys.executable).parent.parent / "lib"):
        if pkg_root.exists():
            for p in pkg_root.rglob("*.py"):
                if p.name in EXCLUDED_PY or "test" in p.name.lower():
                    continue
                if 2000 <= p.stat().st_size <= 80000:
                    code_files.append(p)
                    if len(code_files) >= 600:
                        break
        if len(code_files) >= 600:
            break
    rng.shuffle(code_files)
    code_ids: List[int] = []
    for p in code_files:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            code_ids.extend(tokenizer.encode(f"\n# {p.name}\n" + txt + "\n", add_special_tokens=False))
        except Exception:
            continue
        if len(code_ids) >= (n_code + 2) * seq_len:
            break

    seqs: List[List[int]] = []
    # Slice prose chunks
    if len(prose_ids) < n_prose * seq_len:
        prose_ids = (prose_ids * ((n_prose * seq_len) // max(1, len(prose_ids)) + 1))
    for i in range(n_prose):
        s = (i * seq_len) % max(1, len(prose_ids) - seq_len)
        seqs.append(prose_ids[s : s + seq_len])

    # Slice code chunks
    if len(code_ids) < n_code * seq_len:
        code_ids = (code_ids * ((n_code * seq_len) // max(1, len(code_ids)) + 1))
    for i in range(n_code):
        s = (i * seq_len) % max(1, len(code_ids) - seq_len)
        seqs.append(code_ids[s : s + seq_len])

    # Synthetic multi-fact long-range retrieval sequences
    for i in range(n_synth):
        seqs.append(_make_synthetic_retrieval_seq(tokenizer, seq_len, rng))

    rng.shuffle(seqs)
    tensor = torch.tensor(seqs, dtype=torch.long)
    torch.save(tensor, cache_path)
    return tensor


# ---------------------------------------------------------------------------
# Offline Teacher Top-K Logprob Cache (saves 7.8 GiB VRAM!)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def build_teacher_cache(
    train_seqs: torch.Tensor,
    cache_path: Path,
    topk: int = 32,
    lm_chunk: int = 256,
) -> None:
    """Run unmodified full-KV Nanbeige4.3-3B teacher once and save compact top-K logprobs
    + tail residual log-probability for every sequence.
    """
    n_seqs, seq_len = train_seqs.shape
    n_pos = seq_len - 1
    if cache_path.exists():
        meta = cache_path.with_suffix(".json")
        if meta.exists():
            m = json.loads(meta.read_text())
            if m.get("n_seqs") == n_seqs and m.get("seq_len") == seq_len and m.get("topk") == topk:
                print(f"Reusing existing teacher cache: {cache_path}")
                return

    print(f"\n--- Building offline teacher top-{topk} cache for {n_seqs} x {seq_len} tokens ---")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.eval()
    patch_nanbeige_hybrid_kv(model, HybridKVConfig.all_global())

    # Allocate flat CPU arrays: int32 idx [N, L-1, K], float16 logp [N, L-1, K], float16 rest_logp [N, L-1]
    all_idx = torch.empty((n_seqs, n_pos, topk), dtype=torch.int32)
    all_logp = torch.empty((n_seqs, n_pos, topk), dtype=torch.float16)
    all_rest = torch.empty((n_seqs, n_pos), dtype=torch.float16)

    t0 = time.perf_counter()
    for i in range(n_seqs):
        x = train_seqs[i : i + 1].cuda()
        h = model.model(input_ids=x, use_cache=False).last_hidden_state  # [1, L, H]
        for s in range(0, n_pos, lm_chunk):
            e = min(n_pos, s + lm_chunk)
            logits = model.lm_head(h[:, s:e, :]).squeeze(0).float()
            logp = F.log_softmax(logits, dim=-1)
            tv, ti = torch.topk(logp, k=topk, dim=-1)
            prob_sum = tv.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
            rest_lp = torch.log((1.0 - prob_sum).clamp(min=1e-7))
            all_idx[i, s:e] = ti.to(torch.int32).cpu()
            all_logp[i, s:e] = tv.to(torch.float16).cpu()
            all_rest[i, s:e] = rest_lp.to(torch.float16).cpu()
        del h
        if (i + 1) % 25 == 0 or (i + 1) == n_seqs:
            dt = time.perf_counter() - t0
            print(f"  teacher cached {i+1:4d}/{n_seqs} ({dt:.1f}s, {(i+1)/dt:.2f} seq/s)")

    torch.save({"idx": all_idx, "logp": all_logp, "rest_logp": all_rest}, cache_path)
    cache_path.with_suffix(".json").write_text(json.dumps({
        "n_seqs": n_seqs,
        "seq_len": seq_len,
        "topk": topk,
    }))
    sz_mb = cache_path.stat().st_size / (1024 ** 2)
    print(f"Saved teacher cache: {cache_path} ({sz_mb:.1f} MiB)")

    del model, all_idx, all_logp, all_rest
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Checkpoint-friendly student forward (supports gradient checkpointing)
# ---------------------------------------------------------------------------

def student_forward_hidden(model: nn.Module, input_ids: torch.Tensor, kv_cfg: HybridKVConfig) -> torch.Tensor:
    """Differentiable forward through Nanbeige's 2 loops with exact sliding-window mask
    and gradient checkpointing across all 44 logical steps.
    """
    inner = model.model
    x = inner.embed_tokens(input_ids)
    q_len = x.shape[1]
    device = x.device
    pos = torch.arange(q_len, device=device)
    position_ids = pos.unsqueeze(0)

    # Prebuild one sliding mask tensor per unique window_size
    mask_cache: Dict[Optional[int], Optional[torch.Tensor]] = {None: None}
    qp_col = pos.unsqueeze(1)
    kp_row = pos.unsqueeze(0)
    causal = kp_row <= qp_col
    for w in set(kv_cfg.window_sizes):
        if w is None or w >= q_len:
            mask_cache[w] = None
        else:
            recent_len = w - kv_cfg.sink_tokens
            in_win = kp_row > (qp_col - recent_len)
            if kv_cfg.sink_tokens > 0:
                in_win = in_win | (kp_row < kv_cfg.sink_tokens)
            mask_cache[w] = (causal & in_win).unsqueeze(0).unsqueeze(0)

    # Run 2 loops with gradient checkpointing
    num_phys = len(inner.layers)
    num_loops = getattr(inner.config, "num_loops", 2)
    skip_norm = getattr(inner.config, "skip_loop_final_norm", False)
    st = inner._hybrid_kv_state
    st["_transient_shared"] = {}

    for loop_idx in range(num_loops):
        for layer_idx, decoder_layer in enumerate(inner.layers):
            slot = loop_idx * num_phys + layer_idx
            w = kv_cfg.window_sizes[slot]
            s_src = kv_cfg.shared_kv_from[slot]
            is_src = slot in st["sources"]
            # Memory fix: checkpoint ALL layers except sources? Even better, checkpoint consumers too
            # while passing shared (k_src, v_src) tensor args directly so VRAM stays <11 GiB AND autograd is 100% exact!
            def make_fn(dl, sl, msk, src_slot):
                if src_slot is not None:
                    def _fn_cons(h_in, k_s, v_s, p_s):
                        st["_transient_shared"][src_slot] = (k_s, v_s, p_s)
                        return dl(
                            h_in,
                            attention_mask=msk,
                            position_ids=position_ids,
                            past_key_value=None,
                            output_attentions=False,
                            use_cache=False,
                            cache_position=pos,
                            cache_layer_idx=sl,
                        )[0]
                    return _fn_cons
                def _fn(h_in):
                    return dl(
                        h_in,
                        attention_mask=msk,
                        position_ids=position_ids,
                        past_key_value=None,
                        output_attentions=False,
                        use_cache=False,
                        cache_position=pos,
                        cache_layer_idx=sl,
                    )[0]
                return _fn

            if is_src:
                # Run self_attn directly so its shared (k_rot, v, q_pos) tensors stay attached
                # to the autograd graph (only ~8-16 MB per layer!), while checkpointing the huge
                # [1, L, 10752] MLP activations so peak VRAM stays <11 GiB!
                res = x
                h_norm = decoder_layer.input_layernorm(x)
                h_attn, _, _ = decoder_layer.self_attn(
                    hidden_states=h_norm,
                    attention_mask=mask_cache[w],
                    position_ids=position_ids,
                    past_key_value=None,
                    output_attentions=False,
                    use_cache=False,
                    cache_position=pos,
                    cache_layer_idx=slot,
                )
                x = res + h_attn
                def make_mlp_fn(dl):
                    def _mfn(t):
                        return t + dl.mlp(dl.post_attention_layernorm(t))
                    return _mfn
                x = ckpt_fn(make_mlp_fn(decoder_layer), x, use_reentrant=False)
            elif s_src is not None:
                k_s, v_s, p_s = st["_transient_shared"][s_src]
                x = ckpt_fn(make_fn(decoder_layer, slot, mask_cache[w], s_src), x, k_s, v_s, p_s, use_reentrant=False)
            else:
                x = ckpt_fn(make_fn(decoder_layer, slot, mask_cache[w], None), x, use_reentrant=False)
        if not skip_norm:
            x = inner.norm(x)
    if skip_norm:
        x = inner.norm(x)
    st["_transient_shared"] = {}
    return x


def chunked_kl_ce_backward(
    lm_head: nn.Module,
    h_student: torch.Tensor,  # [1, L, H], requires_grad=True
    targets: torch.Tensor,    # [L-1] long on CUDA
    t_idx: torch.Tensor,      # [L-1, K] int32 on CPU
    t_logp: torch.Tensor,     # [L-1, K] float16 on CPU
    t_rest: torch.Tensor,     # [L-1] float16 on CPU
    window_size: int = 2048,
    long_range_weight: float = 1.5,
    ce_weight: float = 0.08,
    lm_chunk: int = 256,
    grad_scale: float = 1.0,
) -> Tuple[float, float, float]:
    """Exact chunked forward-KL (top-K + residual tail mass) + CE loss with manual grad_h.
    Never materializes full [L, V] fp32 logits!
    """
    n_pos = targets.shape[0]
    device = h_student.device
    h_det = h_student.detach()
    grad_h = torch.zeros_like(h_det)

    # Position weights: emphasize positions past the sliding window!
    pos_idx = torch.arange(n_pos, device=device)
    w_pos = torch.where(pos_idx >= window_size, long_range_weight, 0.75)
    w_sum = w_pos.sum().item()

    total_kl = 0.0
    total_ce = 0.0

    for s in range(0, n_pos, lm_chunk):
        e = min(n_pos, s + lm_chunk)
        hc = h_det[:, s:e, :].clone().requires_grad_(True)
        logits = lm_head(hc).squeeze(0).float()  # [C, V]
        logp_s = F.log_softmax(logits, dim=-1)

        ti = t_idx[s:e].to(device=device, dtype=torch.long)
        tl = t_logp[s:e].to(device=device, dtype=torch.float32)
        tr = t_rest[s:e].to(device=device, dtype=torch.float32)
        wp = w_pos[s:e]

        # Top-K forward KL: sum_{k in topK} p_t(k) * (log p_t(k) - log p_s(k)) + p_rest * (log p_rest - log p_s_rest)
        pt = tl.exp()
        ls_top = logp_s.gather(dim=-1, index=ti)
        kl_top = (pt * (tl - ls_top)).sum(dim=-1)

        ps_top_sum = ls_top.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
        ls_rest = torch.log((1.0 - ps_top_sum).clamp(min=1e-7))
        pt_rest = tr.exp()
        kl_vec = kl_top + pt_rest * (tr - ls_rest)

        # Small CE anchor on ground-truth token
        tgt = targets[s:e]
        ce_vec = -logp_s.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)

        loss_c = ((kl_vec + ce_weight * ce_vec) * wp).sum() / w_sum
        (loss_c * grad_scale).backward()
        grad_h[:, s:e, :] = hc.grad

        total_kl += (kl_vec * wp).sum().item()
        total_ce += (ce_vec * wp).sum().item()
        del hc, logits, logp_s, kl_vec, ce_vec, loss_c

    # Backpropagate through student trunk using accumulated grad_h
    h_student.backward(grad_h)
    return total_kl / w_sum, total_ce / w_sum, (total_kl + ce_weight * total_ce) / w_sum


# ---------------------------------------------------------------------------
# Held-out Evaluation (reuses profile_stage1 helpers!)
# ---------------------------------------------------------------------------

def run_heldout_eval(model, tokenizer, kv_cfg: HybridKVConfig, tag: str) -> dict:
    from profile_stage1 import build_eval_tokens, eval_nll_and_kl, eval_niah
    model.eval()
    model.set_hybrid_kv_config(kv_cfg)
    tokens_16k = build_eval_tokens(tokenizer, 16384)
    m16 = eval_nll_and_kl(model, tokens_16k, teacher_logprobs_cpu=None, chunk_size=2048, eval_tail_only=1024, kv_config=kv_cfg)
    if isinstance(m16, tuple):
        m16 = m16[0]
    depths_5 = [0.05, 0.20, 0.40, 0.55, 0.70]
    n8 = eval_niah(model, tokenizer, 8192, depths_5)
    n16 = eval_niah(model, tokenizer, 16384, depths_5)
    print(f"  [EVAL {tag}] 16K PPL={m16['ppl']:.3f} NLL={m16['nll']:.4f} | "
          f"NIAH 8K={n8['hits']}/{n8['total']} 16K={n16['hits']}/{n16['total']}")
    return {"eval_16k_tail1k": m16, "niah_8k": n8, "niah_16k": n16}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--global-slots", required=True, help="Comma-separated slot indices in 0..43")
    ap.add_argument("--shared-kv", default="", help="Comma-separated dst:src pairs (e.g. 28:6,29:7)")
    ap.add_argument("--window-size", type=int, default=2048)
    ap.add_argument("--sink-tokens", type=int, default=16)
    ap.add_argument("--gqa-kv", type=int, default=8, choices=[2, 4, 8])
    ap.add_argument("--gqa-method", default="cluster_act", choices=["mean", "cluster_act"])
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--n-train-seqs", type=int, default=160)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-mlp", action="store_true")
    ap.add_argument("--ce-weight", type=float, default=0.05)
    ap.add_argument("--long-range-weight", type=float, default=1.5)
    ap.add_argument("--eval-32k", action="store_true")
    ap.add_argument("--skip-before-eval", action="store_true")
    ap.add_argument("--save-checkpoint", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    gslots = [int(x) for x in args.global_slots.split(",") if x.strip() != ""]
    shared_kv: List[Optional[int]] = [None] * 44
    if args.shared_kv.strip():
        for pair in args.shared_kv.split(","):
            dst_s, src_s = pair.strip().split(":")
            shared_kv[int(dst_s)] = int(src_s)
    kv_cfg = HybridKVConfig.from_global_slots(
        gslots, window_size=args.window_size, sink_tokens=args.sink_tokens, shared_kv_from=shared_kv
    )
    print(f"=== Stage 2 Self-Distillation: {args.name} ===")
    print(f"  global_slots={gslots} ({len(gslots)}/44), shared={args.shared_kv or 'none'}, W={args.window_size}, S={args.sink_tokens}, GQA={args.gqa_kv} ({args.gqa_method})")
    stats = kv_cfg.summary_stats(num_kv_heads=args.gqa_kv, head_dim=128)
    print(f"  KV @ 512K: q4_0={stats['q4_0_gib_512k']:.2f} GiB | q8_0={stats['q8_0_gib_512k']:.2f} GiB | bf16={stats['bf16_gib_512k']:.2f} GiB")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False, trust_remote_code=True)
    train_seqs = build_train_sequences(tokenizer, args.n_train_seqs, args.seq_len)

    tcache_path = RESULTS_DIR / f"teacher_cache_n{args.n_train_seqs}_L{args.seq_len}_k{args.topk}.pt"
    build_teacher_cache(train_seqs, tcache_path, topk=args.topk)
    tcache = torch.load(tcache_path, weights_only=True)
    t_idx_all, t_logp_all, t_rest_all = tcache["idx"], tcache["logp"], tcache["rest_logp"]

    # Load fresh student model
    print("\n--- Loading student model & applying patch ---")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    patch_nanbeige_hybrid_kv(model, kv_cfg)

    # If compressing GQA with activation clustering, capture K/V acts BEFORE merging!
    if args.gqa_kv < 8:
        kv_acts = None
        if args.gqa_method == "cluster_act":
            print("  Capturing calibration K/V activations (both loops) for exact GQA clustering...")
            st = model.model._hybrid_kv_state
            st["record_kv_acts"] = True
            st["kv_acts"] = {}
            model.set_hybrid_kv_config(HybridKVConfig.all_global())
            with torch.inference_mode():
                for i in range(min(4, args.n_train_seqs)):
                    _ = model.model(input_ids=train_seqs[i : i + 1].cuda(), use_cache=False)
            st["record_kv_acts"] = False
            kv_acts = st["kv_acts"]
            model.set_hybrid_kv_config(kv_cfg)
        parts = compress_gqa_heads(model, target_kv_heads=args.gqa_kv, method=args.gqa_method, kv_acts=kv_acts)
        print(f"  Compressed GQA 8 -> {args.gqa_kv} ({args.gqa_method})")
        del kv_acts
        torch.cuda.empty_cache()

    # Pre-distillation baseline
    if args.skip_before_eval:
        before_eval = None
    else:
        before_eval = run_heldout_eval(model, tokenizer, kv_cfg, tag=f"{args.name} BEFORE")

    # Apply LoRA + full-rank K/V (when GQA < 8)
    train_kv_full = args.gqa_kv < 8
    trainable = apply_lora_and_unfreeze(
        model,
        lora_r=args.lora_r,
        lora_alpha=float(args.lora_r * 2),
        train_kv_full=train_kv_full,
        lora_mlp=args.lora_mlp,
    )
    n_train_params = sum(p.numel() for p in trainable)
    print(f"  Trainable params: {n_train_params/1e6:.2f}M (train_kv_full={train_kv_full}, lora_r={args.lora_r}, lora_mlp={args.lora_mlp})")

    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    total_opt_steps = max(1, (args.epochs * args.n_train_seqs) // args.grad_accum)
    warmup_steps = max(5, int(0.08 * total_opt_steps))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    print(f"\n--- Training: {args.epochs} epoch(s), {args.n_train_seqs} seqs, grad_accum={args.grad_accum}, total_opt_steps={total_opt_steps} ---")
    model.train()
    history = []
    rng = random.Random(999)
    opt_step = 0
    t_start = time.perf_counter()
    accum_kl, accum_ce, accum_cnt = 0.0, 0.0, 0
    optimizer.zero_grad(set_to_none=True)

    for ep in range(args.epochs):
        order = list(range(args.n_train_seqs))
        rng.shuffle(order)
        for micro_idx, seq_i in enumerate(order):
            x = train_seqs[seq_i : seq_i + 1].cuda()
            targets = x[0, 1:].contiguous()

            h = student_forward_hidden(model, x, kv_cfg)
            kl_v, ce_v, _ = chunked_kl_ce_backward(
                model.lm_head,
                h,
                targets,
                t_idx_all[seq_i],
                t_logp_all[seq_i],
                t_rest_all[seq_i],
                window_size=args.window_size,
                long_range_weight=args.long_range_weight,
                ce_weight=args.ce_weight,
                lm_chunk=256,
                grad_scale=1.0 / args.grad_accum,
            )
            accum_kl += kl_v
            accum_ce += ce_v
            accum_cnt += 1
            del h

            if (micro_idx + 1) % args.grad_accum == 0 or (micro_idx + 1) == len(order):
                cur_lr = get_lr(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                mean_kl = accum_kl / accum_cnt
                mean_ce = accum_ce / accum_cnt
                elapsed = time.perf_counter() - t_start
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                history.append({"step": opt_step, "kl": round(mean_kl, 5), "ce": round(mean_ce, 5), "lr": cur_lr})
                if opt_step % 5 == 0 or opt_step == 1 or opt_step == total_opt_steps:
                    print(f"  step {opt_step:3d}/{total_opt_steps} | KL={mean_kl:.4f} CE={mean_ce:.4f} "
                          f"lr={cur_lr:.2e} | peak={peak_gb:.2f}G | {elapsed:.0f}s")
                accum_kl, accum_ce, accum_cnt = 0.0, 0.0, 0

    # Merge LoRA cleanly back into standard BF16 weights
    print("\n--- Merging LoRA & running post-distillation evaluation ---")
    del optimizer
    torch.cuda.empty_cache()
    merge_all_lora(model)
    after_eval = run_heldout_eval(model, tokenizer, kv_cfg, tag=f"{args.name} AFTER")

    if args.eval_32k:
        from profile_stage1 import eval_niah
        n32 = eval_niah(model, tokenizer, 32768, [0.10, 0.30, 0.50, 0.70])
        print(f"  [EVAL {args.name} 32K NIAH] {n32['hits']}/{n32['total']} ({n32['acc']*100:.0f}%) KV={n32['kv_mib']:.1f} MiB")
        after_eval["niah_32k"] = n32

    # Save JSON summary
    out_json = RESULTS_DIR / f"stage2_{args.name}.json"
    summary = {
        "args": vars(args),
        "global_slots": gslots,
        "shared_kv_from": shared_kv,
        "kv_stats": stats,
        "trainable_params": n_train_params,
        "before_eval": before_eval,
        "after_eval": after_eval,
        "history": history,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved Stage 2 report: {out_json}")

    # Optional: export clean merged HF checkpoint with sliding-window metadata in config.json
    if args.save_checkpoint:
        ckpt_dir = ROOT / "checkpoints" / args.name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.config.sliding_window = args.window_size
        model.config.sliding_window_sink_tokens = args.sink_tokens
        model.config.sliding_window_pattern = [w is not None for w in kv_cfg.window_sizes]
        model.config.shared_kv_from = shared_kv
        # Do NOT overwrite `layer_types` (transformers 5.x validates len(layer_types) == num_hidden_layers=22).
        model.config.hybrid_layer_types = [
            "sliding_attention" if (w is not None and shared_kv[i] is None)
            else ("shared_kv" if shared_kv[i] is not None else "full_attention")
            for i, w in enumerate(kv_cfg.window_sizes)
        ]
        # Restore clean unpatched save path
        model.model.forward = model.model._orig_forward
        for l in model.model.layers:
            l.self_attn.forward = l.self_attn._orig_forward
        # Save config, tokenizer, and weights directly with safetensors (avoids transformers 5.x
        # `_tied_weights_keys` list-vs-dict bug on NanbeigeForCausalLM!).
        from safetensors.torch import save_file as st_save_file
        model.config.save_pretrained(ckpt_dir)
        model.generation_config.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)
        sd = {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in model.state_dict().items()}
        st_save_file(sd, str(ckpt_dir / "model.safetensors"), metadata={"format": "pt"})
        del sd
        sz_gib = (ckpt_dir / "model.safetensors").stat().st_size / (1024 ** 3)
        print(f"Exported merged HF checkpoint to: {ckpt_dir} ({sz_gib:.2f} GiB model.safetensors)")


if __name__ == "__main__":
    main()
