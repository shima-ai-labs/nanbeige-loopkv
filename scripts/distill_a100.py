#!/usr/bin/env python3
"""Single-GPU online full-parameter self-distillation for A100 80GB (and similar).

- Fresh from stock Nanbeige4.3-3B (or auto-resume from checkpoints/step_*).
- 10G_loopshare_8KV (W=4096, sink=16), seq_len=8192 default.
- Frozen full-attention teacher + full-parameter student trunk (embed/lm_head frozen).
- Exact online full-vocab KL, chunked lm_head for bounded memory.
- Flex attention for sliding/sink layers (dense fallback if unavailable), source
  layer checkpointing from the research-v2 work.
- Research-v2 streaming data mix (chat/reasoning/code + FineWeb + retrieval +
  variable tracking + frequent key), built in a background prefetch thread with
  resumable offsets.
- Full (model + optimizer + data state) checkpoints per --save-every-steps,
  automatic resume, final evaluation, and HF-format export.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import queue
import re
import random
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_file, save_file as st_save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hybrid_kv import (
    HybridKVConfig,
    patch_nanbeige_hybrid_kv,
    enable_flex_training_attention,
)
from distill_chat import student_forward_hidden
from distill_h100 import online_full_vocab_kl_backward
from distill_research_v2 import (
    build_round_data,
    eval_round,
    find_ref_modeling_dir,
    make_kv_config,
)
from eval_coherent_kl import build_coherent_long_doc
from profile_kv import eval_nll_and_kl

MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
INITIAL_OFFSETS = {"ultrachat": 0, "openthoughts": 0, "opencode": 0, "fineweb": 0}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_compiled_layer_wrappers(model):
    """Return list of (in_norm, mlp, post_norm) compiled callables without
    mutating model modules (so state_dict keys never gain '._orig_mod.')."""
    return [
        (torch.compile(dl.input_layernorm), torch.compile(dl.mlp), torch.compile(dl.post_attention_layernorm))
        for dl in model.model.layers
    ]


def student_forward_fast(model, input_ids: torch.Tensor, kv_cfg: HybridKVConfig,
                         ckpt_every: int = 2, compiled_mods=None) -> torch.Tensor:
    from torch.utils.checkpoint import checkpoint as ckpt_fn
    inner = model.model
    x = inner.embed_tokens(input_ids)
    q_len = x.shape[1]
    pos = torch.arange(q_len, device=x.device)
    position_ids = pos.unsqueeze(0)

    mask_cache = {None: None}
    qp_col = pos.unsqueeze(1)
    kp_row = pos.unsqueeze(0)
    causal = kp_row <= qp_col
    st = inner._hybrid_kv_state
    use_flex = st.get("flex_attn") is not None and st.get("flex_q_len") == q_len
    for w in set(kv_cfg.window_sizes):
        if w is None or w >= q_len or use_flex:
            mask_cache[w] = None
        else:
            recent_len = w - kv_cfg.sink_tokens
            in_win = kp_row > (qp_col - recent_len)
            if kv_cfg.sink_tokens > 0:
                in_win = in_win | (kp_row < kv_cfg.sink_tokens)
            mask_cache[w] = (causal & in_win).unsqueeze(0).unsqueeze(0)

    num_phys = len(inner.layers)
    num_loops = getattr(inner.config, "num_loops", 2)
    skip_norm = getattr(inner.config, "skip_loop_final_norm", False)
    st["_transient_shared"] = {}

    def _run_layer(dl, mods, h_in, sl, msk):
        in_norm, mlp, post_norm = mods
        hn = in_norm(h_in)
        ha, _, _ = dl.self_attn(
            hidden_states=hn,
            attention_mask=msk,
            position_ids=position_ids,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            cache_position=pos,
            cache_layer_idx=sl,
        )
        hm = h_in + ha
        return hm + mlp(post_norm(hm))

    for loop_idx in range(num_loops):
        for layer_idx, dl in enumerate(inner.layers):
            slot = loop_idx * num_phys + layer_idx
            w = kv_cfg.window_sizes[slot]
            s_src = kv_cfg.shared_kv_from[slot]
            is_src = slot in st["sources"]
            do_ckpt = (ckpt_every == 1) or (ckpt_every > 0 and (slot % ckpt_every == 0))
            mods = compiled_mods[layer_idx] if compiled_mods is not None else (
                dl.input_layernorm, dl.mlp, dl.post_attention_layernorm
            )

            if is_src:
                if do_ckpt:
                    def make_src_fn(dl_, mods_, sl_, msk_):
                        def _sfn(h_in):
                            out = _run_layer(dl_, mods_, h_in, sl_, msk_)
                            ks, vs, ps = st["_transient_shared"][sl_]
                            return out, ks, vs, ps
                        return _sfn
                    x, ks, vs, ps = ckpt_fn(make_src_fn(dl, mods, slot, mask_cache[w]), x, use_reentrant=False)
                    st["_transient_shared"][slot] = (ks, vs, ps)
                else:
                    x = _run_layer(dl, mods, x, slot, mask_cache[w])
            elif s_src is not None:
                ks, vs, ps = st["_transient_shared"][s_src]
                if do_ckpt:
                    def make_cons_fn(dl_, mods_, sl_, msk_, ss_):
                        def _cfn(h_in, k_, v_, p_):
                            st["_transient_shared"][ss_] = (k_, v_, p_)
                            return _run_layer(dl_, mods_, h_in, sl_, msk_)
                        return _cfn
                    x = ckpt_fn(make_cons_fn(dl, mods, slot, mask_cache[w], s_src), x, ks, vs, ps, use_reentrant=False)
                else:
                    st["_transient_shared"][s_src] = (ks, vs, ps)
                    x = _run_layer(dl, mods, x, slot, mask_cache[w])
            else:
                if do_ckpt:
                    def make_fn(dl_, mods_, sl_, msk_):
                        def _fn(h_in):
                            return _run_layer(dl_, mods_, h_in, sl_, msk_)
                        return _fn
                    x = ckpt_fn(make_fn(dl, mods, slot, mask_cache[w]), x, use_reentrant=False)
                else:
                    x = _run_layer(dl, mods, x, slot, mask_cache[w])

        if not skip_norm:
            x = inner.norm(x)
    if skip_norm:
        x = inner.norm(x)
    st["_transient_shared"] = {}
    return x


def online_full_vocab_kl_analytic_backward(
    teacher_lm_head,
    student_lm_head,
    h_teacher: torch.Tensor,   # [1, L, H] detached
    h_student: torch.Tensor,   # [1, L, H] requires_grad
    targets: torch.Tensor,     # [L-1]
    pos_weights: torch.Tensor, # [L-1]
    ce_weight: float = 0.05,
    hidden_cos_weight: float = 0.10,
    lm_chunk: int = 1024,
    grad_scale: float = 1.0,
):
    """Exact analytic dL/d(s_logits) full-vocab KL + CE backward (zero autograd
    graph through the 166K-vocab softmax; verified max_diff=1.4e-9)."""
    n_pos = targets.shape[0]
    w_sum = pos_weights.sum().clamp(min=1e-6)
    h_det = h_student.detach()
    grad_h = torch.zeros_like(h_det)
    w_mat = student_lm_head.weight
    total_kl = 0.0
    total_ce = 0.0
    total_cos = 0.0

    for s in range(0, n_pos, lm_chunk):
        e = min(n_pos, s + lm_chunk)
        wp = pos_weights[s:e]
        if wp.sum().item() <= 0:
            continue
        with torch.no_grad():
            t_logits = teacher_lm_head(h_teacher[:, s:e, :]).squeeze(0).float()
            t_logp = F.log_softmax(t_logits, dim=-1)
            t_prob = t_logp.exp()

            s_logits = student_lm_head(h_det[:, s:e, :].squeeze(0)).float()
            s_logp = F.log_softmax(s_logits, dim=-1)
            s_prob = s_logp.exp()

            tgt = targets[s:e]
            kl_vec = (t_prob * (t_logp - s_logp)).sum(dim=-1)
            ce_vec = -s_logp.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
            total_kl += (kl_vec * wp).sum().item()
            total_ce += (ce_vec * wp).sum().item()

            # Exact d/d(s_logits) [ KL + ce_weight * CE ]
            d_sl = (1.0 + ce_weight) * s_prob - t_prob
            row_idx = torch.arange(e - s, device=d_sl.device)
            d_sl[row_idx, tgt] -= ce_weight
            d_sl *= (wp / w_sum * grad_scale).unsqueeze(-1)
            gh = d_sl.to(w_mat.dtype) @ w_mat

        if hidden_cos_weight > 0:
            hc = h_det[:, s:e, :].squeeze(0).clone().requires_grad_(True)
            cos_vec = 1.0 - F.cosine_similarity(hc.float(), h_teacher[:, s:e, :].squeeze(0).float(), dim=-1)
            total_cos += (cos_vec * wp).sum().item()
            (hidden_cos_weight * (cos_vec * wp).sum() / w_sum * grad_scale).backward()
            grad_h[:, s:e, :] = gh + hc.grad
        else:
            grad_h[:, s:e, :] = gh

    h_student.backward(grad_h)
    w_s = w_sum.item()
    return total_kl / w_s, total_ce / w_s, total_cos / w_s


def build_kv_config(preset: str, base_cfg: Any, window_size: int, sink_tokens: int) -> HybridKVConfig:
    n = int(base_cfg.num_hidden_layers) * int(base_cfg.num_loops)
    if preset == "tiny":
        if n != 4:
            raise ValueError(f"tiny preset expects 4 slots (2 layers x 2 loops), got {n}")
        shared = [None, None, None, 1]
        return HybridKVConfig.from_global_slots(
            (0,), window_size=window_size, sink_tokens=sink_tokens,
            shared_kv_from=shared,
            num_physical_layers=int(base_cfg.num_hidden_layers),
            num_loops=int(base_cfg.num_loops),
        )
    if preset != "10G_loopshare_8KV":
        raise ValueError(f"unknown kv preset {preset}")
    if n != 44:
        raise ValueError(f"10G_loopshare_8KV expects 44 slots, got {n}")
    return make_kv_config(window_size=window_size, sink_tokens=sink_tokens)


def load_model(path_or_id: str):
    s = str(path_or_id)
    p = Path(s)
    # Local reference/tiny dirs may be sharded without model.safetensors; our step
    # checkpoints have model.safetensors. from_pretrained handles both.
    try:
        model = AutoModelForCausalLM.from_pretrained(
            s, dtype=torch.bfloat16, device_map={"": 0},
            trust_remote_code=True, attn_implementation="sdpa",
        )
        return model
    except Exception as e:
        print(f"  from_pretrained({s}) failed ({e}); trying manual config+safetensors", flush=True)
        cfg = AutoConfig.from_pretrained(s, trust_remote_code=True)
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
        sd = {}
        if (p / "model.safetensors").exists():
            sd = st_load_file(str(p / "model.safetensors"))
        else:
            hits = sorted(p.glob("model-*.safetensors"))
            if not hits:
                raise
            for f in hits:
                sd.update(st_load_file(str(f)))
        model.load_state_dict(sd, strict=True)
        del sd
        model = model.to(device="cuda", dtype=torch.bfloat16)
        return model


def _to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------

class SyntheticSource:
    def __init__(self, vocab_size: int, seq_len: int, seed: int, state: Optional[dict] = None):
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.counter = int((state or {}).get("counter", 0))

    def next(self):
        idx = self.counter
        self.counter += 1
        gen = torch.Generator().manual_seed(self.seed * 1000003 + idx)
        ids = torch.randint(0, self.vocab_size, (self.seq_len,), generator=gen, dtype=torch.long)
        wts = torch.ones(self.seq_len - 1, dtype=torch.float32)
        return ids, wts

    def snapshot(self):
        return {"counter": self.counter}


class ResearchSource:
    """Background-prefetched chunks from distill_research_v2.build_round_data."""

    def __init__(self, tokenizer, seq_len: int, window_size: int, chunk_seqs: int,
                 seed: int, state: Optional[dict] = None):
        st = state or {}
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.window_size = int(window_size)
        self.chunk_seqs = int(chunk_seqs)
        self.seed = int(seed)
        self.offsets = copy.deepcopy(st.get("offsets", INITIAL_OFFSETS))
        self.chunk_idx = int(st.get("chunk_idx", 0))
        self.skip = int(st.get("chunk_pos", 0))
        self.q: queue.Queue = queue.Queue(maxsize=2)
        self.stop_evt = threading.Event()
        self.cur_idx: Optional[int] = None
        self.cur_offsets_before: Optional[dict] = None
        self.seqs = None
        self.wts = None
        self.n = 0
        self.pos = 0
        self.error: Optional[BaseException] = None
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        offsets = copy.deepcopy(self.offsets)
        ci = self.chunk_idx
        while not self.stop_evt.is_set():
            before = copy.deepcopy(offsets)
            built = None
            for attempt in range(5):
                if self.stop_evt.is_set():
                    return
                try:
                    attempt_offsets = copy.deepcopy(before)
                    seqs, wts = build_round_data(
                        self.tokenizer, ci, self.chunk_seqs, self.seq_len,
                        self.window_size, attempt_offsets, seed=self.seed,
                    )
                    offsets = attempt_offsets
                    built = (seqs, wts)
                    break
                except BaseException as e:  # noqa: BLE001
                    print(f"  [data] chunk {ci} attempt {attempt+1}/5 failed: {e}", flush=True)
                    if attempt == 4:
                        self.error = e
                        return
                    time.sleep(min(30, 3 * (attempt + 1)))
            if built is not None:
                seqs, wts = built
                self.q.put((ci, before, copy.deepcopy(offsets), seqs, wts))
                ci += 1

    def next(self):
        while True:
            if self.cur_idx is None or self.pos >= self.n:
                while True:
                    if self.error is not None:
                        raise RuntimeError(f"data prefetcher failed: {self.error}")
                    try:
                        item = self.q.get(timeout=1.0)
                        break
                    except queue.Empty:
                        if not self.thread.is_alive():
                            raise RuntimeError("data prefetcher stopped")
                ci, before, after, seqs, wts = item
                self.cur_idx = ci
                self.cur_offsets_before = before
                self.seqs = seqs
                self.wts = wts
                self.n = int(seqs.shape[0])
                self.pos = 0
                if self.skip > 0:
                    self.pos = min(self.skip, self.n)
                    self.skip = 0
            if self.pos < self.n:
                ids = self.seqs[self.pos]
                w = self.wts[self.pos]
                self.pos += 1
                return ids, w

    def snapshot(self):
        if self.cur_idx is None:
            return {"offsets": self.offsets, "chunk_idx": self.chunk_idx, "chunk_pos": 0}
        return {
            "offsets": self.cur_offsets_before,
            "chunk_idx": int(self.cur_idx),
            "chunk_pos": int(self.pos),
        }

    def close(self):
        self.stop_evt.set()


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def write_model_dir(model, tokenizer, kv_cfg: HybridKVConfig, out_dir: Path,
                    ref_modeling_dir: Optional[Path], window_size: int, sink_tokens: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    # Config metadata for the hybrid layout.
    model.config.sliding_window = int(window_size)
    model.config.sliding_window_sink_tokens = int(kv_cfg.sink_tokens)
    model.config.sliding_window_pattern = [w is not None for w in kv_cfg.window_sizes]
    model.config.shared_kv_from = kv_cfg.shared_kv_from
    model.config.hybrid_layer_types = [
        "sliding_attention" if (w is not None and kv_cfg.shared_kv_from[i] is None)
        else ("shared_kv" if kv_cfg.shared_kv_from[i] is not None else "full_attention")
        for i, w in enumerate(kv_cfg.window_sizes)
    ]
    model.config.save_pretrained(out_dir)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.save_pretrained(out_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(out_dir)
    if ref_modeling_dir is not None:
        for fn in ("modeling_nanbeige.py", "configuration_nanbeige.py"):
            src = Path(ref_modeling_dir) / fn
            if src.exists():
                dst = out_dir / fn
                if src.resolve() != dst.resolve():
                    shutil.copy2(src, dst)
    sd = {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in model.state_dict().items()}
    tmp_st = out_dir / "model.safetensors.tmp"
    st_save_file(sd, str(tmp_st), metadata={"format": "pt"})
    del sd
    gc.collect()
    tmp_st.chmod(0o644)
    tmp_st.replace(out_dir / "model.safetensors")


def save_step_checkpoint(step: int, tokens_seen: int, model, opt_bundle: dict, tokenizer,
                         kv_cfg: HybridKVConfig, out_dir: Path, data_state: dict,
                         loss_history: list, ref_modeling_dir: Optional[Path],
                         window_size: int, sink_tokens: int, seq_len: int,
                         max_to_keep: int = 2, save_optimizer: bool = True):
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    final = ckpt_root / f"step_{step:07d}"
    tmp = ckpt_root / f".tmp_step_{step:07d}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    t0 = time.perf_counter()
    write_model_dir(model, tokenizer, kv_cfg, tmp, ref_modeling_dir, window_size, sink_tokens)
    if save_optimizer:
        osd = {
            "optimizer": opt_bundle["name"],
            "master_2d": _to_cpu(opt_bundle["master_2d"]),
            "master_other": _to_cpu(opt_bundle["master_other"]),
            "opt_main": _to_cpu(opt_bundle["opt_main"].state_dict()),
            "opt_other": _to_cpu(opt_bundle["opt_other"].state_dict()) if opt_bundle["opt_other"] is not None else None,
        }
        torch.save(osd, tmp / "optimizer.pt")
        del osd
        gc.collect()
    state = {
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "data_state": data_state,
        "loss_history": loss_history[-100:],
        "seq_len": int(seq_len),
        "window_size": int(window_size),
        "sink_tokens": int(sink_tokens),
        "optimizer": opt_bundle["name"],
    }
    (tmp / "trainer_state.json").write_text(json.dumps(state, indent=2))
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)

    # prune old step dirs
    step_dirs = sorted(
        [d for d in ckpt_root.iterdir() if d.is_dir() and re.fullmatch(r"step_\d+", d.name)],
        key=lambda d: int(d.name.split("_")[1]),
    )
    for old in step_dirs[:-max_to_keep] if max_to_keep > 0 else []:
        shutil.rmtree(old, ignore_errors=True)
    print(f"  [ckpt] saved {final} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return final


def find_latest_checkpoint(out_dir: Path) -> Optional[Path]:
    ckpt_root = out_dir / "checkpoints"
    if not ckpt_root.exists():
        return None
    dirs = []
    for d in ckpt_root.iterdir():
        if d.is_dir() and re.fullmatch(r"step_\d+", d.name):
            if (d / "model.safetensors").exists() and (d / "trainer_state.json").exists():
                dirs.append(d)
    if not dirs:
        return None
    dirs.sort(key=lambda d: int(d.name.split("_")[1]))
    return dirs[-1]


# ---------------------------------------------------------------------------
# Flex preflight
# ---------------------------------------------------------------------------

def preflight_flex(student, seq_len: int) -> bool:
    st = student.model._hybrid_kv_state
    fn = st.get("flex_attn")
    bm = st.get("flex_block_mask")
    if fn is None or bm is None:
        return False
    cfg = student.config
    N = int(cfg.num_attention_heads)
    KV = int(cfg.num_key_value_heads)
    D = int(cfg.head_dim)
    t0 = time.perf_counter()
    with torch.no_grad():
        q = torch.randn(1, N, seq_len, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, KV, seq_len, D, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, KV, seq_len, D, device="cuda", dtype=torch.bfloat16)
        out = fn(q, k, v, block_mask=bm, enable_gqa=True)
        torch.cuda.synchronize()
        ok = bool(torch.isfinite(out.float()).all()) and tuple(out.shape) == (1, N, seq_len, D)
        del q, k, v, out
        torch.cuda.empty_cache()
    print(f"  [flex] preflight {'OK' if ok else 'BAD'} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return ok


def disable_flex(student):
    st = student.model._hybrid_kv_state
    st["flex_attn"] = None
    st["flex_block_mask"] = None
    st["flex_q_len"] = None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default=MODEL_ID)
    ap.add_argument("--data", choices=["research", "synthetic"], default="research")
    ap.add_argument("--kv-preset", choices=["10G_loopshare_8KV", "tiny"], default="10G_loopshare_8KV")
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--window-size", type=int, default=4096)
    ap.add_argument("--sink-tokens", type=int, default=16)
    ap.add_argument("--target-tokens", type=int, default=250_000_000)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--ce-weight", type=float, default=0.10)
    ap.add_argument("--hidden-cos-weight", type=float, default=0.10)
    ap.add_argument("--lm-chunk", type=int, default=256)
    ap.add_argument("--ckpt-every", type=int, default=1, help="Gradient checkpoint every Nth slot (1=all, 2=half)")
    ap.add_argument("--analytic-kl", action="store_true", default=False, help="Use exact analytic 166K-vocab KL+CE grad")
    ap.add_argument("--compile-mlp-norm", action="store_true", default=False, help="torch.compile MLP+RMSNorm wrappers (preserves state_dict keys)")
    ap.add_argument("--teacher-micro-batch", type=int, default=1, help="Batch size for teacher hidden forward per step")
    ap.add_argument("--save-every-steps", type=int, default=100)
    ap.add_argument("--max-to-keep", type=int, default=2)
    ap.add_argument("--log-every-steps", type=int, default=1)
    ap.add_argument("--out-dir", default="/workspace/nanbeige_a100")
    ap.add_argument("--resume", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-seed", type=int, default=1234)
    ap.add_argument("--chunk-seqs", type=int, default=32)
    ap.add_argument("--attn-mode", choices=["auto", "flex", "dense"], default="auto")
    ap.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--muon-ns-steps", type=int, default=5)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--save-final-optimizer", action="store_true", default=False)
    ap.add_argument("--hf-repo", default="", help="Optional HF model repo ID to upload final_model + logs to")
    ap.add_argument("--hf-path-prefix", default="", help="Optional subfolder inside --hf-repo (defaults to --tag)")
    ap.add_argument("--tag", default="a100_8KV_W4096_250M")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.empty_cache()

    # Tokenizer (needed for real research data, optional for tiny synthetic smoke).
    tokenizer = None
    if args.data == "research" or args.kv_preset != "tiny":
        tokenizer = AutoTokenizer.from_pretrained(args.reference, use_fast=False, trust_remote_code=True)

    # Reference modeling files for checkpoint export/copy.
    ref_modeling_dir = None
    p_ref = Path(args.reference)
    if p_ref.exists() and (p_ref / "modeling_nanbeige.py").exists():
        ref_modeling_dir = p_ref
    elif args.kv_preset != "tiny":
        ref_modeling_dir = find_ref_modeling_dir()

    # Resume?
    latest = find_latest_checkpoint(out_dir) if args.resume else None
    start_model_ref = str(latest) if latest is not None else args.reference

    # Load teacher (stock) and student (stock or resumed checkpoint).
    print(f"=== A100 online self-distill | ref={start_model_ref} | data={args.data} | "
          f"seq={args.seq_len} W={args.window_size} S={args.sink_tokens} | "
          f"target={args.target_tokens:,} tok ===", flush=True)
    teacher = load_model(args.reference)
    teacher.eval()
    all_global = HybridKVConfig.all_global(
        num_physical_layers=len(teacher.model.layers),
        num_loops=getattr(teacher.config, "num_loops", 2),
    )
    patch_nanbeige_hybrid_kv(teacher, all_global)
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = load_model(start_model_ref)
    base_cfg = student.config
    # Determine slots from HF config.
    class _CfgShim:
        pass
    c = _CfgShim()
    c.num_hidden_layers = int(base_cfg.num_hidden_layers)
    c.num_loops = int(getattr(base_cfg, "num_loops", 2))
    kv_cfg = build_kv_config(args.kv_preset, c, args.window_size, args.sink_tokens)
    patch_nanbeige_hybrid_kv(student, kv_cfg)

    # Freeze embeddings and lm_head; train full trunk with FP32 master weights.
    for p in student.parameters():
        p.requires_grad_(True)
    if hasattr(student.model, "embed_tokens"):
        student.model.embed_tokens.weight.requires_grad_(False)
    if hasattr(student, "lm_head"):
        student.lm_head.weight.requires_grad_(False)
    trainable = [p for p in student.parameters() if p.requires_grad]
    model_2d = [p for p in trainable if p.ndim == 2]
    model_other = [p for p in trainable if p.ndim != 2]
    master_2d = [p.detach().float().clone().requires_grad_(True) for p in model_2d]
    master_other = [p.detach().float().clone().requires_grad_(True) for p in model_other]
    model_all = model_2d + model_other
    master_all = master_2d + master_other
    n_train = sum(p.numel() for p in trainable)
    n_2d = sum(p.numel() for p in model_2d)
    n_other = sum(p.numel() for p in model_other)
    print(f"  trainable={n_train/1e9:.3f}B (2d={n_2d/1e9:.3f}B, other={n_other/1e3:.1f}K, embed/lm_head frozen) | opt={args.optimizer} (fp32 master)", flush=True)

    opt_other = None
    if args.optimizer == "muon":
        opt_main = torch.optim.Muon(
            master_2d, lr=args.lr, weight_decay=args.weight_decay,
            momentum=args.muon_momentum, nesterov=True,
            ns_steps=args.muon_ns_steps, adjust_lr_fn="match_rms_adamw",
        )
        if master_other:
            try:
                opt_other = torch.optim.AdamW(master_other, lr=args.lr, betas=(0.9, 0.95),
                                              weight_decay=0.0, fused=True)
            except Exception:
                opt_other = torch.optim.AdamW(master_other, lr=args.lr, betas=(0.9, 0.95),
                                              weight_decay=0.0)
    else:
        groups = [{"params": master_2d, "weight_decay": args.weight_decay}]
        if master_other:
            groups.append({"params": master_other, "weight_decay": 0.0})
        try:
            opt_main = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), fused=True)
        except Exception:
            opt_main = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95))

    opt_bundle = {
        "name": args.optimizer,
        "master_2d": master_2d,
        "master_other": master_other,
        "opt_main": opt_main,
        "opt_other": opt_other,
    }

    # Flex attention for sliding layers.
    use_flex = False
    if args.attn_mode in ("auto", "flex"):
        try:
            enable_flex_training_attention(student, args.seq_len)
            if preflight_flex(student, args.seq_len):
                use_flex = True
            else:
                raise RuntimeError("flex preflight returned invalid output")
        except Exception as e:
            if args.attn_mode == "flex":
                raise
            print(f"  [flex] unavailable, falling back to dense SDPA masks: {e}", flush=True)
            disable_flex(student)
    print(f"  attention: {'flex' if use_flex else 'dense SDPA'} | ckpt_every={args.ckpt_every} "
          f"analytic_kl={args.analytic_kl} compile_mlp_norm={args.compile_mlp_norm} "
          f"teacher_mb={args.teacher_micro_batch} lm_chunk={args.lm_chunk}", flush=True)

    compiled_mods = None
    if args.compile_mlp_norm:
        compiled_mods = _build_compiled_layer_wrappers(student)
        # Teacher is frozen and never saved, so in-place compile is safe.
        for dl in teacher.model.layers:
            dl.mlp = torch.compile(dl.mlp)
            dl.input_layernorm = torch.compile(dl.input_layernorm)
            dl.post_attention_layernorm = torch.compile(dl.post_attention_layernorm)

    # Data source.
    step = 0
    tokens_seen = 0
    loss_history: List[dict] = []
    data_state = None
    if latest is not None:
        st_json = json.loads((latest / "trainer_state.json").read_text())
        step = int(st_json["step"])
        tokens_seen = int(st_json["tokens_seen"])
        data_state = st_json.get("data_state")
        loss_history = list(st_json.get("loss_history", []))
        print(f"  [resume] step={step} tokens={tokens_seen:,} -> {latest}", flush=True)
        opt_path = latest / "optimizer.pt"
        if opt_path.exists():
            osd = torch.load(str(opt_path), map_location="cpu", weights_only=False)
            if isinstance(osd, dict) and "master_2d" in osd:
                saved_opt = osd.get("optimizer")
                if saved_opt != args.optimizer:
                    raise RuntimeError(f"Checkpoint optimizer={saved_opt} does not match --optimizer={args.optimizer}")
                with torch.no_grad():
                    for mp, sm in zip(master_2d, osd["master_2d"]):
                        mp.copy_(sm.to(device=mp.device, dtype=torch.float32))
                    for mp, sm in zip(master_other, osd["master_other"]):
                        mp.copy_(sm.to(device=mp.device, dtype=torch.float32))
                    for sp, mp in zip(model_all, master_all):
                        sp.copy_(mp)
                opt_main.load_state_dict(osd["opt_main"])
                if opt_other is not None and osd.get("opt_other") is not None:
                    opt_other.load_state_dict(osd["opt_other"])
                del osd
                gc.collect()
                torch.cuda.empty_cache()
                print(f"  [resume] fp32 master + {args.optimizer} state restored", flush=True)
            else:
                del osd
                gc.collect()
                print("  [resume] WARNING: legacy optimizer.pt format skipped; starting fresh fp32 master/opt", flush=True)
        else:
            print("  [resume] WARNING: optimizer.pt missing; optimizer state fresh", flush=True)

    if args.data == "synthetic":
        src = SyntheticSource(int(base_cfg.vocab_size), args.seq_len, args.seed, data_state)
    else:
        src = ResearchSource(tokenizer, args.seq_len, args.window_size,
                             args.chunk_seqs, args.data_seed, data_state)

    seq_len = args.seq_len
    grad_accum = args.grad_accum
    tokens_per_step = seq_len * grad_accum
    total_steps = max(1, int(math.ceil(args.target_tokens / tokens_per_step)))
    stop_step = min(total_steps, args.max_steps) if args.max_steps > 0 else total_steps
    warmup = max(1, min(total_steps, max(10, int(args.warmup_frac * total_steps))))

    def get_lr(st: int) -> float:
        if st < warmup:
            return args.lr * (st + 1) / warmup
        prog = (st - warmup) / max(1, total_steps - warmup)
        prog = min(1.0, max(0.0, prog))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    print(f"  steps: {step}->{stop_step} / total {total_steps} | tokens/step={tokens_per_step:,} | warmup={warmup}", flush=True)

    student.train()
    t0 = time.perf_counter()
    tok_at_log = tokens_seen
    t_log = time.perf_counter()
    last_saved_step = step if latest is not None else -1

    while step < stop_step:
        for sp in model_all:
            sp.grad = None
        opt_main.zero_grad(set_to_none=True)
        if opt_other is not None:
            opt_other.zero_grad(set_to_none=True)
        cur_lr = get_lr(step)
        for pg in opt_main.param_groups:
            pg["lr"] = cur_lr
        if opt_other is not None:
            for pg in opt_other.param_groups:
                pg["lr"] = cur_lr

        sum_kl = sum_ce = sum_cos = 0.0
        # Prefetch this step's micro-batches so teacher can run batched (teacher_mb > 1).
        batch_items = [src.next() for _ in range(grad_accum)]
        t_mb = max(1, min(grad_accum, int(args.teacher_micro_batch)))
        h_t_list: List[torch.Tensor] = [None] * grad_accum  # type: ignore[list-item]
        with torch.inference_mode():
            for bs in range(0, grad_accum, t_mb):
                be = min(grad_accum, bs + t_mb)
                xb = torch.stack([batch_items[i][0] for i in range(bs, be)], dim=0).cuda()
                hb = teacher.model(input_ids=xb, use_cache=False).last_hidden_state.detach()
                for j, i in enumerate(range(bs, be)):
                    h_t_list[i] = hb[j:j + 1]
                del xb, hb

        for i in range(grad_accum):
            ids_cpu, w_cpu = batch_items[i]
            x = ids_cpu.unsqueeze(0).cuda()
            targets = x[0, 1:].contiguous()
            w = w_cpu.cuda()
            h_t = h_t_list[i]
            h_t_list[i] = None  # type: ignore[assignment]

            if args.ckpt_every != 1 or compiled_mods is not None:
                h_s = student_forward_fast(student, x, kv_cfg, ckpt_every=args.ckpt_every, compiled_mods=compiled_mods)
            else:
                h_s = student_forward_hidden(student, x, kv_cfg)
            kl_fn = online_full_vocab_kl_analytic_backward if args.analytic_kl else online_full_vocab_kl_backward
            kl_v, ce_v, cos_v = kl_fn(
                teacher.lm_head, student.lm_head, h_t, h_s, targets, w,
                ce_weight=args.ce_weight, hidden_cos_weight=args.hidden_cos_weight,
                lm_chunk=args.lm_chunk, grad_scale=1.0 / grad_accum,
            )
            sum_kl += kl_v
            sum_ce += ce_v
            sum_cos += cos_v
            del h_t, h_s, x, targets, w
        del batch_items, h_t_list

        # Move BF16 grads to FP32 master params, clip in FP32, step, and sync back to BF16.
        for mp, sp in zip(master_all, model_all):
            if sp.grad is not None:
                mp.grad = sp.grad.float()
                sp.grad = None
            else:
                mp.grad = None
        torch.nn.utils.clip_grad_norm_(master_all, 1.0)
        opt_main.step()
        if opt_other is not None:
            opt_other.step()
        opt_main.zero_grad(set_to_none=True)
        if opt_other is not None:
            opt_other.zero_grad(set_to_none=True)
        with torch.no_grad():
            for sp, mp in zip(model_all, master_all):
                sp.copy_(mp)

        step += 1
        tokens_seen += tokens_per_step

        mkl, mce, mcos = sum_kl / grad_accum, sum_ce / grad_accum, sum_cos / grad_accum
        loss_history.append({"step": step, "tokens": tokens_seen,
                             "kl": round(mkl, 4), "ce": round(mce, 4), "cos": round(mcos, 4)})
        if step % max(1, args.log_every_steps) == 0 or step == 1 or step == stop_step:
            now = time.perf_counter()
            dt = max(1e-6, now - t_log)
            tps = (tokens_seen - tok_at_log) / dt
            peak = torch.cuda.max_memory_allocated() / 1024**3
            print(f"  step {step:4d}/{stop_step} | tok={tokens_seen/1e6:6.2f}M ({tps:5.0f} tok/s) | "
                  f"KL={mkl:.4f} CE={mce:.4f} cos={mcos:.4f} lr={cur_lr:.2e} "
                  f"peak={peak:.1f}GiB", flush=True)
            t_log = now
            tok_at_log = tokens_seen

        if args.save_every_steps > 0 and step % args.save_every_steps == 0:
            save_step_checkpoint(
                step, tokens_seen, student, opt_bundle, tokenizer, kv_cfg, out_dir,
                src.snapshot(), loss_history, ref_modeling_dir,
                args.window_size, args.sink_tokens, args.seq_len,
                max_to_keep=args.max_to_keep, save_optimizer=True,
            )
            last_saved_step = step

    # Final checkpoint (always, unless just saved on this exact step).
    final_data_state = src.snapshot()
    if step != last_saved_step or not (out_dir / "checkpoints" / f"step_{step:07d}").exists():
        final_step_dir = save_step_checkpoint(
            step, tokens_seen, student, opt_bundle, tokenizer, kv_cfg, out_dir,
            final_data_state, loss_history, ref_modeling_dir,
            args.window_size, args.sink_tokens, args.seq_len,
            max_to_keep=args.max_to_keep, save_optimizer=True,
        )
    else:
        final_step_dir = out_dir / "checkpoints" / f"step_{step:07d}"
    if args.data == "research":
        src.close()
    print(f"=== training done: {tokens_seen:,} tokens in {(time.perf_counter()-t0)/3600:.2f}h ===", flush=True)

    # Save a clean export dir (always, even if eval is skipped).
    final_model_dir = out_dir / "final_model"
    if final_model_dir.exists():
        shutil.rmtree(final_model_dir)
    shutil.copytree(final_step_dir, final_model_dir, ignore=shutil.ignore_patterns("optimizer.pt", "trainer_state.json"))

    # Free training state before evaluation to leave maximum VRAM for 32K NIAH.
    del opt_bundle, opt_main, opt_other, master_2d, master_other, master_all
    gc.collect()
    torch.cuda.empty_cache()

    # Evaluation (teacher coherent logprobs + research eval suite).
    if not args.skip_eval:
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(args.reference, use_fast=False, trust_remote_code=True)
        student.eval()
        student.set_hybrid_kv_config(kv_cfg)
        teacher.eval()
        teacher.set_hybrid_kv_config(all_global)
        print("  [eval] building coherent 16K teacher reference...", flush=True)
        coh_doc = build_coherent_long_doc(tokenizer, 16384)
        _, teacher_coh_lp = eval_nll_and_kl(teacher, coh_doc, None, chunk_size=2048, eval_tail_only=1024)
        del teacher
        gc.collect()
        torch.cuda.empty_cache()
        ev = eval_round(student, tokenizer, kv_cfg, coh_doc, teacher_coh_lp,
                        f"{args.tag}_step{step}", args.window_size, full=(args.kv_preset != "tiny"))
        ev_out = {
            "tag": args.tag,
            "step": step,
            "tokens_seen": tokens_seen,
            "seq_len": args.seq_len,
            "window_size": args.window_size,
            "sink_tokens": args.sink_tokens,
            "optimizer": args.optimizer,
            "eval": ev,
        }
        (out_dir / "eval_final.json").write_text(json.dumps(ev_out, indent=2))
        print(f"  [eval] wrote {out_dir/'eval_final.json'}", flush=True)

    # Save root-level trainer_state copy for easy download.
    st_copy = {
        "step": step, "tokens_seen": tokens_seen,
        "data_state": final_data_state,
        "optimizer": args.optimizer,
        "loss_history": loss_history,
        "final_checkpoint": str(final_step_dir),
    }
    (out_dir / "trainer_state.json").write_text(json.dumps(st_copy, indent=2))

    # Optional Hugging Face upload (for future runs; reads HF_TOKEN env or /root/.hf_token).
    if args.hf_repo:
        tok = os.environ.get("HF_TOKEN", "").strip()
        if not tok and Path("/root/.hf_token").exists():
            tok = Path("/root/.hf_token").read_text().strip()
        if not tok:
            print("  [hf] WARNING: --hf-repo set but no HF_TOKEN or /root/.hf_token found; skipping upload", flush=True)
        else:
            from huggingface_hub import HfApi
            prefix = (args.hf_path_prefix or args.tag).strip("/")
            api = HfApi(token=tok)
            t_up = time.perf_counter()
            print(f"  [hf] uploading final_model -> {args.hf_repo}/{prefix}/final_model ...", flush=True)
            api.upload_folder(
                repo_id=args.hf_repo, repo_type="model",
                folder_path=str(final_model_dir),
                path_in_repo=f"{prefix}/final_model",
                commit_message=f"Upload {prefix} final_model",
            )
            for fname in ("eval_final.json", "train.log", "trainer_state.json"):
                fp = out_dir / fname
                if fp.exists():
                    api.upload_file(
                        repo_id=args.hf_repo, repo_type="model",
                        path_or_fileobj=str(fp),
                        path_in_repo=f"{prefix}/{fname}",
                        commit_message=f"Upload {prefix} {fname}",
                    )
            print(f"  [hf] upload complete in {time.perf_counter()-t_up:.1f}s", flush=True)

    print(f"=== ALL DONE: final model at {final_model_dir} ===", flush=True)


if __name__ == "__main__":
    main()
