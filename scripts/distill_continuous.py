#!/usr/bin/env python3
"""Resumable Continuous Local Distillation Worker (ReLoRA-style merge-per-round).

Each round builds 200 brand-new, non-overlapping 4096-token sequences (819K fresh tok)
from:
  25% UltraChat 200K (multi-turn chat, non-thinking, assistant=4x)
  25% OpenThoughts-114k (reasoning, 50/50 think/no-think, assistant=3.5x)
  25% OpenCodeReasoning (coding + reasoning, 50/50 think/no-think, assistant=3.5x)
  15% Varied multi-needle retrieval (>W=2048, 1-3 needles, answer=8x)
  10% FineWeb-Edu sample-10BT (real long docs, pos>=2048=1x)

Caches full-KV teacher top-32 logprobs ONCE per round (~5.5 min, 151.5 MiB),
trains BOTH `10G_loopshare_4KV` (8 GB @ 512K) and `10G_loopshare_8KV` (12 GB @ 512K) on the same
fresh cache (~29 min each), evaluates strictly on held-out coherent 16K Python
(`transformers/modeling_utils.py`, KL/top-1/PPL), NIAH 8K/16K/32K, Multi-Needle 16K,
and 3 qualitative prompts (Python, JSON, math thinking), updates the merged BF16
checkpoints, and removes the temporary teacher cache to keep disk usage flat.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_file, save_file as st_save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hybrid_kv import HybridKVConfig, HybridSlidingCache, patch_nanbeige_hybrid_kv
from distill_chat import (
    _make_long_retrieval_item,
    _render_chat_with_weights,
    apply_trainable_modules,
    chunked_weighted_kl_ce_backward,
    merge_all_lora,
    student_forward_hidden,
)
from eval_coherent_kl import build_coherent_long_doc
from eval_final import _digit_prefix_hits, eval_multi_needle_16k, generate_chat
from profile_kv import eval_niah, eval_nll_and_kl

MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
RESULTS_DIR = ROOT / "results"
ROUNDS_DIR = RESULTS_DIR / "rounds"
ROUNDS_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR = RESULTS_DIR / "tmp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

TOP11_COMB = [1, 2, 6, 8, 9, 10, 11, 15, 30, 38, 39]
BEST_LOOPSHARE_PAIRS = [
    (24, 2), (26, 4), (27, 5), (28, 6), (29, 7),
    (30, 8), (31, 9), (32, 10), (33, 11), (34, 12), (35, 13),
]
STATE_FILE = RESULTS_DIR / "state.json"
PROGRESS_MD = RESULTS_DIR / "PROGRESS.md"


def make_kv_config(window_size: int = 2048, sink_tokens: int = 16) -> HybridKVConfig:
    shared: List[Optional[int]] = [None] * 44
    for dst, src in BEST_LOOPSHARE_PAIRS:
        shared[dst] = src
    return HybridKVConfig.from_global_slots(
        TOP11_COMB, window_size=window_size, sink_tokens=sink_tokens, shared_kv_from=shared
    )


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {
        "next_round": 0,
        "offsets": {"ultrachat": 60, "openthoughts": 50, "opencode": 0, "fineweb": 0},
        "tokens_trained_4kv": 2_621_440,  # S2 (983K) + S3 (1.64M)
        "tokens_trained_8kv": 1_310_720,  # S2 (491K) + S3 (819K)
        "best_kl_4kv": 2.1528,
        "best_kl_8kv": 1.4108,
    }


def save_state(st: dict) -> None:
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2))
    tmp.replace(STATE_FILE)


# ---------------------------------------------------------------------------
# Streaming Fresh Chunk Builder (tracks dataset offsets across rounds!)
# ---------------------------------------------------------------------------

def _fetch_stream_slice(loader_fn, skip_n: int, need_n: int, filter_fn, label: str) -> Tuple[List[tuple], int]:
    """Advance stream past `skip_n` raw rows, collect `need_n` valid items.
    Returns (items, new_raw_offset). Retries gracefully on transient HF drops.
    """
    items = []
    raw_idx = 0
    for attempt in range(4):
        try:
            ds = loader_fn()
            if hasattr(ds, "skip") and skip_n > 0:
                ds = ds.skip(skip_n)
                raw_idx = skip_n
            for row in ds:
                raw_idx += 1
                res = filter_fn(row, len(items))
                if res is not None:
                    items.append(res)
                    if len(items) >= need_n:
                        print(f"  [{label}] got {len(items)}/{need_n} (raw_offset {skip_n} -> {raw_idx})")
                        return items, raw_idx
            break
        except Exception as e:
            print(f"  [{label} warn] attempt {attempt+1}/4 error: {e}")
            time.sleep(5 * (attempt + 1))
    print(f"  [{label}] partial {len(items)}/{need_n} (raw_offset {skip_n} -> {raw_idx})")
    return items, raw_idx


def build_round_chunk(tokenizer, round_idx: int, n_seqs: int, seq_len: int, window_size: int, state: dict):
    from datasets import load_dataset

    rng = random.Random(40000 + round_idx * 977)
    offsets = state["offsets"]

    n_uc = int(n_seqs * 0.25)   # 50 UltraChat
    n_ot = int(n_seqs * 0.25)   # 50 OpenThoughts
    n_oc = int(n_seqs * 0.25)   # 50 OpenCodeReasoning
    n_ret = int(n_seqs * 0.15)  # 30 varied multi-needle retrieval
    n_fw = n_seqs - n_uc - n_ot - n_oc - n_ret  # 20 FineWeb-Edu

    print(f"\n=== Round {round_idx}: building {n_seqs} x {seq_len} fresh sequences ===")
    all_items: List[Tuple[List[int], List[float]]] = []

    def uc_filter(row, _i):
        msgs = [
            {"role": m["role"], "content": m["content"].strip()}
            for m in row.get("messages", [])
            if m.get("role") in ("user", "assistant", "system") and isinstance(m.get("content"), str) and m["content"].strip()
        ]
        if len(msgs) < 2 or msgs[-1]["role"] != "assistant" or len(msgs[-1]["content"]) < 60:
            return None
        ids, wts = _render_chat_with_weights(tokenizer, msgs, seq_len, False, window_size, assistant_weight=4.0)
        return (ids, wts) if sum(1 for v in wts if v >= 3.5) >= 20 else None

    def ot_filter(row, i):
        convs = row.get("conversations", [])
        if not isinstance(convs, list) or len(convs) < 2:
            return None
        u, a = convs[0].get("value", ""), convs[1].get("value", "")
        if not (isinstance(u, str) and isinstance(a, str) and 40 < len(u) < 4000 and len(a) > 100):
            return None
        use_think = (i % 2 == 0)
        a_clean = a.replace("<|begin_of_thought|>", "").replace("<|end_of_thought|>", "\n\n")
        if not use_think and "<|begin_of_solution|>" in a_clean:
            a_clean = a_clean.split("<|begin_of_solution|>")[-1]
        a_clean = a_clean.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()[:9000]
        msgs = [{"role": "user", "content": u.strip()}, {"role": "assistant", "content": a_clean}]
        ids, wts = _render_chat_with_weights(tokenizer, msgs, seq_len, use_think, window_size, assistant_weight=3.5)
        return (ids, wts) if sum(1 for v in wts if v >= 3.0) >= 20 else None

    def oc_filter(row, i):
        inp = row.get("input", "")
        out = row.get("output", "")
        if not (isinstance(inp, str) and isinstance(out, str) and 30 < len(inp) < 4500 and len(out) > 80):
            return None
        use_think = (i % 2 == 0)
        out_clean = out.strip()[:9000]
        if not use_think and "</think>" in out_clean:
            out_clean = out_clean.split("</think>")[-1].strip()
        elif use_think:
            out_clean = out_clean.replace("<think>", "").replace("</think>", "\n\n").strip()
        if len(out_clean) < 40:
            return None
        msgs = [{"role": "user", "content": inp.strip()}, {"role": "assistant", "content": out_clean}]
        ids, wts = _render_chat_with_weights(tokenizer, msgs, seq_len, use_think, window_size, assistant_weight=3.5)
        return (ids, wts) if sum(1 for v in wts if v >= 3.0) >= 20 else None

    uc_items, offsets["ultrachat"] = _fetch_stream_slice(
        lambda: load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True),
        offsets["ultrachat"], n_uc, uc_filter, "UltraChat"
    )
    ot_items, offsets["openthoughts"] = _fetch_stream_slice(
        lambda: load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True),
        offsets["openthoughts"], n_ot, ot_filter, "OpenThoughts"
    )
    oc_items, offsets["opencode"] = _fetch_stream_slice(
        lambda: load_dataset("nvidia/OpenCodeReasoning", name="split_0", split="split_0", streaming=True),
        offsets["opencode"], n_oc, oc_filter, "OpenCodeReasoning"
    )

    all_items.extend(uc_items)
    all_items.extend(ot_items)
    all_items.extend(oc_items)

    # FineWeb-Edu packed long prose
    fw_buf: List[int] = []
    fw_got = 0
    try:
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        skip_fw = offsets.get("fineweb", 0)
        if skip_fw > 0:
            ds_fw = ds_fw.skip(skip_fw)
        raw_fw = skip_fw
        for row in ds_fw:
            raw_fw += 1
            txt = row.get("text", "")
            if len(txt) > 500:
                fw_buf.extend(tokenizer.encode(txt + "\n\n", add_special_tokens=False))
            while len(fw_buf) >= seq_len and fw_got < n_fw:
                ids = fw_buf[:seq_len]
                fw_buf = fw_buf[seq_len:]
                wts = [1.0 if t_pos >= window_size else 0.5 for t_pos in range(1, seq_len)]
                all_items.append((ids, wts))
                fw_got += 1
            if fw_got >= n_fw:
                break
        offsets["fineweb"] = raw_fw
        print(f"  [FineWeb-Edu] got {fw_got}/{n_fw} (raw_offset {skip_fw} -> {raw_fw})")
    except Exception as e:
        print(f"  [FineWeb-Edu warn] {e}")

    # Fill remaining quota (+ planned n_ret) with varied multi-needle retrieval
    while len(all_items) < n_seqs:
        all_items.append(_make_long_retrieval_item(tokenizer, seq_len, rng, window_size=window_size))
    print(f"  [Retrieval/fill] total sequences ready: {len(all_items)}")

    rng.shuffle(all_items)
    seqs = torch.tensor([x[0] for x in all_items[:n_seqs]], dtype=torch.long)
    wts = torch.tensor([x[1] for x in all_items[:n_seqs]], dtype=torch.float16)
    return seqs, wts


# ---------------------------------------------------------------------------
# Teacher Top-32 Cache (reused by both 4KV and 8KV in this round, then deleted)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def build_teacher_cache(seqs: torch.Tensor, topk: int = 32, lm_chunk: int = 256) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_seqs, seq_len = seqs.shape
    n_pos = seq_len - 1
    print(f"  Caching teacher top-{topk} logprobs for {n_seqs} x {seq_len}...")
    teacher = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, attn_implementation="sdpa"
    ).eval()
    patch_nanbeige_hybrid_kv(teacher, HybridKVConfig.all_global())

    all_idx = torch.empty((n_seqs, n_pos, topk), dtype=torch.int32)
    all_logp = torch.empty((n_seqs, n_pos, topk), dtype=torch.float16)
    all_rest = torch.empty((n_seqs, n_pos), dtype=torch.float16)
    t0 = time.perf_counter()
    for i in range(n_seqs):
        x = seqs[i : i + 1].cuda()
        h = teacher.model(input_ids=x, use_cache=False).last_hidden_state
        for s in range(0, n_pos, lm_chunk):
            e = min(n_pos, s + lm_chunk)
            logits = teacher.lm_head(h[:, s:e, :]).squeeze(0).float()
            logp = F.log_softmax(logits, dim=-1)
            tv, ti = torch.topk(logp, k=topk, dim=-1)
            prob_sum = tv.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
            rest_lp = torch.log((1.0 - prob_sum).clamp(min=1e-7))
            all_idx[i, s:e] = ti.to(torch.int32).cpu()
            all_logp[i, s:e] = tv.to(torch.float16).cpu()
            all_rest[i, s:e] = rest_lp.to(torch.float16).cpu()
        del h
        if (i + 1) % 50 == 0 or (i + 1) == n_seqs:
            dt = time.perf_counter() - t0
            print(f"    teacher {i+1:3d}/{n_seqs} ({dt:.1f}s, {(i+1)/dt:.2f} seq/s)")
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    return all_idx, all_logp, all_rest


# ---------------------------------------------------------------------------
# Held-out Evaluation (coherent single-file Python KL + NIAH + MN-16K + quals)
# ---------------------------------------------------------------------------

def eval_config(model, tokenizer, kv_cfg: HybridKVConfig, coherent_doc: torch.Tensor, teacher_coh_lp: torch.Tensor, tag: str) -> dict:
    model.eval()
    model.set_hybrid_kv_config(kv_cfg)
    coh = eval_nll_and_kl(model, coherent_doc, teacher_logprobs_cpu=teacher_coh_lp, chunk_size=2048, eval_tail_only=1024, kv_config=kv_cfg)
    n8 = eval_niah(model, tokenizer, 8192, [0.05, 0.20, 0.40, 0.55, 0.70])
    n16 = eval_niah(model, tokenizer, 16384, [0.05, 0.20, 0.40, 0.55, 0.70])
    n32 = eval_niah(model, tokenizer, 32768, [0.10, 0.30, 0.50, 0.70])
    mn16 = eval_multi_needle_16k(model, tokenizer, kv_cfg)
    p8 = _digit_prefix_hits(n8["details"], 3)
    p16 = _digit_prefix_hits(n16["details"], 3)
    p32 = _digit_prefix_hits(n32["details"], 3)

    q_py = generate_chat(model, tokenizer, kv_cfg, "Write a Python one-liner to flatten a nested list of lists, and explain it in one sentence.", False, 100)
    q_json = generate_chat(model, tokenizer, kv_cfg, 'Extract name, age, and city from "Dr. Maya Lin is 34 years old and works in Seattle." Reply with ONLY valid JSON.', False, 64)
    q_math = generate_chat(model, tokenizer, kv_cfg, "What is 17 * 24 + 13? Give the final integer.", True, 160)

    print(f"  [EVAL {tag}] cohKL={coh['kl']:.4f} top1={coh['top1_agree']*100:.1f}% PPL={coh['ppl']:.2f} | "
          f"NIAH {n8['hits']}/5, {n16['hits']}/5, {n32['hits']}/4 (pfx3={p8+p16+p32}/14) | MN16={mn16['hits']}/3")
    print(f"    json: {q_json[:100]!r} | math: {q_math[-60:]!r}")
    return {
        "coherent_16k": coh,
        "niah_8k": {"hits": n8["hits"], "total": 5, "pfx3": p8},
        "niah_16k": {"hits": n16["hits"], "total": 5, "pfx3": p16},
        "niah_32k": {"hits": n32["hits"], "total": 4, "pfx3": p32},
        "niah_total_exact": n8["hits"] + n16["hits"] + n32["hits"],
        "niah_total_pfx3": p8 + p16 + p32,
        "multi_needle_16k": {"hits": mn16["hits"], "total": 3, "matched": mn16["matched"]},
        "qualitative": {"python_flatten": q_py[:220], "json_schema": q_json[:220], "math_think": q_math[:260]},
    }


def save_ckpt_atomic(model, tokenizer, kv_cfg: HybridKVConfig, ckpt_dir: Path, ref_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.config.sliding_window = 2048
    model.config.sliding_window_sink_tokens = kv_cfg.sink_tokens
    model.config.sliding_window_pattern = [w is not None for w in kv_cfg.window_sizes]
    model.config.shared_kv_from = kv_cfg.shared_kv_from
    model.config.hybrid_layer_types = [
        "sliding_attention" if (w is not None and kv_cfg.shared_kv_from[i] is None)
        else ("shared_kv" if kv_cfg.shared_kv_from[i] is not None else "full_attention")
        for i, w in enumerate(kv_cfg.window_sizes)
    ]
    orig_fwd = model.model._orig_forward
    orig_attns = [l.self_attn._orig_forward for l in model.model.layers]
    patched_fwd = model.model.forward
    patched_attns = [l.self_attn.forward for l in model.model.layers]
    model.model.forward = orig_fwd
    for l, oa in zip(model.model.layers, orig_attns):
        l.self_attn.forward = oa

    model.config.save_pretrained(ckpt_dir)
    model.generation_config.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    for fn in ("modeling_nanbeige.py", "configuration_nanbeige.py"):
        src = ref_dir / fn
        if src.exists() and (src.resolve() != (ckpt_dir / fn).resolve()):
            shutil.copy2(src, ckpt_dir / fn)

    tmp_st = ckpt_dir / "model.safetensors.tmp"
    sd = {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in model.state_dict().items()}
    st_save_file(sd, str(tmp_st), metadata={"format": "pt"})
    del sd
    tmp_st.chmod(0o644)
    tmp_st.replace(ckpt_dir / "model.safetensors")

    model.model.forward = patched_fwd
    for l, pa in zip(model.model.layers, patched_attns):
        l.self_attn.forward = pa


def train_config(
    config_name: str,
    ckpt_dir: Path,
    train_kv_full: bool,
    lr_peak: float,
    ce_weight: float,
    lora_r: int,
    seqs: torch.Tensor,
    wts: torch.Tensor,
    t_idx: torch.Tensor,
    t_logp: torch.Tensor,
    t_rest: torch.Tensor,
    tokenizer,
    kv_cfg: HybridKVConfig,
    coherent_doc: torch.Tensor,
    teacher_coh_lp: torch.Tensor,
    round_idx: int,
    grad_accum: int = 4,
) -> dict:
    t0 = time.perf_counter()
    print(f"\n--- Round {round_idx} [{config_name}] lr={lr_peak:.2e}, train_kv_full={train_kv_full} ---")
    cfg = AutoConfig.from_pretrained(ckpt_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    sd = st_load_file(str(ckpt_dir / "model.safetensors"))
    model.load_state_dict(sd, strict=True)
    del sd
    model = model.to(device="cuda", dtype=torch.bfloat16)
    patch_nanbeige_hybrid_kv(model, kv_cfg)

    trainable = apply_trainable_modules(model, lora_r=lora_r, train_kv_full=train_kv_full, lora_mlp=True)
    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(trainable, lr=lr_peak, betas=(0.9, 0.95), weight_decay=0.01)

    n_seqs = seqs.shape[0]
    total_steps = max(1, n_seqs // grad_accum)
    warmup = max(3, int(0.08 * total_steps))
    rng = random.Random(50000 + round_idx * 31 + len(config_name))
    order = list(range(n_seqs))
    rng.shuffle(order)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    accum_kl = accum_ce = accum_cnt = 0.0
    kl_start = kl_end = 0.0
    losses = []

    for micro_idx, si in enumerate(order):
        x = seqs[si : si + 1].cuda()
        targets = x[0, 1:].contiguous()
        h = student_forward_hidden(model, x, kv_cfg)
        kl_v, ce_v = chunked_weighted_kl_ce_backward(
            model.lm_head, h, targets, wts[si],
            t_idx[si], t_logp[si], t_rest[si],
            ce_weight=ce_weight, lm_chunk=256, grad_scale=1.0 / grad_accum,
        )
        accum_kl += kl_v
        accum_ce += ce_v
        accum_cnt += 1
        del h

        if (micro_idx + 1) % grad_accum == 0 or (micro_idx + 1) == len(order):
            if opt_step < warmup:
                cur_lr = lr_peak * (opt_step + 1) / warmup
            else:
                prog = (opt_step - warmup) / max(1, total_steps - warmup)
                cur_lr = lr_peak * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            mkl, mce = accum_kl / accum_cnt, accum_ce / accum_cnt
            losses.append({"step": opt_step, "kl": round(mkl, 4), "ce": round(mce, 4)})
            if opt_step == 1:
                kl_start = mkl
            kl_end = mkl
            if opt_step % 10 == 0 or opt_step == 1 or opt_step == total_steps:
                print(f"  [{config_name}] step {opt_step:2d}/{total_steps} | KL={mkl:.4f} CE={mce:.4f} lr={cur_lr:.2e} ({time.perf_counter()-t0:.0f}s)")
            accum_kl = accum_ce = accum_cnt = 0.0

    del optimizer
    torch.cuda.empty_cache()
    merge_all_lora(model)

    ev = eval_config(model, tokenizer, kv_cfg, coherent_doc, teacher_coh_lp, f"{config_name}_r{round_idx:03d}")
    # Always save updated live checkpoint atomically
    save_ckpt_atomic(model, tokenizer, kv_cfg, ckpt_dir, ckpt_dir)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "config": config_name,
        "lr_peak": lr_peak,
        "train_kl_start": round(kl_start, 4),
        "train_kl_end": round(kl_end, 4),
        "train_kl_mean_last10": round(sum(x["kl"] for x in losses[-10:]) / max(1, len(losses[-10:])), 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "eval": ev,
    }


def append_progress_md(round_idx: int, state: dict, r4: Optional[dict], r8: Optional[dict]) -> None:
    if not PROGRESS_MD.exists():
        PROGRESS_MD.write_text(
            "# Continuous Local Distillation Log\n\n"
            "| Round | Config | Total Tokens | Coherent 16K KL | Top-1 | NIAH (8/16/32K) | Pfx-3 | MN-16K | Train KL |\n"
            "|---:|---|---:|---:|---:|---|---:|---:|---:|\n"
        )
    lines = []
    if r4:
        e = r4["eval"]
        lines.append(
            f"| {round_idx} | 10G_loopshare_4KV (2.84 GiB) | {state['tokens_trained_4kv']/1e6:.2f}M | "
            f"{e['coherent_16k']['kl']:.4f} | {e['coherent_16k']['top1_agree']*100:.1f}% | "
            f"{e['niah_8k']['hits']}/5, {e['niah_16k']['hits']}/5, {e['niah_32k']['hits']}/4 | "
            f"{e['niah_total_pfx3']}/14 | {e['multi_needle_16k']['hits']}/3 | {r4['train_kl_mean_last10']:.3f} |\n"
        )
    if r8:
        e = r8["eval"]
        lines.append(
            f"| {round_idx} | 10G_loopshare_8KV (5.68 GiB) | {state['tokens_trained_8kv']/1e6:.2f}M | "
            f"{e['coherent_16k']['kl']:.4f} | {e['coherent_16k']['top1_agree']*100:.1f}% | "
            f"{e['niah_8k']['hits']}/5, {e['niah_16k']['hits']}/5, {e['niah_32k']['hits']}/4 | "
            f"{e['niah_total_pfx3']}/14 | {e['multi_needle_16k']['hits']}/3 | {r8['train_kl_mean_last10']:.3f} |\n"
        )
    with PROGRESS_MD.open("a") as f:
        f.writelines(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seqs", type=int, default=200)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--skip-8kv", action="store_true")
    ap.add_argument("--skip-4kv", action="store_true")
    args = ap.parse_args()

    state = load_state()
    round_idx = state["next_round"]
    kv_cfg = make_kv_config(window_size=2048, sink_tokens=16)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False, trust_remote_code=True)

    # Ensure coherent 16K teacher reference logprobs are cached once on disk (340 MiB)
    coh_doc = build_coherent_long_doc(tokenizer, 16384)
    coh_lp_path = TEMP_DIR / "teacher_coherent_16k_lp.pt"
    if coh_lp_path.exists():
        teacher_coh_lp = torch.load(coh_lp_path, weights_only=True)
    else:
        teacher = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, attn_implementation="sdpa"
        ).eval()
        patch_nanbeige_hybrid_kv(teacher, HybridKVConfig.all_global())
        _, teacher_coh_lp = eval_nll_and_kl(teacher, coh_doc, None, chunk_size=2048, eval_tail_only=1024)
        torch.save(teacher_coh_lp, coh_lp_path)
        del teacher
        gc.collect()
        torch.cuda.empty_cache()

    # Working live checkpoints seeded from warm-start v2 checkpoints
    ckpt_4kv = ROOT / "checkpoints" / "10G_loopshare_4KV_live"
    ckpt_8kv = ROOT / "checkpoints" / "10G_loopshare_8KV_live"
    if not (ckpt_4kv / "model.safetensors").exists():
        shutil.copytree(ROOT / "checkpoints" / "10G_loopshare_4KV_v2", ckpt_4kv, dirs_exist_ok=True)
    if not (ckpt_8kv / "model.safetensors").exists():
        shutil.copytree(ROOT / "checkpoints" / "10G_loopshare_8KV_v2", ckpt_8kv, dirs_exist_ok=True)

    # 1. Stream fresh data & build round teacher cache
    seqs, wts = build_round_chunk(tokenizer, round_idx, args.n_seqs, args.seq_len, 2048, state)
    t_idx, t_logp, t_rest = build_teacher_cache(seqs, topk=args.topk)

    r4_res = r8_res = None
    round_toks = args.n_seqs * args.seq_len

    # 2. Train 4KV (highest leverage: 8 GB laptop @ 512K!)
    if not args.skip_4kv:
        lr_4 = max(3.0e-5, 1.2e-4 * (0.94 ** round_idx))
        r4_res = train_config(
            "10G_loopshare_4KV", ckpt_4kv, train_kv_full=True, lr_peak=lr_4, ce_weight=0.12, lora_r=32,
            seqs=seqs, wts=wts, t_idx=t_idx, t_logp=t_logp, t_rest=t_rest,
            tokenizer=tokenizer, kv_cfg=kv_cfg, coherent_doc=coh_doc, teacher_coh_lp=teacher_coh_lp,
            round_idx=round_idx, grad_accum=args.grad_accum,
        )
        state["tokens_trained_4kv"] += round_toks
        if r4_res["eval"]["coherent_16k"]["kl"] < state["best_kl_4kv"]:
            state["best_kl_4kv"] = round(r4_res["eval"]["coherent_16k"]["kl"], 4)
            shutil.copytree(ckpt_4kv, ROOT / "checkpoints" / "10G_loopshare_4KV_best", dirs_exist_ok=True)

    # 3. Train 8KV (12 GB laptop @ 512K!)
    if not args.skip_8kv:
        lr_8 = max(1.5e-5, 5.0e-5 * (0.94 ** round_idx))
        r8_res = train_config(
            "10G_loopshare_8KV", ckpt_8kv, train_kv_full=False, lr_peak=lr_8, ce_weight=0.10, lora_r=32,
            seqs=seqs, wts=wts, t_idx=t_idx, t_logp=t_logp, t_rest=t_rest,
            tokenizer=tokenizer, kv_cfg=kv_cfg, coherent_doc=coh_doc, teacher_coh_lp=teacher_coh_lp,
            round_idx=round_idx, grad_accum=args.grad_accum,
        )
        state["tokens_trained_8kv"] += round_toks
        if r8_res["eval"]["coherent_16k"]["kl"] < state["best_kl_8kv"]:
            state["best_kl_8kv"] = round(r8_res["eval"]["coherent_16k"]["kl"], 4)
            shutil.copytree(ckpt_8kv, ROOT / "checkpoints" / "10G_loopshare_8KV_best", dirs_exist_ok=True)

    # 4. Save round report & advance state (teacher tensors dropped from RAM immediately!)
    round_report = {
        "round": round_idx,
        "tokens_this_round": round_toks,
        "offsets_after": dict(state["offsets"]),
        "10G_loopshare_4KV": r4_res,
        "10G_loopshare_8KV": r8_res,
    }
    out_file = ROUNDS_DIR / f"round_{round_idx:03d}.json"
    out_file.write_text(json.dumps(round_report, indent=2))
    append_progress_md(round_idx, state, r4_res, r8_res)

    state["next_round"] = round_idx + 1
    save_state(state)
    print(f"\n=== Round {round_idx} COMPLETE -> saved {out_file} ===")


if __name__ == "__main__":
    main()
