#!/usr/bin/env python3
"""Stage 2 long-CoT & prompt-pinned-sink recovery trainer for Nanbeige4.3-3B-SWA.

Targets the exact failure modes diagnosed on step_0001900:
  1. Prompt forgetting past W=4096 -> raises sink_tokens from 16 -> 256
     (pins system prompt + typical user question in all 23 sliding layers).
  2. Never saw properly closed </think> or >2.2K-tok reasoning traces in Stage 1
     -> streams real long single-doc <think>...</think> traces (OpenThoughts +
     OpenCodeReasoning, NO 9000-char clip, preserving real </think>!) plus
     scattered 16K retrieval/var_tracking/frequent_key and FineWeb.
  3. Up-weights KL+CE loss on tokens past W=4096 (2.0x) and </think>+answer (4.0x)
     so the 10 global slots learn to carry prompts & derivations across W.
  4. Hard wall-time cap (--max-minutes 300 -> <= ~$3.25 at $0.65/h on A100!).

Starts from Stage 1 final_model/ with FP32-master Muon + analytic KL + compiled
MLP/RMSNorm wrappers + full grad checkpointing (safe VRAM at seq_len=16384).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hybrid_kv import HybridKVConfig, patch_nanbeige_hybrid_kv, enable_flex_training_attention
from distill_a100 import (
    _build_compiled_layer_wrappers,
    build_kv_config,
    load_model,
    online_full_vocab_kl_analytic_backward,
    preflight_flex,
    student_forward_fast,
    write_model_dir,
)
from distill_research_v2 import (
    find_ref_modeling_dir,
    make_frequent_key_text,
    make_retrieval_text,
    make_var_tracking_text,
)
from transformers import AutoTokenizer


def _id_list(x) -> List[int]:
    if hasattr(x, "input_ids"):
        x = x.input_ids
    elif isinstance(x, dict):
        x = x["input_ids"]
    if x and isinstance(x[0], list):
        x = x[0]
    return [int(t) for t in x]


def _build_weighted_chat_seq(tok, user_text: str, think_text: str, ans_text: str,
                             seq_len: int, window_size: int, enable_thinking: bool = True,
                             ans_weight: float = 4.0, post_w_mult: float = 2.0):
    """Render chat keeping REAL <think>...</think> intact, no 9K-char clip!"""
    if enable_thinking and think_text.strip():
        assistant_content = f"<think>\n{think_text.strip()}\n</think>\n\n{ans_text.strip()}"
        # Render prompt ending at <think>\n, then encode continuation directly so
        # </think> is NEVER stripped by the chat template.
        prefix_ids = _id_list(tok.apply_chat_template(
            [{"role": "user", "content": user_text.strip()}],
            add_generation_prompt=True, enable_thinking=True, tokenize=True,
        ))
        cont_ids = _id_list(tok.encode(
            f"{think_text.strip()}\n</think>\n\n{ans_text.strip()}<|im_end|>\n",
            add_special_tokens=False,
        ))
        full_ids = prefix_ids + cont_ids
        ans_start = len(prefix_ids)
    else:
        msgs = [
            {"role": "user", "content": user_text.strip()},
            {"role": "assistant", "content": ans_text.strip()},
        ]
        full_ids = _id_list(tok.apply_chat_template(msgs, add_generation_prompt=False, enable_thinking=False, tokenize=True))
        prefix_ids = _id_list(tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, enable_thinking=False, tokenize=True))
        ans_start = min(len(prefix_ids), len(full_ids))

    if len(full_ids) < 256:
        return None
    if len(full_ids) > seq_len:
        # Preserve FULL user prompt (for prompt-pinned sink learning!) + tail
        # containing </think> and final answer whenever possible.
        head_keep = min(len(prefix_ids) + 64, seq_len // 3)
        tail_keep = seq_len - head_keep
        # Only keep if </think> stays in the tail OR take natural prefix
        if enable_thinking and (len(full_ids) - tail_keep) > ans_start:
            full_ids = full_ids[:head_keep] + full_ids[-tail_keep:]
        else:
            full_ids = full_ids[:seq_len]

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    real_len = len(full_ids)
    if real_len < seq_len:
        full_ids = full_ids + [pad_id] * (seq_len - real_len)

    wts = [0.0] * (seq_len - 1)
    for t in range(1, real_len):
        base = ans_weight if t >= ans_start else 0.75
        if t >= window_size:
            base *= post_w_mult
        wts[t - 1] = base
    return torch.tensor(full_ids, dtype=torch.long), torch.tensor(wts, dtype=torch.float32)


def _stream_long_cot(tok, seq_len: int, window_size: int, n_total: int, seed: int):
    """Build Stage 2 batch items:
      ~60% real long <think>...</think> (OpenThoughts + OpenCodeReasoning, >3K tok)
      ~25% exact 16K scattered synthetic (retrieval / var_tracking / frequent_key)
      ~15% FineWeb long documents
    """
    from datasets import load_dataset
    rng = random.Random(seed)

    n_ot = int(n_total * 0.35)
    n_oc = int(n_total * 0.25)
    n_syn = int(n_total * 0.25)
    n_fw = n_total - n_ot - n_oc - n_syn

    items = []

    # 1. OpenThoughts long <think>...</think>
    print(f"[s2-data] streaming OpenThoughts (target={n_ot} long <think> traces)...", flush=True)
    ds_ot = load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True)
    got_ot = 0
    for row in ds_ot:
        if got_ot >= n_ot:
            break
        convs = row.get("conversations", [])
        if not isinstance(convs, list) or len(convs) < 2:
            continue
        u = convs[0].get("value", "")
        a = convs[1].get("value", "")
        if not (isinstance(u, str) and isinstance(a, str) and 40 < len(u) < 4000):
            continue
        if "<|begin_of_thought|>" in a and "<|end_of_thought|>" in a:
            th = a.split("<|begin_of_thought|>", 1)[1].split("<|end_of_thought|>", 1)[0]
            rest = a.split("<|end_of_thought|>", 1)[1]
            rest = rest.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()
            # Filter for genuinely long CoT (> 14000 chars ~= > 3.5K-4K+ tok) so sequences actually exercise > W=4096!
            if len(th) < 14000 or len(rest) < 40:
                continue
            ex = _build_weighted_chat_seq(tok, u, th, rest, seq_len, window_size, enable_thinking=True)
            if ex is not None:
                items.append(ex); got_ot += 1
    print(f"[s2-data] got {got_ot}/{n_ot} OpenThoughts", flush=True)

    # 2. OpenCodeReasoning long <think>...</think>
    print(f"[s2-data] streaming OpenCodeReasoning (target={n_oc} long <think> traces)...", flush=True)
    ds_oc = load_dataset("nvidia/OpenCodeReasoning", name="split_0", split="split_0", streaming=True)
    got_oc = 0
    for row in ds_oc:
        if got_oc >= n_oc:
            break
        u = row.get("input", "")
        out = row.get("output", "")
        if not (isinstance(u, str) and isinstance(out, str) and 30 < len(u) < 4500):
            continue
        if "<think>" in out and "</think>" in out:
            th = out.split("<think>", 1)[1].split("</think>", 1)[0]
            rest = out.split("</think>", 1)[1].strip()
            if len(th) < 14000 or len(rest) < 40:
                continue
            ex = _build_weighted_chat_seq(tok, u, th, rest, seq_len, window_size, enable_thinking=True)
            if ex is not None:
                items.append(ex); got_oc += 1
    print(f"[s2-data] got {got_oc}/{n_oc} OpenCodeReasoning", flush=True)

    # 3. 16K scattered synthetic (retrieval / var_tracking / frequent_key)
    print(f"[s2-data] building {n_syn} synthetic {seq_len}-tok tasks...", flush=True)
    tasks = ["retrieval", "var_tracking", "frequent_key"]
    for i in range(n_syn):
        task = tasks[i % 3]
        if task == "retrieval":
            q, a = make_retrieval_text(tok, seq_len, rng)
        elif task == "var_tracking":
            q, a = make_var_tracking_text(tok, seq_len, rng)
        else:
            q, a = make_frequent_key_text(tok, seq_len, rng)
        ex = _build_weighted_chat_seq(tok, q, "", a, seq_len, window_size, enable_thinking=False, ans_weight=8.0, post_w_mult=1.5)
        if ex is not None:
            items.append(ex)

    # 4. FineWeb long packed docs (preserves general perplexity)
    print(f"[s2-data] streaming {n_fw} FineWeb {seq_len}-tok docs...", flush=True)
    ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    buf: List[int] = []
    got_fw = 0
    for row in ds_fw:
        txt = row.get("text", "")
        if len(txt) > 1000:
            buf.extend(tok.encode(txt + "\n\n", add_special_tokens=False))
        while len(buf) >= seq_len and got_fw < n_fw:
            chunk = buf[:seq_len]; buf = buf[seq_len:]
            wts = [2.0 if t >= window_size else 1.0 for t in range(1, seq_len)]
            items.append((torch.tensor(chunk, dtype=torch.long), torch.tensor(wts, dtype=torch.float32)))
            got_fw += 1
        if got_fw >= n_fw:
            break

    rng.shuffle(items)
    print(f"[s2-data] total ready: {len(items)} seqs x {seq_len} tok = {len(items)*seq_len/1e6:.2f}M tok", flush=True)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="Nanbeige/Nanbeige4.3-3B")
    ap.add_argument("--init-model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--window-size", type=int, default=4096)
    ap.add_argument("--sink-tokens", type=int, default=256)
    ap.add_argument("--target-tokens", type=int, default=12_000_000)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--ce-weight", type=float, default=0.10)
    ap.add_argument("--hidden-cos-weight", type=float, default=0.10)
    ap.add_argument("--lm-chunk", type=int, default=1024)
    ap.add_argument("--max-minutes", type=float, default=300.0, help="Hard wall-time cap (300m ~= $3.25 on A100)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--hf-repo", default="alfiwillianz/KVLoop")
    ap.add_argument("--hf-path-prefix", default="10G_loopshare_8KV_250M_stage2")
    ap.add_argument("--dry-data", action="store_true", help="Only verify data pipeline (no GPU training)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.reference, use_fast=False, trust_remote_code=True)
    n_seqs = max(args.grad_accum, int(math.ceil(args.target_tokens / args.seq_len)))
    if args.dry_data:
        items = _stream_long_cot(tok, args.seq_len, args.window_size, min(n_seqs, 8), args.seed)
        for i, (ids, w) in enumerate(items[:4]):
            print(f"  sample {i}: len={len(ids)} w_sum={w.sum():.0f} post_w_mean={w[args.window_size:].mean():.2f}")
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    t_wall0 = time.perf_counter()

    print(f"=== STAGE 2 LONG-COT | init={args.init_model} | seq={args.seq_len} W={args.window_size} S={args.sink_tokens} | target={args.target_tokens:,} | max_min={args.max_minutes} ===", flush=True)
    items = _stream_long_cot(tok, args.seq_len, args.window_size, n_seqs, args.seed)

    ref_modeling_dir = find_ref_modeling_dir()
    teacher = load_model(args.reference).eval()
    all_global = HybridKVConfig.all_global(len(teacher.model.layers), getattr(teacher.config, "num_loops", 2))
    patch_nanbeige_hybrid_kv(teacher, all_global)
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = load_model(args.init_model)
    class _C: pass
    c = _C(); c.num_hidden_layers = int(student.config.num_hidden_layers); c.num_loops = int(getattr(student.config, "num_loops", 2))
    kv_cfg = build_kv_config("10G_loopshare_8KV", c, args.window_size, args.sink_tokens)
    patch_nanbeige_hybrid_kv(student, kv_cfg)

    for p in student.parameters():
        p.requires_grad_(True)
    student.model.embed_tokens.weight.requires_grad_(False)
    student.lm_head.weight.requires_grad_(False)
    trainable = [p for p in student.parameters() if p.requires_grad]
    model_2d = [p for p in trainable if p.ndim == 2]
    model_other = [p for p in trainable if p.ndim != 2]
    master_2d = [p.detach().float().clone().requires_grad_(True) for p in model_2d]
    master_other = [p.detach().float().clone().requires_grad_(True) for p in model_other]
    model_all = model_2d + model_other
    master_all = master_2d + master_other

    opt_main = torch.optim.Muon(
        master_2d, lr=args.lr, weight_decay=args.weight_decay,
        momentum=0.95, nesterov=True, ns_steps=5, adjust_lr_fn="match_rms_adamw",
    )
    opt_other = torch.optim.AdamW(master_other, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)

    enable_flex_training_attention(student, args.seq_len)
    assert preflight_flex(student, args.seq_len), "flex preflight failed at seq_len=" + str(args.seq_len)
    compiled_mods = _build_compiled_layer_wrappers(student)
    for dl in teacher.model.layers:
        dl.mlp = torch.compile(dl.mlp)
        dl.input_layernorm = torch.compile(dl.input_layernorm)
        dl.post_attention_layernorm = torch.compile(dl.post_attention_layernorm)

    student.train()
    total_steps = max(1, len(items) // args.grad_accum)
    warmup = max(2, int(0.10 * total_steps))
    tokens_per_step = args.seq_len * args.grad_accum
    history = []
    tokens_seen = 0
    step = 0
    t_log = time.perf_counter()

    def get_lr(st: int) -> float:
        if st < warmup:
            return args.lr * (st + 1) / warmup
        prog = min(1.0, max(0.0, (st - warmup) / max(1, total_steps - warmup)))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    for st in range(total_steps):
        if (time.perf_counter() - t_wall0) / 60.0 >= args.max_minutes:
            print(f"[stage2] HARD TIME CAP ({args.max_minutes}m) reached at step {st}/{total_steps}; saving & exiting!", flush=True)
            break
        cur_lr = get_lr(st)
        for pg in opt_main.param_groups: pg["lr"] = cur_lr
        for pg in opt_other.param_groups: pg["lr"] = cur_lr
        for sp in model_all: sp.grad = None
        opt_main.zero_grad(set_to_none=True); opt_other.zero_grad(set_to_none=True)

        sum_kl = sum_ce = sum_cos = 0.0
        for mi in range(args.grad_accum):
            ids_cpu, w_cpu = items[st * args.grad_accum + mi]
            x = ids_cpu.unsqueeze(0).cuda()
            targets = x[0, 1:].contiguous()
            w = w_cpu.cuda()
            with torch.inference_mode():
                h_t = teacher.model(input_ids=x, use_cache=False).last_hidden_state.detach()
            # Full grad checkpointing (ckpt_every=1) for safe VRAM at seq_len=16384!
            h_s = student_forward_fast(student, x, kv_cfg, ckpt_every=1, compiled_mods=compiled_mods)
            kl_v, ce_v, cos_v = online_full_vocab_kl_analytic_backward(
                teacher.lm_head, student.lm_head, h_t, h_s, targets, w,
                ce_weight=args.ce_weight, hidden_cos_weight=args.hidden_cos_weight,
                lm_chunk=args.lm_chunk, grad_scale=1.0 / args.grad_accum,
            )
            sum_kl += kl_v; sum_ce += ce_v; sum_cos += cos_v
            del h_t, h_s, x, targets, w

        for mp, sp in zip(master_all, model_all):
            mp.grad = sp.grad.float() if sp.grad is not None else None
            sp.grad = None
        torch.nn.utils.clip_grad_norm_(master_all, 1.0)
        opt_main.step(); opt_other.step()
        opt_main.zero_grad(set_to_none=True); opt_other.zero_grad(set_to_none=True)
        with torch.no_grad():
            for sp, mp in zip(model_all, master_all):
                sp.copy_(mp)

        step += 1
        tokens_seen += tokens_per_step
        mkl, mce, mcos = sum_kl / args.grad_accum, sum_ce / args.grad_accum, sum_cos / args.grad_accum
        history.append({"step": step, "tokens": tokens_seen, "kl": round(mkl, 4), "ce": round(mce, 4), "cos": round(mcos, 4)})
        now = time.perf_counter()
        tps = tokens_per_step / max(1e-6, now - t_log)
        t_log = now
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"  [s2] step {step:3d}/{total_steps} | tok={tokens_seen/1e6:5.2f}M ({tps:5.0f} tok/s) | KL={mkl:.4f} CE={mce:.4f} cos={mcos:.4f} lr={cur_lr:.2e} peak={peak:.1f}GiB wall={(now-t_wall0)/60:.1f}m", flush=True)

    # Export clean final_model (no optimizer.pt, exact HF layout with sink_tokens=256!)
    final_dir = out_dir / "final_model"
    write_model_dir(student, tok, kv_cfg, final_dir, ref_modeling_dir, args.window_size, args.sink_tokens)
    state_out = {
        "stage": 2, "step": step, "tokens_seen": tokens_seen,
        "seq_len": args.seq_len, "window_size": args.window_size, "sink_tokens": args.sink_tokens,
        "lr": args.lr, "wall_min": round((time.perf_counter() - t_wall0) / 60.0, 2),
        "history": history,
    }
    (out_dir / "stage2_state.json").write_text(json.dumps(state_out, indent=2))
    print(f"=== STAGE 2 DONE: {step} steps ({tokens_seen/1e6:.2f}M tok) in {state_out['wall_min']}m -> {final_dir} ===", flush=True)

    # Auto-upload to HF (never prints token!)
    if args.hf_repo:
        htok = os.environ.get("HF_TOKEN", "").strip()
        if not htok and Path("/root/.hf_token").exists():
            htok = Path("/root/.hf_token").read_text().strip()
        if htok:
            from huggingface_hub import HfApi
            api = HfApi(token=htok)
            prefix = args.hf_path_prefix.strip("/")
            print(f"[s2-hf] uploading {final_dir} -> {args.hf_repo}/{prefix}/final_model ...", flush=True)
            api.upload_folder(
                repo_id=args.hf_repo, repo_type="model",
                folder_path=str(final_dir), path_in_repo=f"{prefix}/final_model",
                commit_message=f"Upload Stage 2 ({args.sink_tokens} sink, {args.seq_len} long-CoT)",
            )
            for fn in ("stage2_state.json", "train.log"):
                fp = out_dir / fn
                if fp.exists():
                    api.upload_file(repo_id=args.hf_repo, repo_type="model", path_or_fileobj=str(fp), path_in_repo=f"{prefix}/{fn}", commit_message=f"Upload Stage 2 {fn}")
            (out_dir / "hf_upload_done.json").write_text(json.dumps({"ok": True, "repo": args.hf_repo, "prefix": prefix}, indent=2))
            print("[s2-hf] upload DONE!", flush=True)


if __name__ == "__main__":
    main()
