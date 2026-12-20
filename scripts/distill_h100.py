#!/usr/bin/env python3
"""Production H100 / Multi-GPU Online Full-Vocab KL Self-Distillation for Nanbeige4.3-3B.

Designed for 80 GB GPUs (1x to 8x H100/H200/A100 via `torchrun`):
- Keeps frozen full-KV teacher (7.8 GiB BF16) + student (7.6 GiB BF16) live on GPU
  simultaneously -> exact online full-vocab forward KL (no disk cache needed!).
- Full-parameter fused AdamW training (optional --lora-r for lighter runs).
- True long-context training (default --seq-len 8192, works up to 16K–32K on 80 GB).
- Token-weighted loss (assistant=4.0x, retrieval answer=8.0x, pos>=W=1.0x, pos<W=0.5x).
- Supports the configs via --config:
    10G_loopshare_8KV -> 5.68 GiB @ 512K q4_0 (12 GB laptop @ 512K, 8 GB @ ~400K)
    10G_loopshare_4KV -> 2.84 GiB @ 512K q4_0 (8 GB laptop @ 512K)
    10G_loopshare_2KV -> 1.42 GiB @ 512K q4_0 (4 GB laptop @ 512K w/ IQ3)

Example (1x H100, 50M tok for 8KV):
  python3 scripts/distill_h100.py --config 10G_loopshare_8KV --target-tokens 50000000 --seq-len 8192

Example (8x H100, 500M tok for 2KV):
  torchrun --nproc_per_node=8 scripts/distill_h100.py --config 10G_loopshare_2KV --target-tokens 500000000 --seq-len 8192
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_file, save_file as st_save_file
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint as ckpt_fn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hybrid_kv import HybridKVConfig, compress_gqa_heads, patch_nanbeige_hybrid_kv
from distill_chat import (
    EXCLUDED_PY,
    _make_long_retrieval_item,
    _render_chat_with_weights,
    student_forward_hidden,
)

MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
TOP11_COMB = [1, 2, 6, 8, 9, 10, 11, 15, 30, 38, 39]
BEST_LOOPSHARE_PAIRS = [
    (24, 2), (26, 4), (27, 5), (28, 6), (29, 7),
    (30, 8), (31, 9), (32, 10), (33, 11), (34, 12), (35, 13),
]


def make_kv_config_for(config: str, window_size: int = 2048, sink_tokens: int = 16) -> Tuple[HybridKVConfig, int]:
    shared: List[Optional[int]] = [None] * 44
    for dst, src in BEST_LOOPSHARE_PAIRS:
        shared[dst] = src
    kv_cfg = HybridKVConfig.from_global_slots(
        TOP11_COMB, window_size=window_size, sink_tokens=sink_tokens, shared_kv_from=shared
    )
    gqa_map = {"10G_loopshare_8KV": 8, "10G_loopshare_4KV": 4, "10G_loopshare_2KV": 2}
    return kv_cfg, gqa_map[config]


# ---------------------------------------------------------------------------
# Infinite Streaming Data Generator (UltraChat + OpenThoughts + OpenCode + FineWeb + Multi-Needle)
# ---------------------------------------------------------------------------

def stream_training_items(
    tokenizer,
    seq_len: int,
    window_size: int,
    seed: int,
    rank: int,
    world_size: int,
) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    from datasets import load_dataset

    rng = random.Random(seed + rank * 7919)

    def _safe_iter(loader_fn):
        while True:
            try:
                ds = loader_fn()
                for idx, row in enumerate(ds):
                    if idx % world_size == rank:
                        yield row
            except Exception as e:
                print(f"[rank {rank} warn] stream error: {e}; retrying...")
                time.sleep(2)

    uc_iter = _safe_iter(lambda: load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True))
    ot_iter = _safe_iter(lambda: load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True))
    oc_iter = _safe_iter(lambda: load_dataset("nvidia/OpenCodeReasoning", name="split_0", split="split_0", streaming=True))
    fw_iter = _safe_iter(lambda: load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))

    fw_buf: List[int] = []

    while True:
        u = rng.random()
        try:
            if u < 0.25:
                # Multi-turn chat (non-thinking)
                row = next(uc_iter)
                msgs = [
                    {"role": m["role"], "content": m["content"].strip()}
                    for m in row.get("messages", [])
                    if m.get("role") in ("user", "assistant", "system") and isinstance(m.get("content"), str) and m["content"].strip()
                ]
                if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
                    continue
                ids, wts = _render_chat_with_weights(tokenizer, msgs, seq_len, False, window_size, assistant_weight=4.0)
            elif u < 0.45:
                # Deep reasoning (mix thinking True & False)
                row = next(ot_iter)
                convs = row.get("conversations", [])
                if len(convs) < 2:
                    continue
                usr, ast = convs[0].get("value", ""), convs[1].get("value", "")
                if not (isinstance(usr, str) and isinstance(ast, str) and len(ast) > 80):
                    continue
                use_think = rng.random() < 0.5
                ast = ast.replace("<|begin_of_thought|>", "").replace("<|end_of_thought|>", "\n\n")
                if not use_think and "<|begin_of_solution|>" in ast:
                    ast = ast.split("<|begin_of_solution|>")[-1]
                ast = ast.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()
                msgs = [{"role": "user", "content": usr.strip()}, {"role": "assistant", "content": ast}]
                ids, wts = _render_chat_with_weights(tokenizer, msgs, seq_len, use_think, window_size, assistant_weight=3.5)
            elif u < 0.65:
                # Coding reasoning (OpenCodeReasoning)
                row = next(oc_iter)
                inp = row.get("input", "")
                out = row.get("output", "")
                if not (isinstance(inp, str) and isinstance(out, str) and len(out) > 80):
                    continue
                use_think = rng.random() < 0.5
                msgs = [{"role": "user", "content": inp.strip()}, {"role": "assistant", "content": out.strip()}]
                ids, wts = _render_chat_with_weights(tokenizer, msgs, seq_len, use_think, window_size, assistant_weight=3.5)
            elif u < 0.80:
                # Varied multi-needle long-range exact-copy retrieval (> W=2048)
                ids, wts = _make_long_retrieval_item(tokenizer, seq_len, rng, window_size)
            else:
                # Packed long educational prose (FineWeb-Edu)
                while len(fw_buf) < seq_len:
                    row = next(fw_iter)
                    txt = row.get("text", "")
                    if len(txt) > 300:
                        fw_buf.extend(tokenizer.encode(txt + "\n\n", add_special_tokens=False))
                ids = fw_buf[:seq_len]
                fw_buf = fw_buf[seq_len:]
                wts = [1.0 if t_pos >= window_size else 0.5 for t_pos in range(1, seq_len)]

            if sum(wts) <= 0:
                continue
            yield torch.tensor(ids, dtype=torch.long), torch.tensor(wts, dtype=torch.float32)
        except Exception:
            continue


# ---------------------------------------------------------------------------
# Online Exact Full-Vocab KL + CE Backward (chunked lm_head, zero logit OOM)
# ---------------------------------------------------------------------------

def online_full_vocab_kl_backward(
    teacher_lm_head: nn.Module,
    student_lm_head: nn.Module,
    h_teacher: torch.Tensor,   # [1, L, H] detached
    h_student: torch.Tensor,   # [1, L, H] requires_grad
    targets: torch.Tensor,     # [L-1]
    pos_weights: torch.Tensor, # [L-1]
    ce_weight: float = 0.05,
    hidden_cos_weight: float = 0.10,
    lm_chunk: int = 512,
    grad_scale: float = 1.0,
) -> Tuple[float, float, float]:
    n_pos = targets.shape[0]
    w_sum = pos_weights.sum().clamp(min=1e-6)
    h_det = h_student.detach()
    grad_h = torch.zeros_like(h_det)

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

        hc = h_det[:, s:e, :].clone().requires_grad_(True)
        s_logits = student_lm_head(hc).squeeze(0).float()
        s_logp = F.log_softmax(s_logits, dim=-1)

        # Exact full-vocab forward KL: sum p_t * (log p_t - log p_s)
        kl_vec = (t_prob * (t_logp - s_logp)).sum(dim=-1)
        ce_vec = -s_logp.gather(dim=-1, index=targets[s:e].unsqueeze(-1)).squeeze(-1)

        loss_c = ((kl_vec + ce_weight * ce_vec) * wp).sum() / w_sum
        if hidden_cos_weight > 0:
            cos_vec = 1.0 - F.cosine_similarity(hc.squeeze(0).float(), h_teacher[:, s:e, :].squeeze(0).float(), dim=-1)
            loss_c = loss_c + hidden_cos_weight * (cos_vec * wp).sum() / w_sum
            total_cos += (cos_vec * wp).sum().item()

        (loss_c * grad_scale).backward()
        grad_h[:, s:e, :] = hc.grad
        total_kl += (kl_vec * wp).sum().item()
        total_ce += (ce_vec * wp).sum().item()

    h_student.backward(grad_h)
    w_s = w_sum.item()
    return total_kl / w_s, total_ce / w_s, total_cos / w_s


# ---------------------------------------------------------------------------
# Checkpoint Export
# ---------------------------------------------------------------------------

def save_student_checkpoint(model, tokenizer, kv_cfg: HybridKVConfig, out_dir: Path, ref_ckpt: Optional[str] = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = model.module if isinstance(model, DDP) else model
    raw.config.sliding_window = next((w for w in kv_cfg.window_sizes if w is not None), 2048)
    raw.config.sliding_window_sink_tokens = kv_cfg.sink_tokens
    raw.config.sliding_window_pattern = [w is not None for w in kv_cfg.window_sizes]
    raw.config.shared_kv_from = kv_cfg.shared_kv_from
    raw.config.hybrid_layer_types = [
        "sliding_attention" if (w is not None and kv_cfg.shared_kv_from[i] is None)
        else ("shared_kv" if kv_cfg.shared_kv_from[i] is not None else "full_attention")
        for i, w in enumerate(kv_cfg.window_sizes)
    ]
    raw.config.save_pretrained(out_dir)
    raw.generation_config.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    if ref_ckpt:
        for fn in ("modeling_nanbeige.py", "configuration_nanbeige.py"):
            src = Path(ref_ckpt) / fn
            if src.exists():
                shutil.copy2(src, out_dir / fn)
    sd = {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in raw.state_dict().items()}
    st_save_file(sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    (out_dir / "model.safetensors").chmod(0o644)
    print(f"Saved checkpoint -> {out_dir} ({(out_dir / 'model.safetensors').stat().st_size / 1024**3:.2f} GiB)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=["10G_loopshare_8KV", "10G_loopshare_4KV", "10G_loopshare_2KV"])
    ap.add_argument("--name", default="")
    ap.add_argument("--init-checkpoint", default="")
    ap.add_argument("--target-tokens", type=int, default=50_000_000)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--window-size", type=int, default=2048)
    ap.add_argument("--sink-tokens", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--ce-weight", type=float, default=0.05)
    ap.add_argument("--hidden-cos-weight", type=float, default=0.10)
    ap.add_argument("--save-every-steps", type=int, default=250)
    ap.add_argument("--no-grad-ckpt", action="store_true", help="Disable grad checkpointing when VRAM allows")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Optional DDP init
    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world_size, local_rank = 0, 1, 0
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    run_name = args.name or f"h100_{args.config}_{args.target_tokens // 1_000_000}M"
    kv_cfg, target_kv = make_kv_config_for(args.config, args.window_size, args.sink_tokens)
    stats = kv_cfg.summary_stats(num_kv_heads=target_kv, head_dim=128)
    if rank == 0:
        print(f"=== H100 Online Full-Vocab KL Distillation: {run_name} ===")
        print(f"  config={args.config} (KV={target_kv}), world_size={world_size}, seq_len={args.seq_len}, target_tokens={args.target_tokens:,}")
        print(f"  KV @ 512K q4_0={stats['q4_0_gib_512k']:.2f} GiB | q8_0={stats['q8_0_gib_512k']:.2f} GiB")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False, trust_remote_code=True)

    # Frozen full-KV teacher
    teacher = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map={"": local_rank}, trust_remote_code=True, attn_implementation="sdpa"
    ).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    patch_nanbeige_hybrid_kv(teacher, HybridKVConfig.all_global())

    # Student (full-parameter trainable)
    if args.init_checkpoint:
        p = Path(args.init_checkpoint)
        cfg = AutoConfig.from_pretrained(p, trust_remote_code=True)
        student = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
        sd = st_load_file(str(p / "model.safetensors"))
        student.load_state_dict(sd, strict=True)
        del sd
        student = student.to(device=device, dtype=torch.bfloat16)
        patch_nanbeige_hybrid_kv(student, kv_cfg)
    else:
        student = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, device_map={"": local_rank}, trust_remote_code=True, attn_implementation="sdpa"
        )
        patch_nanbeige_hybrid_kv(student, kv_cfg)
        if target_kv < 8:
            # Capture calibration K/V acts from teacher/student before exact optimal head merge
            st = student.model._hybrid_kv_state
            st["record_kv_acts"] = True
            st["kv_acts"] = {}
            student.set_hybrid_kv_config(HybridKVConfig.all_global())
            cal_iter = stream_training_items(tokenizer, min(4096, args.seq_len), args.window_size, args.seed, 0, 1)
            with torch.inference_mode():
                for _ in range(4):
                    cx, _ = next(cal_iter)
                    _ = student.model(input_ids=cx.unsqueeze(0).to(device), use_cache=False)
            st["record_kv_acts"] = False
            kv_acts = st["kv_acts"]
            student.set_hybrid_kv_config(kv_cfg)
            compress_gqa_heads(student, target_kv_heads=target_kv, method="cluster_act", kv_acts=kv_acts)
            if rank == 0:
                print(f"  Compressed GQA 8 -> {target_kv} via exact activation clustering")
            del kv_acts
            torch.cuda.empty_cache()

    # Freeze embeddings/lm_head for stability & lower optimizer memory; train full trunk!
    for p in student.parameters():
        p.requires_grad_(True)
    student.model.embed_tokens.weight.requires_grad_(False)
    student.lm_head.weight.requires_grad_(False)
    trainable = [p for p in student.parameters() if p.requires_grad]

    if ddp:
        # Synchronize student params from rank 0
        for p in student.parameters():
            dist.broadcast(p.data, src=0)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    tokens_per_step = args.seq_len * args.grad_accum * world_size
    total_steps = max(1, args.target_tokens // tokens_per_step)
    warmup_steps = max(10, int(0.05 * total_steps))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    if rank == 0:
        print(f"  Trainable params: {sum(p.numel() for p in trainable)/1e9:.2f}B | tokens/step={tokens_per_step:,} | total_steps={total_steps}")

    stream = stream_training_items(tokenizer, args.seq_len, args.window_size, args.seed, rank, world_size)
    out_dir = ROOT / "checkpoints" / run_name
    student.train()
    t0 = time.perf_counter()
    tokens_seen = 0

    for step in range(total_steps):
        optimizer.zero_grad(set_to_none=True)
        cur_lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        sum_kl = sum_ce = sum_cos = 0.0
        for _ in range(args.grad_accum):
            x_cpu, w_cpu = next(stream)
            x = x_cpu.unsqueeze(0).to(device)
            targets = x[0, 1:].contiguous()
            w = w_cpu.to(device)

            with torch.inference_mode():
                h_t = teacher.model(input_ids=x, use_cache=False).last_hidden_state.detach()

            h_s = student_forward_hidden(student, x, kv_cfg)
            kl_v, ce_v, cos_v = online_full_vocab_kl_backward(
                teacher.lm_head, student.lm_head, h_t, h_s, targets, w,
                ce_weight=args.ce_weight, hidden_cos_weight=args.hidden_cos_weight,
                grad_scale=1.0 / args.grad_accum,
            )
            sum_kl += kl_v
            sum_ce += ce_v
            sum_cos += cos_v
            del h_t, h_s

        if ddp:
            for p in trainable:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        tokens_seen += tokens_per_step

        if rank == 0 and ((step + 1) % 10 == 0 or step == 0 or (step + 1) == total_steps):
            dt = time.perf_counter() - t0
            tps = tokens_seen / dt
            print(f"  step {step+1:4d}/{total_steps} | tok={tokens_seen/1e6:6.2f}M ({tps:6.0f} tok/s) | "
                  f"KL={sum_kl/args.grad_accum:.4f} CE={sum_ce/args.grad_accum:.4f} cos={sum_cos/args.grad_accum:.4f} | lr={cur_lr:.2e}")

        if rank == 0 and (step + 1) % args.save_every_steps == 0:
            save_student_checkpoint(student, tokenizer, kv_cfg, out_dir, ref_ckpt=args.init_checkpoint or None)

    if rank == 0:
        save_student_checkpoint(student, tokenizer, kv_cfg, out_dir, ref_ckpt=args.init_checkpoint or None)
        print(f"=== Done {run_name}: {tokens_seen:,} tokens in {(time.perf_counter()-t0)/3600:.2f} hrs ===")

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
