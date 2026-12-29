#!/usr/bin/env python3
"""Local BF16 LoRA SFT on Tamaki-3B v1.0 for multi-turn agentic XML tool use.

Reuses the exact FlexAttention hybrid KV + checkpointing + LoRA stack from
distill_a100.py / stage3_grpo.py, with chunked cross-entropy backward so
seq_len up to 12,288 fits comfortably on a 16 GB RTX 5060 Ti.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "scripts"))
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))
from distill_a100 import build_kv_config, disable_flex, load_model, preflight_flex, student_forward_fast
from hybrid_kv import enable_flex_training_attention, patch_nanbeige_hybrid_kv
from stage3_grpo import apply_grpo_lora, lora_state_dict, merge_all_lora_grpo


def chunked_ce_backward(
    lm_head,
    h_student: torch.Tensor,   # [1, L, H], requires_grad=True
    labels: torch.Tensor,      # [L], -100 masked
    lm_chunk: int = 512,
) -> tuple[float, int]:
    """Compute exact masked causal CE loss and propagate grads into h_student."""
    targets = labels[1:]           # [L-1]
    valid_mask = targets != -100
    n_valid = int(valid_mask.sum().item())
    if n_valid <= 0:
        return 0.0, 0

    h_shift = h_student[:, :-1, :].detach()  # [1, L-1, H]
    L1 = h_shift.shape[1]
    g_h = torch.zeros_like(h_student)
    total_nll = 0.0
    inv_n = 1.0 / n_valid

    w_lm = lm_head.weight  # frozen under LoRA
    for s in range(0, L1, lm_chunk):
        e = min(L1, s + lm_chunk)
        tgt_c = targets[s:e]
        if not bool((tgt_c != -100).any().item()):
            continue
        hc = h_shift[0, s:e, :].detach().requires_grad_(True)
        logits = F.linear(hc, w_lm).float()
        loss_c = F.cross_entropy(logits, tgt_c, ignore_index=-100, reduction="sum")
        total_nll += float(loss_c.item())
        (loss_c * inv_n).backward()
        g_h[0, s:e, :].copy_(hc.grad)
        del hc, logits, loss_c

    h_student.backward(g_h)
    return total_nll * inv_n, n_valid


def save_merged_model(model: Any, tok: Any, src_dir: Path, out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for mod in model.modules():
        tw = getattr(mod, "_tied_weights_keys", None)
        if isinstance(tw, list):
            mod._tied_weights_keys = {k: k for k in tw}
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    for fn in ("modeling_nanbeige.py", "configuration_nanbeige.py", "chat_template.jinja", "generation_config.json"):
        src_f = src_dir / fn
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fn)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-model", type=Path, default=Path("results/stage3b_local/grpo/final_model"))
    ap.add_argument("--data", type=Path, default=Path("data/agentic_fix_sft.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/agentic_fix_local"))
    ap.add_argument("--kv-preset", default="10G_loopshare_8KV")
    ap.add_argument("--seq-len", type=int, default=12288)
    ap.add_argument("--window-size", type=int, default=4096)
    ap.add_argument("--sink-tokens", type=int, default=256)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.08)
    ap.add_argument("--lm-chunk", type=int, default=512)
    ap.add_argument("--ckpt-every", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--save-every-steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2028)
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    max_len = max(r["n_tokens"] for r in rows)
    print(
        f"=== AGENTIC FIX BF16 LoRA SFT ===\n"
        f"init={args.init_model} | data={args.data} ({len(rows)} ex, max_len={max_len})\n"
        f"lora r={args.lora_rank} alpha={args.lora_alpha} | lr={args.lr} ga={args.grad_accum} "
        f"epochs={args.epochs} lm_chunk={args.lm_chunk} ckpt_every={args.ckpt_every}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.init_model, trust_remote_code=True)
    model = load_model(str(args.init_model))
    model.train()

    class _C:
        pass
    c = _C()
    c.num_hidden_layers = int(model.config.num_hidden_layers)
    c.num_loops = int(getattr(model.config, "num_loops", 2))
    kv_cfg = build_kv_config(args.kv_preset, c, args.window_size, args.sink_tokens)
    patch_nanbeige_hybrid_kv(model, kv_cfg)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    # Enable FlexAttention at fixed seq_len (falls back to dense SDPA if unavailable)
    try:
        enable_flex_training_attention(model, args.seq_len)
        if preflight_flex(model, args.seq_len):
            flex_ok = True
        else:
            disable_flex(model)
            flex_ok = False
        print(f"[flex] flex_ok={flex_ok} at seq_len={args.seq_len}", flush=True)
    except Exception as e:
        disable_flex(model)
        flex_ok = False
        print(f"[flex] fallback to dense SDPA ({e})", flush=True)

    lora_params = apply_grpo_lora(model, r=args.lora_rank, alpha=args.lora_alpha)
    n_trainable = sum(p.numel() for p in lora_params)
    print(f"[lora] trainable params: {n_trainable:,} ({len(lora_params)} tensors)", flush=True)

    try:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(lora_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
        print("[opt] using AdamW8bit", flush=True)
    except Exception as e:
        opt = torch.optim.AdamW(lora_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay, fused=True)
        print(f"[opt] AdamW8bit unavailable ({e}); using torch AdamW fused", flush=True)

    # Schedule
    rng = random.Random(args.seed)
    total_micro = len(rows) * args.epochs
    total_opt_steps = max(1, total_micro // args.grad_accum)
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)
    warmup_steps = max(1, int(total_opt_steps * args.warmup_frac))

    def get_lr(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return args.lr * (step_idx + 1) / warmup_steps
        prog = (step_idx - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    state_path = args.out_dir / "state.json"
    t0 = time.time()
    opt_step = 0
    accum_count = 0
    accum_loss = 0.0
    accum_tok = 0
    accum_loss_tok = 0
    total_tok = 0
    total_loss_tok = 0
    history: list[dict[str, Any]] = []
    opt.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for idx in order:
            if args.max_steps > 0 and opt_step >= args.max_steps:
                break
            rec = rows[idx]
            ids = rec["input_ids"]
            lbls = rec["labels"]
            orig_len = len(ids)
            if orig_len > args.seq_len:
                ids = ids[: args.seq_len]
                lbls = lbls[: args.seq_len]
            if flex_ok and len(ids) < args.seq_len:
                pad_n = args.seq_len - len(ids)
                ids = ids + [pad_id] * pad_n
                lbls = lbls + [-100] * pad_n
            x = torch.tensor(ids, dtype=torch.long, device="cuda").unsqueeze(0)
            y = torch.tensor(lbls, dtype=torch.long, device="cuda")

            h_s = student_forward_fast(
                model,
                x,
                kv_cfg,
                ckpt_every=args.ckpt_every,
                compiled_mods=None,
            )
            loss_val, n_valid = chunked_ce_backward(model.lm_head, h_s, y, lm_chunk=args.lm_chunk)
            del h_s, x, y

            # Normalize gradients across grad_accum microbatches
            accum_count += 1
            accum_loss += loss_val
            accum_tok += rec["n_tokens"]
            accum_loss_tok += n_valid
            total_tok += rec["n_tokens"]
            total_loss_tok += n_valid

            if accum_count >= args.grad_accum:
                for p in lora_params:
                    if p.grad is not None:
                        p.grad.div_(accum_count)
                gnorm = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
                cur_lr = get_lr(opt_step)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

                avg_loss = accum_loss / accum_count
                peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
                elapsed = time.time() - t0
                tok_s = total_tok / max(1e-6, elapsed)
                print(
                    f"[sft] step {opt_step:3d}/{total_opt_steps} | loss={avg_loss:.4f} gnorm={gnorm:.3f} "
                    f"lr={cur_lr:.2e} | tok={total_tok/1e6:.2f}M loss_tok={total_loss_tok/1e3:.0f}k "
                    f"({tok_s:.0f} tok/s) | peak={peak_gib:.2f}GiB wall={elapsed/60:.1f}m",
                    flush=True,
                )
                history.append({
                    "step": opt_step,
                    "loss": round(avg_loss, 5),
                    "gnorm": round(gnorm, 4),
                    "lr": cur_lr,
                    "tokens": total_tok,
                    "loss_tokens": total_loss_tok,
                    "peak_gib": round(peak_gib, 2),
                    "wall_min": round(elapsed / 60.0, 2),
                })
                state_path.write_text(json.dumps({
                    "step": opt_step,
                    "total_steps": total_opt_steps,
                    "tokens_seen": total_tok,
                    "loss_tokens_seen": total_loss_tok,
                    "last_loss": round(avg_loss, 5),
                    "history": history[-100:],
                }, indent=2))

                if args.save_every_steps > 0 and opt_step % args.save_every_steps == 0:
                    ckpt = args.out_dir / f"lora_step_{opt_step:04d}.pt"
                    torch.save(lora_state_dict(model), ckpt)
                    print(f"[sft] saved adapter {ckpt}", flush=True)

                accum_count = 0
                accum_loss = 0.0
                accum_tok = 0
                accum_loss_tok = 0

    # Save final adapter
    final_adapter = args.out_dir / "lora_final.pt"
    torch.save(lora_state_dict(model), final_adapter)
    print(f"[sft] saved final adapter -> {final_adapter}", flush=True)

    if not args.no_merge:
        print("[sft] merging LoRA into BF16 base model ...", flush=True)
        ok = merge_all_lora_grpo(model)
        if ok:
            final_dir = args.out_dir / "final_model"
            save_merged_model(model, tok, args.init_model, final_dir)
            print(f"[sft] saved merged BF16 model -> {final_dir}", flush=True)
        else:
            print("[sft] WARNING: merge failed; adapter only saved.", flush=True)

    print(f"[sft] DONE in {(time.time() - t0)/60:.1f}m | steps={opt_step} | tok={total_tok:,}", flush=True)


if __name__ == "__main__":
    main()
