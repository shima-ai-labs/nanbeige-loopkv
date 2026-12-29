#!/usr/bin/env python3
"""Fast position-bucketed exact KV ablation (RTX 5060 Ti, BF16, zero training).

Directly answers: Is the Nanbeige4.3-3B -> Tamaki-3B quality gap primarily:
  (a) training-limited / weight-drift (shows up even at pos < 4096 before eviction),
  (b) shared-KV-limited (persists at all_global / W=8192, or drops when unsharing), or
  (c) sliding-window / sink-limited (KL spikes right after pos > 4096 and drops with W/sink)?

Computes exact full-vocab KL(p_teacher || p_student), dNLL, and top-1 agreement
bucketed by absolute token position across two long sequences:
  1. code_16k: transformers/modeling_utils.py (16,384 tok, coherent code doc)
  2. agentic_long: longest real multi-turn noisy trajectory in data/agentic_fix_sft.jsonl
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hybrid_kv import HybridKVConfig, patch_nanbeige_hybrid_kv

TEACHER_ID = "Nanbeige/Nanbeige4.3-3B"
STUDENT_ID = "shima-ai/Tamaki-3B"

BUCKETS: List[Tuple[str, int, int]] = [
    ("0-256", 0, 256),
    ("256-2K", 256, 2048),
    ("2K-4K", 2048, 4096),
    ("4K-8K", 4096, 8192),
    ("8K-12K", 8192, 12288),
    ("12K-16K", 12288, 16384),
]


def load_code_16k(tok) -> torch.Tensor:
    import transformers
    p = Path(transformers.__file__).parent / "modeling_utils.py"
    ids = tok.encode(p.read_text(encoding="utf-8", errors="ignore"), add_special_tokens=False)
    return torch.tensor(ids[:16384], dtype=torch.long)


def load_agentic_long() -> Optional[torch.Tensor]:
    p = ROOT / "data" / "agentic_fix_sft.jsonl"
    if not p.exists():
        return None
    best = None
    best_len = 0
    for line in p.open():
        r = json.loads(line)
        n = int(r.get("n_tokens") or len(r.get("input_ids", [])))
        if n > best_len:
            best_len = n
            best = r["input_ids"]
    if best is None:
        return None
    return torch.tensor(best[:16384], dtype=torch.long)


@torch.inference_mode()
def run_teacher_logprobs_cpu(
    model,
    seq: torch.Tensor,
    chunk_size: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return CPU buffers for next-token prediction over seq:
    - t_nll: [L-1] fp32
    - t_top1: [L-1] int32
    - t_lse_or_lp: stores exact fp16 top-128? No, we store full-vocab logprobs in bf16 on CPU (~5.4 GB max).
    Wait: for exact streaming full-vocab KL without huge GPU peak, chunk_size=1024 on GPU uses ~340 MB logits.
    """
    L = int(seq.numel())
    device = next(model.parameters()).device
    vocab_size = int(model.config.vocab_size)
    # Allocate full teacher logprobs on CPU in bfloat16 (16384 * 166144 * 2 ~ 5.4 GB)
    t_lp_cpu = torch.empty((L - 1, vocab_size), dtype=torch.bfloat16, device="cpu")
    t_nll = torch.empty((L - 1,), dtype=torch.float32, device="cpu")
    t_top1 = torch.empty((L - 1,), dtype=torch.int32, device="cpu")

    past = None
    for s in range(0, L, chunk_size):
        e = min(L, s + chunk_size)
        x = seq[s:e].unsqueeze(0).to(device)
        out = model(input_ids=x, past_key_values=past, use_cache=True)
        past = out.past_key_values
        # Hidden states / logits: need prediction at positions [s, e-1] -> targets [s+1, e]
        # To avoid boundary gap, we compute logits for x[s:e] and shift globally using previous last logit.
        logits = out.logits[0].float()  # [cur, V]
        if s > 0:
            prev_logits = prev_last_logit.unsqueeze(0)  # [1, V]
            pred_logits = torch.cat([prev_logits, logits[:-1]], dim=0)  # predicts seq[s:e]
            t_start = s - 1
            t_end = e - 1
            targets = seq[s:e].to(device)
        else:
            pred_logits = logits[:-1]  # predicts seq[1:e]
            t_start = 0
            t_end = e - 1
            targets = seq[1:e].to(device)
        prev_last_logit = logits[-1].clone()
        if pred_logits.shape[0] > 0:
            lp = F.log_softmax(pred_logits, dim=-1)
            nll = -lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            top1 = lp.argmax(dim=-1).to(torch.int32)
            t_lp_cpu[t_start:t_end].copy_(lp.to(torch.bfloat16), non_blocking=False)
            t_nll[t_start:t_end].copy_(nll.cpu())
            t_top1[t_start:t_end].copy_(top1.cpu())
        del logits, pred_logits
    del past
    torch.cuda.empty_cache()
    return t_lp_cpu, t_nll, t_top1


@torch.inference_mode()
def eval_student_vs_teacher(
    model,
    seq: torch.Tensor,
    t_lp_cpu: torch.Tensor,
    t_nll: torch.Tensor,
    t_top1: torch.Tensor,
    chunk_size: int = 1024,
) -> Dict[str, dict]:
    L = int(seq.numel())
    device = next(model.parameters()).device
    s_kl = torch.empty((L - 1,), dtype=torch.float32, device="cpu")
    s_nll = torch.empty((L - 1,), dtype=torch.float32, device="cpu")
    s_agree = torch.empty((L - 1,), dtype=torch.float32, device="cpu")

    past = None
    for s in range(0, L, chunk_size):
        e = min(L, s + chunk_size)
        x = seq[s:e].unsqueeze(0).to(device)
        out = model(input_ids=x, past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0].float()
        if s > 0:
            pred_logits = torch.cat([prev_last_logit.unsqueeze(0), logits[:-1]], dim=0)
            t_start, t_end = s - 1, e - 1
            targets = seq[s:e].to(device)
        else:
            pred_logits = logits[:-1]
            t_start, t_end = 0, e - 1
            targets = seq[1:e].to(device)
        prev_last_logit = logits[-1].clone()
        if pred_logits.shape[0] > 0:
            lp_s = F.log_softmax(pred_logits, dim=-1)
            lp_t = t_lp_cpu[t_start:t_end].to(device=device, dtype=torch.float32)
            # Exact forward KL(p_t || p_s) = sum_v exp(lp_t) * (lp_t - lp_s)
            p_t = torch.exp(lp_t)
            lp_t.sub_(lp_s).mul_(p_t)
            kl = lp_t.sum(dim=-1).clamp(min=0.0)
            nll = -lp_s.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            top1_s = lp_s.argmax(dim=-1).to(torch.int32)
            agree = (top1_s == t_top1[t_start:t_end].to(device)).float()
            s_kl[t_start:t_end].copy_(kl.cpu())
            s_nll[t_start:t_end].copy_(nll.cpu())
            s_agree[t_start:t_end].copy_(agree.cpu())
            del lp_s, lp_t, p_t, kl, nll, top1_s, agree
        del logits, pred_logits
    del past
    torch.cuda.empty_cache()

    res: Dict[str, dict] = {}
    dnll = s_nll - t_nll
    for name, lo, hi in BUCKETS:
        if lo >= L - 1:
            continue
        hi_c = min(hi, L - 1)
        res[name] = {
            "n": int(hi_c - lo),
            "kl": float(s_kl[lo:hi_c].mean().item()),
            "nll": float(s_nll[lo:hi_c].mean().item()),
            "t_nll": float(t_nll[lo:hi_c].mean().item()),
            "dnll": float(dnll[lo:hi_c].mean().item()),
            "top1": float(s_agree[lo:hi_c].mean().item()),
        }
    res["ALL"] = {
        "n": int(L - 1),
        "kl": float(s_kl.mean().item()),
        "nll": float(s_nll.mean().item()),
        "t_nll": float(t_nll.mean().item()),
        "dnll": float(dnll.mean().item()),
        "top1": float(s_agree.mean().item()),
    }
    return res


def make_kv_cfg_from_template(
    sw_pattern: List[bool],
    shared_kv_from: List[Optional[int]],
    window_size: Optional[int],
    sink_tokens: int,
    unshare: bool = False,
    all_global: bool = False,
) -> HybridKVConfig:
    n = len(sw_pattern)
    if all_global:
        return HybridKVConfig.all_global(num_physical_layers=n // 2, num_loops=2)
    win = [window_size if flag else None for flag in sw_pattern]
    sh = [None] * n if unshare else list(shared_kv_from)
    return HybridKVConfig(
        num_physical_layers=n // 2,
        num_loops=2,
        window_sizes=win,
        sink_tokens=sink_tokens,
        shared_kv_from=sh,
    )


def print_table(seq_name: str, results: Dict[str, Dict[str, dict]]) -> None:
    bnames = [b[0] for b in BUCKETS if b[0] in next(iter(results.values()))]
    print(f"\n=== {seq_name} | Exact KL(p_teacher || p_student) by token position ===", flush=True)
    hdr = f"{'config':<28s}" + "".join(f"{b:>9s}" for b in bnames) + f"{'ALL':>9s} | {'dNLL':>7s} {'top1%':>6s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for cname, bmap in results.items():
        row = f"{cname:<28s}"
        for b in bnames:
            row += f"{bmap[b]['kl']:9.4f}"
        a = bmap["ALL"]
        row += f"{a['kl']:9.4f} | {a['dnll']:+7.4f} {a['top1']*100:5.1f}%"
        print(row, flush=True)


def main() -> None:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TEACHER_ID, use_fast=False, trust_remote_code=True)
    s_cfg = AutoConfig.from_pretrained(STUDENT_ID, trust_remote_code=True)
    sw_pattern = list(s_cfg.sliding_window_pattern)
    shared_kv = list(s_cfg.shared_kv_from)
    print(f"Tamaki pattern: {sum(not x for x in sw_pattern)}G / {sum(bool(x) for x in sw_pattern)}S, "
          f"shared={sum(x is not None for x in shared_kv)}, W={s_cfg.sliding_window}, sink={s_cfg.sliding_window_sink_tokens}", flush=True)

    seqs: List[Tuple[str, torch.Tensor]] = [("code_16k", load_code_16k(tok))]
    ag = load_agentic_long()
    if ag is not None:
        seqs.append((f"agentic_{ag.numel()}", ag))
    for name, s in seqs:
        print(f"Sequence {name}: {s.numel()} tokens", flush=True)

    all_out: Dict[str, Dict[str, Dict[str, dict]]] = {}

    for seq_name, seq in seqs:
        print(f"\n--- Running teacher baseline for {seq_name} ({seq.numel()} tok) ---", flush=True)
        teacher = AutoModelForCausalLM.from_pretrained(
            TEACHER_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, attn_implementation="sdpa"
        ).eval()
        patch_nanbeige_hybrid_kv(teacher, HybridKVConfig.all_global())
        t_lp, t_nll, t_top1 = run_teacher_logprobs_cpu(teacher, seq, chunk_size=512)
        print(f"  teacher NLL={t_nll.mean().item():.4f} (PPL={math.exp(t_nll.mean().item()):.2f})", flush=True)

        seq_res: Dict[str, Dict[str, dict]] = {}
        # Zero-shot teacher weights under Tamaki's hybrid mask
        for label, kv_cfg, cs in [
            ("stock_sanity_all_global", make_kv_cfg_from_template(sw_pattern, shared_kv, None, 0, all_global=True), 256),
            ("stock_10G_W4096_s256", make_kv_cfg_from_template(sw_pattern, shared_kv, 4096, 256), 512),
            ("stock_10G_W8192_s256", make_kv_cfg_from_template(sw_pattern, shared_kv, 8192, 256), 512),
            ("stock_10G_W8192_s2048", make_kv_cfg_from_template(sw_pattern, shared_kv, 8192, 2048), 512),
            ("stock_10G_noshare_W4096", make_kv_cfg_from_template(sw_pattern, shared_kv, 4096, 256, unshare=True), 512),
        ]:
            ts = time.time()
            patch_nanbeige_hybrid_kv(teacher, kv_cfg)
            m = eval_student_vs_teacher(teacher, seq, t_lp, t_nll, t_top1, chunk_size=cs)
            seq_res[label] = m
            print(f"  [{label:<26s}] ALL KL={m['ALL']['kl']:.4f} dNLL={m['ALL']['dnll']:+.4f} top1={m['ALL']['top1']*100:.1f}% ({time.time()-ts:.1f}s)", flush=True)

        del teacher
        gc.collect()
        torch.cuda.empty_cache()

        # Student: shima-ai/Tamaki-3B
        student = AutoModelForCausalLM.from_pretrained(
            STUDENT_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, attn_implementation="sdpa"
        ).eval()
        for label, kv_cfg, cs in [
            ("tamaki_v1_W4096_s256", make_kv_cfg_from_template(sw_pattern, shared_kv, 4096, 256), 512),
            ("tamaki_v1_W8192_s256", make_kv_cfg_from_template(sw_pattern, shared_kv, 8192, 256), 512),
            ("tamaki_v1_W4096_s2048", make_kv_cfg_from_template(sw_pattern, shared_kv, 4096, 2048), 512),
            ("tamaki_v1_W8192_s2048", make_kv_cfg_from_template(sw_pattern, shared_kv, 8192, 2048), 512),
            ("tamaki_v1_noshare_W4096", make_kv_cfg_from_template(sw_pattern, shared_kv, 4096, 256, unshare=True), 512),
            ("tamaki_v1_all_global", make_kv_cfg_from_template(sw_pattern, shared_kv, None, 0, all_global=True), 256),
        ]:
            ts = time.time()
            patch_nanbeige_hybrid_kv(student, kv_cfg)
            m = eval_student_vs_teacher(student, seq, t_lp, t_nll, t_top1, chunk_size=cs)
            seq_res[label] = m
            print(f"  [{label:<26s}] ALL KL={m['ALL']['kl']:.4f} dNLL={m['ALL']['dnll']:+.4f} top1={m['ALL']['top1']*100:.1f}% ({time.time()-ts:.1f}s)", flush=True)

        del student, t_lp, t_nll, t_top1
        gc.collect()
        torch.cuda.empty_cache()

        print_table(seq_name, seq_res)
        all_out[seq_name] = seq_res

    out_path = ROOT / "results" / "kv_position_ablation.json"
    out_path.write_text(json.dumps(all_out, indent=2))
    print(f"\nSaved {out_path} in {(time.time()-t0)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
