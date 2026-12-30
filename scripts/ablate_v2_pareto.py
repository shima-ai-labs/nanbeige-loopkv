#!/usr/bin/env python3
"""Zero-training v2 KV Pareto frontier on raw Nanbeige/Nanbeige4.3-3B (RTX 5060 Ti).

Sweeps global-slot count (11G/12G/14G/16G/22G), loop-KV sharing (on/off),
sliding window W (4096/8192), and sink_tokens (256/2048/4096) on code_16k
and agentic_12286, reporting exact KL(p_teacher || p_student) alongside
analytical 512K KV-cache GiB (BF16 and q4_0).
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ablate_kv_position_kl import (
    TEACHER_ID,
    STUDENT_ID,
    eval_student_vs_teacher,
    load_agentic_long,
    load_code_16k,
    run_teacher_logprobs_cpu,
)
from hybrid_kv import HybridKVConfig, patch_nanbeige_hybrid_kv


def kv_gib_at_ctx(kv_cfg: HybridKVConfig, ctx: int, n_kv_heads: int = 8, head_dim: int = 128, bytes_per_elem: float = 2.0) -> float:
    """Analytical KV-cache size in GiB for K+V across unique (non-shared) slots."""
    total_tok_slots = 0
    for slot in range(kv_cfg.num_logical_layers):
        if kv_cfg.shared_kv_from[slot] is not None:
            continue
        w = kv_cfg.window_sizes[slot]
        if w is None:
            total_tok_slots += ctx
        else:
            total_tok_slots += min(ctx, w)
    # 2 tensors (K, V)
    return (total_tok_slots * 2 * n_kv_heads * head_dim * bytes_per_elem) / (1024 ** 3)


def evenly_spaced_globals(n_slots: int, k: int) -> List[int]:
    """Spread k global slots across 0..n_slots-1, always keeping slot 0 & last slot."""
    if k >= n_slots:
        return list(range(n_slots))
    if k <= 1:
        return [n_slots - 1]
    return sorted({round(i * (n_slots - 1) / (k - 1)) for i in range(k)})


def make_cfg(
    gslots: List[int],
    w: int,
    sink: int,
    shared_template: List[Optional[int]],
    use_share: bool,
    n_slots: int = 44,
) -> HybridKVConfig:
    gset = set(gslots)
    win = [None if i in gset else w for i in range(n_slots)]
    # Only share a slot if both dst and src are non-global sliding slots (safe!)
    sh: List[Optional[int]] = [None] * n_slots
    if use_share:
        for dst, src in enumerate(shared_template):
            if src is not None and (dst not in gset) and (src not in gset):
                sh[dst] = src
    return HybridKVConfig(
        num_physical_layers=n_slots // 2,
        num_loops=2,
        window_sizes=win,
        sink_tokens=sink,
        shared_kv_from=sh,
    )


def main() -> None:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TEACHER_ID, use_fast=False, trust_remote_code=True)
    s_cfg = AutoConfig.from_pretrained(STUDENT_ID, trust_remote_code=True)
    tamaki_g = [i for i, flag in enumerate(s_cfg.sliding_window_pattern) if not flag]
    shared_tmpl = list(s_cfg.shared_kv_from)
    t_cfg = AutoConfig.from_pretrained(TEACHER_ID, trust_remote_code=True)
    n_kv = int(getattr(t_cfg, "num_key_value_heads", 8))
    h_dim = int(getattr(t_cfg, "head_dim", t_cfg.hidden_size // t_cfg.num_attention_heads))
    full_bf16 = kv_gib_at_ctx(HybridKVConfig.all_global(), 524288, n_kv, h_dim, 2.0)
    full_q4 = kv_gib_at_ctx(HybridKVConfig.all_global(), 524288, n_kv, h_dim, 0.5625)  # ~q4_0 incl scale
    print(f"Teacher all_global @512K: BF16={full_bf16:.2f} GiB | q4_0={full_q4:.2f} GiB (n_kv={n_kv}, h_dim={h_dim})", flush=True)

    configs: List[Tuple[str, HybridKVConfig]] = [
        ("tamaki11G_sh_W4K_s256", make_cfg(tamaki_g, 4096, 256, shared_tmpl, True)),
        ("tamaki11G_sh_W8K_s256", make_cfg(tamaki_g, 8192, 256, shared_tmpl, True)),
        ("tamaki11G_sh_W8K_s2K", make_cfg(tamaki_g, 8192, 2048, shared_tmpl, True)),
        ("tamaki11G_nosh_W4K_s256", make_cfg(tamaki_g, 4096, 256, shared_tmpl, False)),
        ("tamaki11G_nosh_W8K_s256", make_cfg(tamaki_g, 8192, 256, shared_tmpl, False)),
        ("tamaki11G_nosh_W8K_s2K", make_cfg(tamaki_g, 8192, 2048, shared_tmpl, False)),
        ("tamaki11G_nosh_W8K_s4K", make_cfg(tamaki_g, 8192, 4096, shared_tmpl, False)),
        ("even12G_nosh_W8K_s2K", make_cfg(evenly_spaced_globals(44, 12), 8192, 2048, shared_tmpl, False)),
        ("even14G_nosh_W8K_s2K", make_cfg(evenly_spaced_globals(44, 14), 8192, 2048, shared_tmpl, False)),
        ("even16G_nosh_W8K_s2K", make_cfg(evenly_spaced_globals(44, 16), 8192, 2048, shared_tmpl, False)),
        ("even16G_nosh_W4K_s2K", make_cfg(evenly_spaced_globals(44, 16), 4096, 2048, shared_tmpl, False)),
        ("even22G_nosh_W4K_s256", make_cfg(evenly_spaced_globals(44, 22), 4096, 256, shared_tmpl, False)),
        ("even22G_nosh_W8K_s2K", make_cfg(evenly_spaced_globals(44, 22), 8192, 2048, shared_tmpl, False)),
    ]

    seqs: List[Tuple[str, torch.Tensor]] = [("code_16k", load_code_16k(tok))]
    ag = load_agentic_long()
    if ag is not None:
        seqs.append((f"agentic_{ag.numel()}", ag))

    out: Dict[str, dict] = {"meta": {"full_512k_bf16_gib": full_bf16, "full_512k_q4_gib": full_q4}, "results": {}}
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, attn_implementation="sdpa"
    ).eval()

    for seq_name, seq in seqs:
        print(f"\n=== {seq_name} ({seq.numel()} tok) ===", flush=True)
        patch_nanbeige_hybrid_kv(teacher, HybridKVConfig.all_global())
        t_lp, t_nll, t_top1 = run_teacher_logprobs_cpu(teacher, seq, chunk_size=512)
        seq_res = {}
        print(f"{'config':<26s} {'512K_q4':>7s} {'ratio':>6s} | {'<4K_KL':>7s} {'>=4K_KL':>8s} {'ALL_KL':>7s} {'top1%':>6s}", flush=True)
        print("-" * 78, flush=True)
        for name, kv_cfg in configs:
            q4_gib = kv_gib_at_ctx(kv_cfg, 524288, n_kv, h_dim, 0.5625)
            bf16_gib = kv_gib_at_ctx(kv_cfg, 524288, n_kv, h_dim, 2.0)
            ratio = full_q4 / q4_gib
            patch_nanbeige_hybrid_kv(teacher, kv_cfg)
            m = eval_student_vs_teacher(teacher, seq, t_lp, t_nll, t_top1, chunk_size=512)
            # Weighted <4K and >=4K KL
            lo_keys = [k for k in ("0-256", "256-2K", "2K-4K") if k in m]
            hi_keys = [k for k in ("4K-8K", "8K-12K", "12K-16K") if k in m]
            lo_kl = sum(m[k]["kl"] * m[k]["n"] for k in lo_keys) / max(1, sum(m[k]["n"] for k in lo_keys))
            hi_kl = sum(m[k]["kl"] * m[k]["n"] for k in hi_keys) / max(1, sum(m[k]["n"] for k in hi_keys))
            seq_res[name] = {
                "bf16_512k_gib": round(bf16_gib, 2),
                "q4_512k_gib": round(q4_gib, 2),
                "ratio_vs_full": round(ratio, 2),
                "lt4k_kl": round(lo_kl, 4),
                "ge4k_kl": round(hi_kl, 4),
                "all_kl": round(m["ALL"]["kl"], 4),
                "dnll": round(m["ALL"]["dnll"], 4),
                "top1": round(m["ALL"]["top1"], 4),
            }
            print(
                f"{name:<26s} {q4_gib:6.2f}G {ratio:5.2f}x | {lo_kl:7.4f} {hi_kl:8.4f} {m['ALL']['kl']:7.4f} {m['ALL']['top1']*100:5.1f}%",
                flush=True,
            )
        out["results"][seq_name] = seq_res
        del t_lp, t_nll, t_top1
        gc.collect()
        torch.cuda.empty_cache()

    out_path = ROOT / "results" / "v2_kv_pareto.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} in {(time.time()-t0)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
