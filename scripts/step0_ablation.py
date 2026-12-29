#!/usr/bin/env python3
"""Step 0 local diagnostic (RTX 5060 Ti, $0) to isolate Stage 2 regression causes.

Runs exact same GPQA-Diamond prompt/shuffle/sampling (temp=0.6, top_p=0.95, top_k=20)
as `stage2_longcot_diag.py` on a chosen subset of problem indices, supporting:
  - `--override-sink N` (zero-shot sink_tokens ablation on Stage 1 final weights)
  - `--all-global` (stock Nanbeige/Nanbeige4.3-3B baseline)
  - `--ruler-32k` (also check RULER 32K exact output, flagging rambling!)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_aime_local import SingleAllocGraphEngine, sample_batch
from hybrid_kv import HybridKVConfig, patch_nanbeige_hybrid_kv
from stage2_longcot_diag import (
    _extract_choice,
    _generate_chunked,
    _make_exact_ruler_prompt,
)


def _load_gpqa_rows(tok, idxs: List[int], seed: int = 202601):
    from datasets import load_dataset
    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train", token=os.environ.get("HF_TOKEN") or None)
    letters = ["A", "B", "C", "D"]
    rows = []
    want = set(idxs)
    for i, r in enumerate(ds):
        if i not in want:
            continue
        ch = [
            ("c", str(r["Correct Answer"]).strip()),
            ("w", str(r["Incorrect Answer 1"]).strip()),
            ("w", str(r["Incorrect Answer 2"]).strip()),
            ("w", str(r["Incorrect Answer 3"]).strip()),
        ]
        random.Random(seed + i).shuffle(ch)
        gi = next(j for j, (k, _) in enumerate(ch) if k == "c")
        q = str(r["Question"]).strip() + "\n\n" + "\n".join(f"{letters[j]}. {t}" for j, (_, t) in enumerate(ch))
        q += "\n\nSolve carefully and put your final choice letter (A, B, C, or D) inside \\boxed{}."
        ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, enable_thinking=True, tokenize=True)
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        elif isinstance(ids, dict):
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        rows.append((i, [int(x) for x in ids], letters[gi]))
    rows.sort(key=lambda x: idxs.index(x[0]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-idxs", default="1,4,6,15,17,25,30,31")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--override-sink", type=int, default=-1)
    ap.add_argument("--all-global", action="store_true")
    ap.add_argument("--ruler-32k", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=202601)
    args = ap.parse_args()

    from safetensors.torch import load_file as st_load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    m_dir = Path(args.model_dir)
    print(f"=== STEP 0 | model={args.model_dir} | sink_override={args.override_sink} | all_global={args.all_global} | bs={args.batch_size} ===", flush=True)
    cfg = AutoConfig.from_pretrained(args.model_dir, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(args.model_dir, use_fast=False, trust_remote_code=True)
    if args.all_global:
        n_slots = int(cfg.num_hidden_layers) * int(getattr(cfg, "num_loops", 2))
        cfg.sliding_window = args.max_tokens + 4096
        cfg.sliding_window_sink_tokens = 0
        cfg.sliding_window_pattern = [False] * n_slots
        cfg.shared_kv_from = [None] * n_slots
        model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16, trust_remote_code=True).to("cuda").eval()
    else:
        if args.override_sink >= 0:
            cfg.sliding_window_sink_tokens = int(args.override_sink)
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
        sd = st_load_file(str(m_dir / "model.safetensors"))
        model.load_state_dict(sd, strict=True)
        del sd
        model = model.to("cuda", torch.bfloat16).eval()

    idxs = [int(x) for x in args.only_idxs.split(",") if x.strip()]
    rows = _load_gpqa_rows(tok, idxs, seed=args.seed)
    max_p_len = max(len(x[1]) for x in rows)
    max_pad = max_p_len - min(len(x[1]) for x in rows) if args.batch_size > 1 else 0
    max_global_cap = max_p_len + args.max_tokens + 16
    eos = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    engine = SingleAllocGraphEngine(
        model, cfg,
        batch_size=args.batch_size,
        max_global_cap=max_global_cap,
        max_pad=max_pad,
        glob_bucket_step=4096,
        device="cuda",
    )
    print(
        f"KV alloc={engine.kv_allocated_bytes()/2**30:.2f} GiB | sink={cfg.sliding_window_sink_tokens} "
        f"| vram_alloc={torch.cuda.memory_allocated()/2**30:.2f} GiB",
        flush=True,
    )

    details: List[Dict] = []
    t_all = time.perf_counter()
    for start in range(0, len(rows), args.batch_size):
        chunk = rows[start : start + args.batch_size]
        B = len(chunk)
        lens = [len(x[1]) for x in chunk]
        max_len = max(lens)
        pad_lens = [max_len - l for l in lens]
        inp = torch.full((B, max_len), pad_id, dtype=torch.long, device="cuda")
        pos = torch.zeros((B, max_len), dtype=torch.long, device="cuda")
        for b, (_, seq, _) in enumerate(chunk):
            p = pad_lens[b]
            inp[b, p:] = torch.tensor(seq, dtype=torch.long, device="cuda")
            pos[b, p:] = torch.arange(len(seq), dtype=torch.long, device="cuda")

        torch.manual_seed(args.seed + chunk[0][0])
        torch.cuda.manual_seed_all(args.seed + chunk[0][0])
        gen: List[List[int]] = [[] for _ in range(B)]
        fin = [False] * B
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = engine.reset_and_prefill(inp, pos, pad_lens)
            n_pos = torch.tensor(lens, dtype=torch.long, device="cuda").unsqueeze(1)
            for step in range(args.max_tokens):
                nxt = sample_batch(logits, args.temperature, args.top_p, args.top_k)
                nc = nxt.tolist()
                all_done = True
                for b in range(B):
                    if not fin[b]:
                        tid = int(nc[b])
                        gen[b].append(tid)
                        if eos is not None and tid == eos:
                            fin[b] = True
                        else:
                            all_done = False
                if all_done:
                    break
                if (step + 1) % 2048 == 0:
                    peak = torch.cuda.max_memory_allocated() / 2**30
                    print(f"  [{','.join('#'+str(c[0]) for c in chunk)}] step {step+1}/{args.max_tokens} | peak={peak:.2f}G | {time.perf_counter()-t0:.0f}s", flush=True)
                logits = engine.decode_step(nxt, n_pos)
                n_pos = n_pos + 1

        dt = time.perf_counter() - t0
        for b, (idx, _, gold) in enumerate(chunk):
            txt = tok.decode(gen[b], skip_special_tokens=True)
            pred = _extract_choice(txt)
            ok = (pred == gold)
            tr = (not fin[b]) and len(gen[b]) >= args.max_tokens
            tail = txt[-240:]
            rep = tr and any(tail.count(tail[i:i + 20]) >= 3 for i in range(0, max(0, len(tail) - 20), 4))
            forgot = tr and len(gen[b]) >= 4096 and any(k in txt[-600:].lower() for k in ["user's message", "user message", "original problem statement", "original problem"])
            details.append({
                "idx": idx, "gold": gold, "pred": pred, "ok": ok,
                "truncated": tr, "rep_loop": rep, "prompt_forgot": forgot,
                "tokens": len(gen[b]), "elapsed_s": round(dt, 1),
            })
            print(f"DONE idx={idx:2d}: pred={pred} gold={gold} ok={ok} trunc={tr} rep={rep} forgot={forgot} tok={len(gen[b])} ({dt:.1f}s)", flush=True)

    out_obj = {
        "model_dir": str(args.model_dir),
        "sink_tokens": int(cfg.sliding_window_sink_tokens),
        "all_global": bool(args.all_global),
        "max_tokens": args.max_tokens,
        "correct": sum(d["ok"] for d in details),
        "total": len(details),
        "truncated": sum(d["truncated"] for d in details),
        "rep_loops": sum(d["rep_loop"] for d in details),
        "prompt_forgot": sum(d["prompt_forgot"] for d in details),
        "elapsed_s": round(time.perf_counter() - t_all, 1),
        "details": details,
    }

    if args.ruler_32k:
        del engine
        torch.cuda.empty_cache()
        kv_cfg = HybridKVConfig(
            window_sizes=[None if args.all_global else (int(cfg.sliding_window) if f else None) for f in cfg.sliding_window_pattern],
            sink_tokens=int(cfg.sliding_window_sink_tokens),
            shared_kv_from=list(cfg.shared_kv_from),
        )
        patch_nanbeige_hybrid_kv(model, kv_cfg)
        ruler = {}
        for task in ("multi_needle", "var_tracking", "frequent_key"):
            prompt, ans, _ = _make_exact_ruler_prompt(tok, task, 32768, seed=1000 * 32768 + len(task))
            pred, p_tok = _generate_chunked(model, tok, kv_cfg, prompt, max_new=256, chunk_size=1024)
            strict = pred.strip().startswith(ans) or pred.strip() == ans
            substr = ans in pred
            ruler[task] = {"prompt_tok": p_tok, "ans": ans, "pred": pred[:80], "substr_ok": substr, "strict_ok": strict}
            print(f"  [ruler 32K] {task}: substr={substr} strict={strict} ans={ans} pred={pred[:48]!r}", flush=True)
        out_obj["ruler_32k"] = ruler

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2))
    print(f"=== SAVED {out_p} | {out_obj['correct']}/{out_obj['total']} trunc={out_obj['truncated']} rep={out_obj['rep_loops']} forgot={out_obj['prompt_forgot']} ===", flush=True)


if __name__ == "__main__":
    main()
