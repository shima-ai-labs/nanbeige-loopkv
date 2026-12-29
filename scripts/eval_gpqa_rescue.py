#!/usr/bin/env python3
"""Fast local GPQA-Diamond evaluator reusing SingleAllocGraphEngine.

Supports both fast non-thinking sanity checks (`enable_thinking=False`) and
thinking-mode evals matching Nanbeige4.3-3B README (`temp=0.6, top_p=0.95, top_k=20`).

Usage:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/alfi/miniforge3/envs/mle-corpus/bin/python3 scripts/eval_gpqa_local.py \
    --ckpt checkpoints/a100_muon_step1900 \
    --out results/a100_step1900_gpqa_nothink.json \
    --batch-size 8 --max-tokens 256 --temperature 0.0
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_aime_local import SingleAllocGraphEngine


def _extract_choice(text: str) -> Optional[str]:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    boxes = re.findall(r"\\boxed\{\s*([A-D])\s*\}", text)
    if boxes:
        return boxes[-1]
    m = re.findall(r"(?:answer(?:\s+is)?\s*[:\-]?\s*\**\(?|\b)([A-D])(?:\)?\**)\s*$", text.strip(), re.I)
    if m:
        return m[-1].upper()
    m = re.findall(r"\b([A-D])\b", text)
    return m[-1].upper() if m else None


def sample_batch_topk(logits_bv: torch.Tensor, temperature: float, top_p: float, top_k: int) -> torch.Tensor:
    if temperature <= 0.0:
        return logits_bv.argmax(dim=-1)
    lg = logits_bv.float() / temperature
    if top_k > 0:
        kv = torch.topk(lg, min(top_k, lg.shape[-1]), dim=-1).values[:, -1:]
        lg = lg.masked_fill(lg < kv, float("-inf"))
    probs_bv = torch.softmax(lg, dim=-1)
    sp, si = torch.sort(probs_bv, descending=True, dim=-1)
    cum = torch.cumsum(sp, dim=-1)
    sp = sp.masked_fill((cum - sp) > top_p, 0.0)
    sp = sp / sp.sum(dim=-1, keepdim=True)
    idx = torch.multinomial(sp, 1)
    return si.gather(-1, idx).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="Idavidrein/gpqa")
    ap.add_argument("--config", default="gpqa_diamond")
    ap.add_argument("--split", default="train")
    ap.add_argument("--hf-token-file", default="/home/alfi/.t3/userdata/secrets/files/010d60b1683244c993d6a9bd8095de02")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--enable-thinking", action="store_true", default=False)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=202601)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-idxs", default="", help="Comma-separated 0-based indices")
    args = ap.parse_args()

    from datasets import load_dataset
    from safetensors.torch import load_file as st_load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    ckpt = Path(args.ckpt)
    print(f"Loading {ckpt} | thinking={args.enable_thinking} bs={args.batch_size} max_tok={args.max_tokens} temp={args.temperature}", flush=True)
    cfg = AutoConfig.from_pretrained(ckpt, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(ckpt, use_fast=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    sd = st_load_file(str(ckpt / "model.safetensors"))
    model.load_state_dict(sd, strict=True)
    del sd
    model = model.to("cuda", dtype=torch.bfloat16).eval()

    hf_tok = os.environ.get("HF_TOKEN", "").strip()
    if not hf_tok and args.hf_token_file and Path(args.hf_token_file).exists():
        hf_tok = Path(args.hf_token_file).read_text().strip()
    if args.config and args.dataset == "Idavidrein/gpqa":
        ds = load_dataset(args.dataset, args.config, split=args.split, token=hf_tok or None)
    else:
        ds = load_dataset(args.dataset, split=args.split, token=hf_tok or None)

    rows = []
    if "Correct Answer" in ds.column_names:
        letters = ["A", "B", "C", "D"]
        for i, r in enumerate(ds):
            choices = [
                ("correct", str(r["Correct Answer"]).strip()),
                ("wrong", str(r["Incorrect Answer 1"]).strip()),
                ("wrong", str(r["Incorrect Answer 2"]).strip()),
                ("wrong", str(r["Incorrect Answer 3"]).strip()),
            ]
            random.Random(args.seed + i).shuffle(choices)
            gold_idx = next(j for j, (k, _) in enumerate(choices) if k == "correct")
            q_text = str(r["Question"]).strip() + "\n\n" + "\n".join(
                f"{letters[j]}. {txt}" for j, (_, txt) in enumerate(choices)
            )
            rows.append((i, q_text, letters[gold_idx]))
    else:
        rows = [(i, r["question"], str(r["answer"]).strip().upper()) for i, r in enumerate(ds)]
    if args.limit > 0:
        rows = rows[: args.limit]

    prompt_ids: Dict[int, List[int]] = {}
    for idx, q, _ in rows:
        suffix = (
            "\n\nSolve carefully and put your final choice letter (A, B, C, or D) inside \\boxed{}."
            if args.enable_thinking
            else "\n\nRespond with only the final choice letter (A, B, C, or D) inside \\boxed{}."
        )
        ids = tok.apply_chat_template(
            [{"role": "user", "content": q + suffix}],
            add_generation_prompt=True, enable_thinking=args.enable_thinking, tokenize=True,
        )
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        elif isinstance(ids, dict):
            ids = ids["input_ids"]
        if len(ids) > 0 and isinstance(ids[0], list):
            ids = ids[0]
        prompt_ids[idx] = [int(x) for x in ids]

    lens_all = [len(v) for v in prompt_ids.values()]
    max_p = max(lens_all)
    # Sort by prompt length so left-padding inside each batch is tiny!
    if args.only_idxs.strip():
        keep = {int(x) for x in args.only_idxs.split(",") if x.strip()}
        rows = [r for r in rows if r[0] in keep]
        print(f"Filtered to {len(rows)} --only-idxs rows", flush=True)
    rows_sorted = sorted(rows, key=lambda r: len(prompt_ids[r[0]]))
    max_pad = 0
    for s in range(0, len(rows_sorted), args.batch_size):
        chunk = rows_sorted[s : s + args.batch_size]
        ls = [len(prompt_ids[r[0]]) for r in chunk]
        max_pad = max(max_pad, max(ls) - min(ls))

    max_global_cap = max_p + args.max_tokens + 64
    # For short evals, keep slide_cap safe for max_p + max_pad
    print(f"Loaded {len(rows)} rows | prompt lens min={min(lens_all)} max={max_p} max_batch_pad={max_pad}", flush=True)

    engine = SingleAllocGraphEngine(
        model, cfg,
        batch_size=args.batch_size,
        max_global_cap=max_global_cap,
        max_pad=max_pad,
        glob_bucket_step=1024,
        device="cuda",
    )
    print(f"KV alloc={engine.kv_allocated_bytes()/2**30:.2f} GiB | vram={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    eos = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    details = []
    correct = 0
    trunc = 0
    tot_toks = 0
    t0 = time.perf_counter()

    for start in range(0, len(rows_sorted), args.batch_size):
        chunk = rows_sorted[start : start + args.batch_size]
        B = len(chunk)
        lens = [len(prompt_ids[r[0]]) for r in chunk]
        max_len = max(lens)
        pad_lens = [max_len - l for l in lens]

        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device="cuda")
        pos_ids = torch.zeros((B, max_len), dtype=torch.long, device="cuda")
        for b, (idx, _, _) in enumerate(chunk):
            p = pad_lens[b]
            seq = prompt_ids[idx]
            input_ids[b, p:] = torch.tensor(seq, dtype=torch.long, device="cuda")
            pos_ids[b, p:] = torch.arange(len(seq), dtype=torch.long, device="cuda")

        gen_ids: List[List[int]] = [[] for _ in range(B)]
        finished = [False] * B
        is_trunc = [True] * B

        with torch.inference_mode():
            logits = engine.reset_and_prefill(input_ids, pos_ids, pad_lens)
            next_pos = torch.tensor(lens, dtype=torch.long, device="cuda").unsqueeze(1)
            for _ in range(args.max_tokens):
                nxt = sample_batch_topk(logits, args.temperature, args.top_p, args.top_k)
                nxt_cpu = nxt.tolist()
                all_done = True
                for b in range(B):
                    if not finished[b]:
                        tid = int(nxt_cpu[b])
                        gen_ids[b].append(tid)
                        tot_toks += 1
                        if eos is not None and tid == eos:
                            finished[b] = True
                            is_trunc[b] = False
                        else:
                            all_done = False
                if all_done:
                    break
                logits = engine.decode_step(nxt, next_pos)
                next_pos = next_pos + 1

        for b, (idx, _, gold) in enumerate(chunk):
            txt = tok.decode(gen_ids[b], skip_special_tokens=True)
            pred = _extract_choice(txt)
            ok = (pred == gold)
            tr = bool(is_trunc[b] and len(gen_ids[b]) >= args.max_tokens)
            correct += int(ok)
            trunc += int(tr)
            details.append({
                "idx": idx, "gold": gold, "pred": pred, "ok": bool(ok),
                "truncated": tr, "completion_tokens": len(gen_ids[b]),
                "tail": txt[-160:],
            })

        done_n = len(details)
        dt = time.perf_counter() - t0
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        partial_res = {
            "model": ckpt.name,
            "dataset": args.dataset,
            "enable_thinking": args.enable_thinking,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "correct": correct,
            "done": done_n,
            "total": len(rows_sorted),
            "acc": correct / done_n,
            "truncated": trunc,
            "total_completion_tokens": tot_toks,
            "elapsed_s": round(dt, 1),
            "agg_tok_s": round(tot_toks / max(1e-3, dt), 1),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "details": sorted(details, key=lambda x: x["idx"]),
        }
        out_p.write_text(json.dumps(partial_res, indent=2))
        print(
            f"  [{done_n:3d}/{len(rows_sorted)}] acc={correct}/{done_n} ({100*correct/done_n:5.1f}%) | "
            f"trunc={trunc} | tok={tot_toks} ({tot_toks/max(1e-3,dt):.0f} agg tok/s) | {dt:.1f}s",
            flush=True,
        )

    dt = time.perf_counter() - t0
    details.sort(key=lambda x: x["idx"])
    res = {
        "model": ckpt.name,
        "dataset": args.dataset,
        "enable_thinking": args.enable_thinking,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "correct": correct,
        "total": len(details),
        "acc": correct / len(details),
        "truncated": trunc,
        "total_completion_tokens": tot_toks,
        "elapsed_s": round(dt, 1),
        "agg_tok_s": round(tot_toks / max(1e-3, dt), 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "details": details,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"=== GPQA DIAMOND DONE: {correct}/{len(details)} ({100*res['acc']:.1f}%) | trunc={trunc} | {tot_toks} tok in {dt:.1f}s ({res['agg_tok_s']} agg tok/s) | peak={res['peak_vram_gib']}G ===", flush=True)


if __name__ == "__main__":
    main()
