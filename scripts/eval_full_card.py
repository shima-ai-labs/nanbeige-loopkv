#!/usr/bin/env python3
"""Full base-card benchmark runner for Nanbeige4.3-3B-SlidingKV on 1xA100 80GB.

Runs benchmarks 1-4 with base-card sampling (temp=0.6, top_p=0.95, top_k=20,
enable_thinking=True), batched CUDA-graph decoding (SingleAllocGraphEngine),
and per-benchmark rolling JSON saves (resumable via --out-dir):

  1. gpqa_diamond  (198, max_tok=16384, B=24)
  2. aime_2026     (30,  max_tok=24576, B=15)
  3. hmmt_2025     (30,  max_tok=24576, B=15)
  4. hmmt_2026     (33,  max_tok=24576, B=17)
  5. lcb_v6        (175, max_tok=16384, B=24, real subprocess test grader)
  6. aa_lcr        (100, 71K-115K tok, max_tok=4096, B=2, saves raw preds)

Use --dry-data to verify all dataset loaders locally before renting a GPU.
"""
from __future__ import annotations

import argparse
import base64
import gc
import json
import os
import pickle
import random
import re
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from eval_aime_local import SingleAllocGraphEngine
from eval_gpqa_local import _extract_choice, sample_batch_topk


def _to_id_list(ids: Any) -> List[int]:
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    elif isinstance(ids, dict):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def _extract_boxed_str(text: str) -> Optional[str]:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    # Handle nested braces in \boxed{...}
    idx = text.rfind("\\boxed{")
    if idx != -1:
        i = idx + len("\\boxed{")
        depth = 1
        out = []
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            out.append(ch)
            i += 1
        if out:
            return "".join(out).strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else None


def _norm_math(s: Optional[str]) -> str:
    if s is None:
        return ""
    t = str(s).strip()
    t = t.replace("$", "").replace(",", "").replace("\\,", "").replace(" ", "")
    t = t.replace("\\left", "").replace("\\right", "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    t = t.rstrip(".")
    return t


def _math_equal(pred: Optional[str], gold: str) -> bool:
    if not pred:
        return False
    p = _norm_math(pred)
    g = _norm_math(gold)
    if p == g:
        return True
    try:
        if int(float(p)) == int(float(g)) and str(float(p)).endswith(".0") == str(float(g)).endswith(".0"):
            return True
    except Exception:
        pass
    try:
        from fractions import Fraction
        def to_frac(x: str):
            m = re.fullmatch(r"(-?)\\frac\{([^}]+)\}\{([^}]+)\}", x)
            if m:
                sgn = -1 if m.group(1) == "-" else 1
                return sgn * Fraction(int(m.group(2)), int(m.group(3)))
            return Fraction(x)
        if to_frac(p) == to_frac(g):
            return True
    except Exception:
        pass
    return False


def _extract_python_code(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def _detect_rep_loop(text: str) -> bool:
    if len(text) < 600:
        return False
    tail = text[-600:]
    for unit in (20, 40, 80):
        chunk = tail[-unit:]
        if chunk.strip() and tail.count(chunk) >= 4:
            return True
    return False


# ---------------------------------------------------------------------------
# Dataset Loaders
# ---------------------------------------------------------------------------

def load_gpqa(seed: int = 202601) -> List[Dict]:
    from datasets import load_dataset
    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    letters = ["A", "B", "C", "D"]
    rows = []
    for i, r in enumerate(ds):
        choices = [
            ("correct", str(r["Correct Answer"]).strip()),
            ("wrong", str(r["Incorrect Answer 1"]).strip()),
            ("wrong", str(r["Incorrect Answer 2"]).strip()),
            ("wrong", str(r["Incorrect Answer 3"]).strip()),
        ]
        random.Random(seed + i).shuffle(choices)
        gold_idx = next(j for j, (k, _) in enumerate(choices) if k == "correct")
        q = (
            str(r["Question"]).strip()
            + "\n\n"
            + "\n".join(f"{letters[j]}. {txt}" for j, (_, txt) in enumerate(choices))
            + "\n\nSolve carefully and put your final choice letter (A, B, C, or D) inside \\boxed{}."
        )
        rows.append({"id": i, "prompt": q, "gold": letters[gold_idx]})
    return rows


def load_math_bench(name: str) -> List[Dict]:
    from datasets import load_dataset
    repo = {
        "aime_2026": "MathArena/aime_2026",
        "hmmt_2025": "MathArena/hmmt_feb_2025",
        "hmmt_2026": "MathArena/hmmt_feb_2026",
    }[name]
    ds = load_dataset(repo, split="train")
    rows = []
    for i, r in enumerate(ds):
        prob = str(r.get("problem", "")).strip()
        ans = str(r.get("answer", r.get("final_answer", ""))).strip()
        rows.append({
            "id": int(r.get("problem_idx", i)),
            "prompt": prob + "\n\nSolve carefully and put your final answer inside \\boxed{}.",
            "gold": ans,
        })
    return rows


def load_lcb_v6() -> List[Dict]:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("livecodebench/code_generation_lite", "test6.jsonl", repo_type="dataset")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            starter = (r.get("starter_code") or "").strip()
            q = (
                "You are given a competitive programming problem. Write a complete, correct Python 3 solution.\n\n"
                f"### Problem: {r.get('question_title', '')}\n\n{r.get('question_content', '')}\n\n"
            )
            if starter:
                q += f"Use the following starter code (implement the method inside `class Solution`):\n```python\n{starter}\n```\n\n"
            else:
                q += "Read from standard input and write to standard output.\n\n"
            q += "Return your final solution in a single ```python ... ``` code block."
            pub = []
            try:
                raw = r.get("public_test_cases")
                if isinstance(raw, str):
                    pub = json.loads(raw)
                elif isinstance(raw, list):
                    pub = raw
            except Exception:
                pub = []
            priv = []
            try:
                raw = r.get("private_test_cases")
                if isinstance(raw, str):
                    try:
                        priv = json.loads(raw)
                    except Exception:
                        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8")))))
                elif isinstance(raw, list):
                    priv = raw
            except Exception:
                priv = []
            meta = {}
            try:
                if isinstance(r.get("metadata"), str):
                    meta = json.loads(r["metadata"])
                elif isinstance(r.get("metadata"), dict):
                    meta = r["metadata"]
            except Exception:
                meta = {}
            rows.append({
                "id": str(r.get("question_id", i)),
                "title": r.get("question_title", ""),
                "difficulty": r.get("difficulty", ""),
                "prompt": q,
                "starter_code": starter,
                "metadata": meta,
                "public_tests": pub,
                "private_tests": priv,
            })
    return rows


def load_aa_lcr(cache_dir: str = "/tmp/aa_lcr_docs") -> List[Dict]:
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    zip_path = hf_hub_download(
        "ArtificialAnalysis/AA-LCR",
        "extracted_text/AA-LCR_extracted-text.zip",
        repo_type="dataset",
    )
    out_root = Path(cache_dir)
    if not out_root.exists() or not any(out_root.rglob("*.txt")):
        out_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_root)

    # Index extracted text files by basename (and relative suffix)
    by_name: Dict[str, Path] = {}
    for p in out_root.rglob("*.txt"):
        by_name[p.name] = p
        by_name[p.name.lower()] = p

    ds = load_dataset("ArtificialAnalysis/AA-LCR", split="test")
    rows = []
    missing_docs = 0
    for i, r in enumerate(ds):
        cat = str(r.get("document_category", "")).strip()
        dsid = str(r.get("document_set_id", "")).strip()
        fnames = [x.strip() for x in str(r.get("data_source_filenames", "")).split(";") if x.strip()]
        chunks = []
        for fn in fnames:
            cand = None
            for p_try in [
                out_root / cat / dsid / fn,
                out_root / "extracted_text" / cat / dsid / fn,
            ]:
                if p_try.exists():
                    cand = p_try
                    break
            if cand is None:
                cand = by_name.get(fn) or by_name.get(fn.lower())
            if cand is None:
                missing_docs += 1
                continue
            txt = cand.read_text(encoding="utf-8", errors="ignore")
            chunks.append(f"=== DOCUMENT: {fn} ===\n{txt}")
        docs_text = "\n\n".join(chunks)
        prompt = (
            "Read all the provided documents carefully and answer the question concisely and accurately.\n\n"
            f"{docs_text}\n\n"
            f"=== QUESTION ===\n{str(r.get('question', '')).strip()}\n\n"
            "Provide only the direct, accurate answer grounded in the documents."
        )
        rows.append({
            "id": f"{dsid}_{r.get('question_id', i)}",
            "category": cat,
            "prompt": prompt,
            "gold": str(r.get("answer", "")).strip(),
            "input_tokens_meta": int(r.get("input_tokens") or 0),
            "n_docs": len(chunks),
        })
    print(f"[aa_lcr] loaded {len(rows)} rows (missing_doc_refs={missing_docs}, indexed_txt={len(by_name)//2})", flush=True)
    return rows


# ---------------------------------------------------------------------------
# LCB v6 subprocess test runner
# ---------------------------------------------------------------------------

def _grade_lcb_problem(code: str, tests: List[Dict], metadata: Dict, timeout_s: float = 4.0) -> Tuple[int, int]:
    if not code or not tests:
        return 0, len(tests)
    fn_name = metadata.get("func_name") if isinstance(metadata, dict) else None
    passed = 0
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        code_path = tf.name
    try:
        for t in tests:
            ttype = str(t.get("testtype", "stdin")).lower()
            inp = str(t.get("input", ""))
            exp = str(t.get("output", "")).strip()
            try:
                if ttype == "functional" and fn_name:
                    wrapper = (
                        "import json, sys\n"
                        f"exec(open({code_path!r}).read(), globals())\n"
                        f"args = [json.loads(line) for line in sys.stdin.read().splitlines() if line.strip()]\n"
                        "if 'Solution' in globals():\n"
                        f"    res = getattr(Solution(), {fn_name!r})(*args)\n"
                        "else:\n"
                        f"    res = globals()[{fn_name!r}](*args)\n"
                        "print(json.dumps(res))\n"
                    )
                    pr = subprocess.run([sys.executable, "-c", wrapper], input=inp, text=True, capture_output=True, timeout=timeout_s)
                    got = pr.stdout.strip()
                    if pr.returncode == 0 and (got == exp or _norm_math(got) == _norm_math(exp)):
                        passed += 1
                    else:
                        try:
                            if pr.returncode == 0 and json.loads(got) == json.loads(exp):
                                passed += 1
                        except Exception:
                            pass
                else:
                    pr = subprocess.run([sys.executable, code_path], input=inp, text=True, capture_output=True, timeout=timeout_s)
                    if pr.returncode == 0:
                        got_lines = [ln.strip() for ln in pr.stdout.strip().splitlines()]
                        exp_lines = [ln.strip() for ln in exp.splitlines()]
                        if got_lines == exp_lines:
                            passed += 1
            except subprocess.TimeoutExpired:
                pass
            except Exception:
                pass
    finally:
        try:
            os.unlink(code_path)
        except Exception:
            pass
    return passed, len(tests)


# ---------------------------------------------------------------------------
# Batched CUDA-graph generation
# ---------------------------------------------------------------------------

def generate_batched(
    model,
    cfg,
    tok,
    rows: List[Dict],
    max_tokens: int,
    batch_size: int,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: int = 202601,
    tag: str = "bench",
    max_prompt_cap: int = 126000,
) -> List[Dict]:
    eos_ids = set()
    for s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else 0

    tokenized = []
    for r in rows:
        ids = _to_id_list(
            tok.apply_chat_template(
                [{"role": "user", "content": r["prompt"]}],
                add_generation_prompt=True,
                enable_thinking=True,
                tokenize=True,
            )
        )
        if len(ids) > max_prompt_cap:
            ids = ids[:1024] + ids[-(max_prompt_cap - 1024):]
        tokenized.append((len(ids), ids, r))
    # Sort by length so left-padding inside each batch is minimal!
    tokenized.sort(key=lambda x: x[0])

    max_p = max(x[0] for x in tokenized)
    max_pad = 0
    for s in range(0, len(tokenized), batch_size):
        chunk = tokenized[s : s + batch_size]
        ls = [x[0] for x in chunk]
        max_pad = max(max_pad, max(ls) - min(ls))
    max_global_cap = max_p + max_tokens + 64
    print(f"[{tag}] n={len(tokenized)} B={batch_size} max_tok={max_tokens} p_min={tokenized[0][0]} p_max={max_p} max_pad={max_pad} gcap={max_global_cap}", flush=True)

    engine = SingleAllocGraphEngine(
        model, cfg,
        batch_size=batch_size,
        max_global_cap=max_global_cap,
        max_pad=max_pad,
        glob_bucket_step=2048 if max_global_cap <= 40000 else 8192,
    )
    kv_gb = engine.kv_allocated_bytes() / 2**30
    print(f"[{tag}] KV pool allocated: {kv_gb:.2f} GiB", flush=True)

    results: List[Dict] = []
    t0 = time.perf_counter()
    tot_gen_tok = 0
    try:
        for bs in range(0, len(tokenized), batch_size):
            chunk = tokenized[bs : bs + batch_size]
            cur_b = len(chunk)
            lp = max(x[0] for x in chunk)
            pad_lens = [lp - x[0] for x in chunk]
            inp = torch.full((cur_b, lp), pad_id, dtype=torch.long, device="cuda")
            pos = torch.zeros((cur_b, lp), dtype=torch.long, device="cuda")
            for j, (ln, ids, _r) in enumerate(chunk):
                pl = pad_lens[j]
                inp[j, pl:] = torch.tensor(ids, dtype=torch.long, device="cuda")
                pos[j, pl:] = torch.arange(ln, dtype=torch.long, device="cuda")

            torch.manual_seed(seed + bs)
            torch.cuda.manual_seed_all(seed + bs)
            gen_ids: List[List[int]] = [[] for _ in range(cur_b)]
            done = [False] * cur_b

            tb0 = time.perf_counter()
            with torch.inference_mode():
                logits = engine.reset_and_prefill(inp, pos, pad_lens)
                next_pos = torch.tensor([x[0] for x in chunk], dtype=torch.long, device="cuda").unsqueeze(1)
                for step in range(max_tokens):
                    nxt = sample_batch_topk(logits, temperature, top_p, top_k)
                    nxt_list = nxt.tolist()
                    any_new = False
                    for j in range(cur_b):
                        if not done[j]:
                            tid = int(nxt_list[j])
                            gen_ids[j].append(tid)
                            tot_gen_tok += 1
                            any_new = True
                            if tid in eos_ids:
                                done[j] = True
                    if all(done) or not any_new:
                        break
                    logits = engine.decode_step(nxt, next_pos)
                    next_pos = next_pos + 1
            dt_b = time.perf_counter() - tb0
            for j, (ln, _ids, r) in enumerate(chunk):
                raw_text = tok.decode(gen_ids[j], skip_special_tokens=False)
                truncated = (len(gen_ids[j]) >= max_tokens) and (gen_ids[j][-1] not in eos_ids)
                results.append({
                    "row": r,
                    "prompt_tokens": ln,
                    "gen_tokens": len(gen_ids[j]),
                    "truncated": truncated,
                    "rep_loop": _detect_rep_loop(raw_text),
                    "text": raw_text,
                })
            el = time.perf_counter() - t0
            print(
                f"  [{tag}] {min(bs + cur_b, len(tokenized)):3d}/{len(tokenized)} | batch_s={dt_b:.1f}s "
                f"| agg={tot_gen_tok/max(1e-6, el):.0f} tok/s | el={el/60:.1f}m",
                flush=True,
            )
    finally:
        del engine
        gc.collect()
        torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--benches", default="gpqa_diamond,aime_2026,hmmt_2025,hmmt_2026,lcb_v6,aa_lcr")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--gpqa-max-tokens", type=int, default=16384)
    ap.add_argument("--gpqa-batch-size", type=int, default=48)
    ap.add_argument("--aime-max-tokens", type=int, default=24576)
    ap.add_argument("--aime-batch-size", type=int, default=15)
    ap.add_argument("--seed", type=int, default=202601)
    ap.add_argument("--dry-data", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    benches = [b.strip() for b in args.benches.split(",") if b.strip()]

    if args.dry_data:
        for b in benches:
            if b == "gpqa_diamond":
                rs = load_gpqa(args.seed)
            elif b in ("aime_2026", "hmmt_2025", "hmmt_2026"):
                rs = load_math_bench(b)
            elif b == "lcb_v6":
                rs = load_lcb_v6()
            elif b == "aa_lcr":
                rs = load_aa_lcr()
            else:
                raise ValueError(b)
            print(f"[dry-data] {b:14s}: {len(rs):3d} rows | sample_prompt_chars={len(rs[0]['prompt'])}")
        print("[dry-data] ALL BENCHMARKS LOADED CLEANLY!")
        return

    from safetensors.torch import load_file as st_load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    ckpt = Path(args.ckpt)
    print(f"=== FULL CARD EVAL | ckpt={ckpt} | benches={benches} | temp={args.temperature} top_p={args.top_p} top_k={args.top_k} ===", flush=True)
    cfg = AutoConfig.from_pretrained(ckpt, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(ckpt, use_fast=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    sd = st_load_file(str(ckpt / "model.safetensors"))
    model.load_state_dict(sd, strict=True)
    del sd
    model = model.to("cuda", dtype=torch.bfloat16).eval()
    print(f"Model loaded: W={cfg.sliding_window} S={cfg.sliding_window_sink_tokens}", flush=True)

    summary_path = out_dir / "summary.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    for b in benches:
        res_path = out_dir / f"{b}.json"
        if res_path.exists():
            print(f"[{b}] already done at {res_path}; skipping", flush=True)
            continue
        t_b = time.perf_counter()

        if b == "gpqa_diamond":
            rows = load_gpqa(args.seed)
            outs = generate_batched(model, cfg, tok, rows, max_tokens=args.gpqa_max_tokens, batch_size=args.gpqa_batch_size, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, seed=args.seed, tag=b)
            correct = fin = fin_ok = trunc = rep = 0
            details = []
            for o in outs:
                pred = _extract_choice(o["text"])
                ok = (pred == o["row"]["gold"])
                correct += int(ok)
                trunc += int(o["truncated"])
                rep += int(o["rep_loop"])
                if not o["truncated"]:
                    fin += 1
                    fin_ok += int(ok)
                details.append({"id": o["row"]["id"], "gold": o["row"]["gold"], "pred": pred, "ok": ok, "gen_tokens": o["gen_tokens"], "truncated": o["truncated"], "rep_loop": o["rep_loop"]})
            payload = {"bench": b, "n": len(outs), "correct": correct, "acc": correct / len(outs), "finished": fin, "finished_correct": fin_ok, "truncated": trunc, "rep_loops": rep, "elapsed_min": round((time.perf_counter() - t_b) / 60, 2), "details": details}

        elif b in ("aime_2026", "hmmt_2025", "hmmt_2026"):
            rows = load_math_bench(b)
            bs = len(rows)
            outs = generate_batched(model, cfg, tok, rows, max_tokens=args.aime_max_tokens, batch_size=args.aime_batch_size, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, seed=args.seed, tag=b)
            correct = fin = fin_ok = trunc = rep = 0
            details = []
            for o in outs:
                pred = _extract_boxed_str(o["text"])
                ok = _math_equal(pred, o["row"]["gold"])
                correct += int(ok)
                trunc += int(o["truncated"])
                rep += int(o["rep_loop"])
                if not o["truncated"]:
                    fin += 1
                    fin_ok += int(ok)
                details.append({"id": o["row"]["id"], "gold": o["row"]["gold"], "pred": pred, "ok": ok, "gen_tokens": o["gen_tokens"], "truncated": o["truncated"], "rep_loop": o["rep_loop"]})
            payload = {"bench": b, "n": len(outs), "correct": correct, "acc": correct / len(outs), "finished": fin, "finished_correct": fin_ok, "truncated": trunc, "rep_loops": rep, "elapsed_min": round((time.perf_counter() - t_b) / 60, 2), "details": details}

        elif b == "lcb_v6":
            rows = load_lcb_v6()
            outs = generate_batched(model, cfg, tok, rows, max_tokens=args.gpqa_max_tokens, batch_size=args.gpqa_batch_size, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, seed=args.seed, tag=b)
            correct = trunc = rep = 0
            details = []
            for o in outs:
                code = _extract_python_code(o["text"])
                tests = (o["row"]["public_tests"] or []) + (o["row"]["private_tests"] or [])
                passed, total = _grade_lcb_problem(code, tests, o["row"]["metadata"], timeout_s=4.0)
                ok = (total > 0 and passed == total)
                correct += int(ok)
                trunc += int(o["truncated"])
                rep += int(o["rep_loop"])
                details.append({"id": o["row"]["id"], "title": o["row"]["title"], "difficulty": o["row"]["difficulty"], "passed": passed, "total_tests": total, "ok": ok, "gen_tokens": o["gen_tokens"], "truncated": o["truncated"], "rep_loop": o["rep_loop"]})
            payload = {"bench": b, "n": len(outs), "correct": correct, "acc": correct / len(outs), "truncated": trunc, "rep_loops": rep, "elapsed_min": round((time.perf_counter() - t_b) / 60, 2), "details": details}

        elif b == "aa_lcr":
            rows = load_aa_lcr()
            outs = generate_batched(model, cfg, tok, rows, max_tokens=4096, batch_size=8, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, seed=args.seed, tag=b, max_prompt_cap=122880)
            em_ok = sub_ok = trunc = rep = 0
            details = []
            for o in outs:
                txt = o["text"]
                ans_part = txt.split("</think>")[-1].replace("<|im_end|>", "").strip()
                gold = o["row"]["gold"]
                em = (ans_part.lower().strip() == gold.lower().strip())
                sub = (gold.lower().strip() in ans_part.lower().strip()) if gold.strip() else False
                em_ok += int(em)
                sub_ok += int(sub)
                trunc += int(o["truncated"])
                rep += int(o["rep_loop"])
                details.append({"id": o["row"]["id"], "category": o["row"]["category"], "prompt_tokens": o["prompt_tokens"], "gen_tokens": o["gen_tokens"], "gold": gold, "pred": ans_part[:1000], "em": em, "substr": sub, "truncated": o["truncated"], "rep_loop": o["rep_loop"]})
            payload = {"bench": b, "n": len(outs), "em_correct": em_ok, "em_acc": em_ok / len(outs), "substr_correct": sub_ok, "substr_acc": sub_ok / len(outs), "truncated": trunc, "rep_loops": rep, "elapsed_min": round((time.perf_counter() - t_b) / 60, 2), "details": details}
        else:
            raise ValueError(f"Unknown bench: {b}")

        res_path.write_text(json.dumps(payload, indent=2))
        s_row = {k: v for k, v in payload.items() if k != "details"}
        summary[b] = s_row
        summary_path.write_text(json.dumps(summary, indent=2))
        print(f"=== [{b}] DONE: {json.dumps(s_row)} ===", flush=True)

    print("=== FULL CARD EVAL COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
