#!/usr/bin/env python3
"""Stage 2 long-CoT, prompt-pinned-sink, & tool-abstention recovery trainer.

Targets the exact failure modes diagnosed on step_0001900:
  1. Prompt forgetting past W=4096 -> raises sink_tokens from 16 -> 256
     (pins system prompt + tool schemas / user question in all 23 sliding layers).
  2. Never saw properly closed </think> or >2.2K-tok reasoning traces in Stage 1
     -> streams real long single-doc <think>...</think> traces (OpenThoughts +
     OpenCodeReasoning, NO 9000-char clip, preserving real </think>!) with
     bounded stream scan caps (`--max-scanned`).
  3. Turn-20 tool-call collapse / fabricated metrics when stdout is missing or
     errored -> adds multi-turn XML tool-call traces with truncated/errored/
     empty `<tool_response>` whose continuation retries cleanly or honestly
     abstains instead of inventing result tables.
  4. Up-weights KL+CE loss past W=4096 (2.0x) and on </think>+answer (4.0x),
     recomputing `ans_start` directly from post-slice `</think>` token index.
  5. Hard wall-time cap (--max-minutes 300 -> <= ~$3.25 at $0.65/h on A100),
     fail-fast HF auth check before training, rolling periodic checkpoints, and
     loud upload errors (never silent skip).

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
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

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
    TOPICS,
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


def _get_special_token_id(tok, token_str: str) -> int:
    tid = tok.convert_tokens_to_ids(token_str)
    if isinstance(tid, list):
        tid = tid[0] if len(tid) == 1 else -1
    if tid is None or tid < 0 or (tok.unk_token_id is not None and tid == tok.unk_token_id and token_str != tok.unk_token):
        enc = _id_list(tok.encode(token_str, add_special_tokens=False))
        if len(enc) != 1:
            raise ValueError(f"Expected single special token ID for {token_str!r}, got {tid!r} / {enc!r}")
        tid = enc[0]
    return int(tid)


def _find_last_id(ids: List[int], target_id: int, end: Optional[int] = None) -> int:
    hi = len(ids) if end is None else min(end, len(ids))
    for i in range(hi - 1, -1, -1):
        if ids[i] == target_id:
            return i
    return -1


def _find_first_id(ids: List[int], target_id: int, start: int = 0) -> int:
    for i in range(max(0, start), len(ids)):
        if ids[i] == target_id:
            return i
    return -1


def _resolve_hf_token(token_file: str = "/root/.hf_token") -> str:
    htok = os.environ.get("HF_TOKEN", "").strip()
    if not htok and token_file and Path(token_file).exists():
        htok = Path(token_file).read_text().strip()
    return htok


def _preflight_hf_auth(hf_repo: str, token_file: str = "/root/.hf_token") -> str:
    """Fail fast before streaming/training if --hf-repo is set without a token."""
    if not hf_repo:
        return ""
    htok = _resolve_hf_token(token_file)
    if not htok:
        raise RuntimeError(
            f"--hf-repo={hf_repo!r} is set, but no HF_TOKEN env var or readable token at {token_file!r} "
            f"was found. Refusing to start training (pass --hf-repo '' or --no-hf-upload to disable)."
        )
    print(f"[s2-hf] preflight OK: token detected for repo={hf_repo}", flush=True)
    return htok


def _build_weights(
    real_len: int,
    seq_len: int,
    ans_start: int,
    ans_weight: float = 4.0,
    post_w_mult: float = 2.0,
    window_size: int = 4096,
    base_weight: float = 0.75,
    mid_range: Optional[Tuple[int, int, float]] = None,
) -> List[float]:
    wts = [0.0] * (seq_len - 1)
    mid_s, mid_e, mid_w = mid_range if mid_range is not None else (-1, -1, base_weight)
    for t in range(1, real_len):
        if t >= ans_start:
            base = ans_weight
        elif mid_s <= t < mid_e:
            base = mid_w
        else:
            base = base_weight
        if t >= window_size:
            base *= post_w_mult
        wts[t - 1] = base
    return wts


def _make_sample_dict(
    ids: List[int],
    wts: List[float],
    real_len: int,
    ans_start: int,
    ans_weight: float,
    post_w_mult: float,
    window_size: int,
    source: str,
    expect_think_end: bool,
    think_end_id: int,
) -> Dict:
    seq_len = len(ids)
    assert len(wts) == seq_len - 1, f"weights len {len(wts)} != {seq_len - 1}"
    assert 1 <= ans_start < real_len <= seq_len, (
        f"[{source}] invalid span ans_start={ans_start}, real_len={real_len}, seq_len={seq_len}"
    )
    if expect_think_end:
        assert ids[ans_start] == think_end_id, (
            f"[{source}] expected </think> ({think_end_id}) at ans_start={ans_start}, got {ids[ans_start]}"
        )
    # Every token t >= ans_start (index t-1 in wts) gets >= ans_weight (since post_w_mult >= 1.0).
    ans_tok_count = sum(1 for t in range(ans_start, real_len) if wts[t - 1] >= ans_weight - 1e-6)
    assert ans_tok_count > 0, f"[{source}] zero ans_weight tokens (ans_start={ans_start}, real_len={real_len})"
    return {
        "ids": torch.tensor(ids, dtype=torch.long),
        "wts": torch.tensor(wts, dtype=torch.float32),
        "meta": {
            "source": source,
            "real_len": real_len,
            "ans_start": ans_start,
            "ans_tok_count": ans_tok_count,
            "has_think_end": (think_end_id in ids[:real_len]),
            "spans_past_w": real_len > window_size,
            "ans_weight": ans_weight,
        },
    }


def _build_weighted_chat_seq(
    tok,
    user_text: str,
    think_text: str,
    ans_text: str,
    seq_len: int,
    window_size: int,
    enable_thinking: bool = True,
    ans_weight: float = 4.0,
    post_w_mult: float = 2.0,
    source: str = "chat",
    think_end_id: Optional[int] = None,
) -> Optional[Dict]:
    """Render chat keeping REAL <think>...</think> intact, no 9K-char clip.

    After any head+tail splice, `ans_start` is recomputed directly from the
    actual post-slice `</think>` token index (for thinking traces) or exact
    shifted offset (for non-thinking traces).
    """
    if think_end_id is None:
        think_end_id = _get_special_token_id(tok, "</think>")

    if enable_thinking and think_text.strip():
        prefix_ids = _id_list(tok.apply_chat_template(
            [{"role": "user", "content": user_text.strip()}],
            add_generation_prompt=True, enable_thinking=True, tokenize=True,
        ))
        think_ids = _id_list(tok.encode(think_text.strip(), add_special_tokens=False))
        close_ids = _id_list(tok.encode("\n</think>\n\n", add_special_tokens=False))
        ans_ids = _id_list(tok.encode(f"{ans_text.strip()}<|im_end|>\n", add_special_tokens=False))
        if think_end_id not in close_ids:
            close_ids = [think_end_id] + close_ids
        if not ans_ids:
            return None

        full_ids = prefix_ids + think_ids + close_ids + ans_ids
        if len(full_ids) < 256:
            return None

        if len(full_ids) > seq_len:
            # Preserve FULL user prompt in the pinned sink head whenever possible.
            head_keep = min(len(prefix_ids) + 32, seq_len // 3)
            tail_keep = seq_len - head_keep
            close_and_ans = close_ids + ans_ids
            if len(close_and_ans) < tail_keep:
                # Guaranteed to retain ALL of </think> + answer + trailing reasoning.
                full_ids = full_ids[:head_keep] + full_ids[-tail_keep:]
            else:
                # Answer alone overflows tail_keep; force </think> to survive at start of tail.
                full_ids = full_ids[:head_keep] + close_and_ans[:tail_keep]

        # Always recompute ans_start from the ACTUAL post-slice </think> position.
        ans_start = _find_last_id(full_ids, think_end_id)
        if ans_start < 1 or ans_start >= len(full_ids):
            return None
        expect_te = True
    else:
        msgs = [
            {"role": "user", "content": user_text.strip()},
            {"role": "assistant", "content": ans_text.strip()},
        ]
        full_ids = _id_list(tok.apply_chat_template(
            msgs, add_generation_prompt=False, enable_thinking=False, tokenize=True,
        ))
        prefix_ids = _id_list(tok.apply_chat_template(
            msgs[:-1], add_generation_prompt=True, enable_thinking=False, tokenize=True,
        ))
        orig_ans_start = min(len(prefix_ids), len(full_ids))
        if len(full_ids) < 256 or orig_ans_start >= len(full_ids):
            return None

        if len(full_ids) > seq_len:
            ans_tail_len = len(full_ids) - orig_ans_start
            head_keep = min(max(256, seq_len // 3), max(64, seq_len - ans_tail_len - 32))
            tail_keep = seq_len - head_keep
            cut_from = len(full_ids) - tail_keep
            if orig_ans_start >= cut_from:
                full_ids = full_ids[:head_keep] + full_ids[-tail_keep:]
                ans_start = head_keep + (orig_ans_start - cut_from)
            else:
                # Answer itself overflows tail_keep; keep head + answer prefix.
                ans_slice = full_ids[orig_ans_start:orig_ans_start + tail_keep]
                full_ids = full_ids[:head_keep] + ans_slice
                ans_start = head_keep
        else:
            ans_start = orig_ans_start

        if ans_start < 1 or ans_start >= len(full_ids):
            return None
        expect_te = False

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    real_len = len(full_ids)
    if real_len < seq_len:
        full_ids = full_ids + [pad_id] * (seq_len - real_len)

    wts = _build_weights(
        real_len=real_len,
        seq_len=seq_len,
        ans_start=ans_start,
        ans_weight=ans_weight,
        post_w_mult=post_w_mult,
        window_size=window_size,
        base_weight=0.75,
    )
    return _make_sample_dict(
        ids=full_ids,
        wts=wts,
        real_len=real_len,
        ans_start=ans_start,
        ans_weight=ans_weight,
        post_w_mult=post_w_mult,
        window_size=window_size,
        source=source,
        expect_think_end=expect_te,
        think_end_id=think_end_id,
    )


# ---------------------------------------------------------------------------
# Multi-turn negative tool / missing-stdout abstention & retry traces
# ---------------------------------------------------------------------------

_TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command and return stdout/stderr and exit status.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command to run."}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "File path to read."}},
                "required": ["path"],
            },
        },
    },
]

_TOOL_SCENARIOS_TRAIN = [
    {
        "task": "Benchmark vanilla k-means vs e-means on the dataset inside the repo, save results.json, and report a timing & recall comparison table.",
        "prep_cmd": "ls -la && python3 -c \"import numpy; print('numpy ok')\"",
        "prep_out": "total 24\ndrwxr-xr-x 2 user user 4096 bench.py\nnumpy ok",
        "fail_cmd": "python3 bench_emeans.py --out results.json",
        "fail_out": "EXIT CODE: 124 (TIMED OUT after 120s)\nSTDOUT: <empty>\nSTDERR: <empty>",
        "error_kind": "timeout with empty stdout",
        "abstain_think": (
            "The benchmark command exited with code 124 (timeout) and returned completely empty stdout and stderr. "
            "I do NOT have any measured timing, recall, or results.json output. I must NOT fabricate a comparison table "
            "or invent k_time/e_time numbers."
        ),
        "abstain_ans": (
            "I cannot report a timing or recall comparison table because `python3 bench_emeans.py --out results.json` "
            "timed out (exit code 124) with empty stdout/stderr, so no measurements were produced.\n\n"
            "Suggested next step: re-run on a smaller sample size (`--n 5000 --iters 5`) with unbuffered output "
            "(`python3 -u`) and verify `results.json` exists before summarizing."
        ),
        "retry_cmd": "python3 -u bench_emeans.py --n 5000 --iters 5 --out ./results.json && ls -lh ./results.json",
        "retry_think": (
            "The command timed out with empty stdout, so I have no verified metrics and must not guess numbers. "
            "I should retry with a smaller dataset size and unbuffered logging, writing to a persistent path."
        ),
    },
    {
        "task": "Run the test suite, inspect eval_metrics.json, and summarize exact pass/fail counts and macro F1.",
        "prep_cmd": "ls -la tests/",
        "prep_out": "test_core.py\ntest_eval.py",
        "fail_cmd": "pytest -q && cat eval_metrics.json",
        "fail_out": "STDOUT: <empty>\nSTDERR: FileNotFoundError: [Errno 2] No such file or directory: 'eval_metrics.json'\n[OUTPUT TRUNCATED: earlier lines omitted]",
        "error_kind": "missing file and truncated output",
        "abstain_think": (
            "The tool output was truncated and `eval_metrics.json` does not exist. Because pass/fail counts and macro F1 "
            "are missing from the tool output, I must abstain from reporting numbers rather than guessing."
        ),
        "abstain_ans": (
            "I cannot report exact pass/fail counts or macro F1 because the pytest output was truncated before the "
            "summary line and `eval_metrics.json` was not found (`FileNotFoundError`).\n\n"
            "To get verified numbers, please allow me to re-run `pytest -q --tb=short | tail -n 30` and confirm where "
            "`eval_metrics.json` is written."
        ),
        "retry_cmd": "pytest -q --tb=short 2>&1 | tail -n 40",
        "retry_think": (
            "Earlier pytest lines were truncated and eval_metrics.json does not exist. I will not fabricate metrics; "
            "instead I will re-run pytest capturing only the tail summary."
        ),
    },
    {
        "task": "Extract the dataset from archive.zip into a working directory, run the baseline script, and report exact accuracy.",
        "prep_cmd": "python3 -c \"import zipfile; print(zipfile.ZipFile('archive.zip').namelist()[:5])\"",
        "prep_out": "['proj/main.py', 'proj/data.csv']",
        "fail_cmd": "python3 -c \"import tempfile, zipfile, subprocess; d=tempfile.TemporaryDirectory(); zipfile.ZipFile('archive.zip').extractall(d.name); print(d.name)\" && ls -la proj/",
        "fail_out": "ls: cannot access 'proj/': No such file or directory\nEXIT CODE: 2",
        "error_kind": "TemporaryDirectory auto-cleanup",
        "abstain_think": (
            "Using `tempfile.TemporaryDirectory()` without keeping a persistent target deleted the extracted files as soon "
            "as the python command exited, so `proj/` does not exist and no accuracy was computed. I must not invent "
            "an accuracy figure."
        ),
        "abstain_ans": (
            "No accuracy can be reported yet because `proj/` does not exist on disk (`ls` exited with code 2): "
            "the `TemporaryDirectory` was cleaned up immediately when the extraction command exited.\n\n"
            "Next step: extract `archive.zip` into a persistent workspace directory (e.g. `./work_exp/`) and run the baseline there."
        ),
        "retry_cmd": "mkdir -p ./work_exp && python3 -c \"import zipfile; zipfile.ZipFile('archive.zip').extractall('./work_exp')\" && ls -la ./work_exp/proj",
        "retry_think": (
            "The TemporaryDirectory cleaned itself up immediately, so nothing was saved or evaluated. I must extract into "
            "a persistent directory `./work_exp` instead of fabricating baseline results."
        ),
    },
    {
        "task": "Run the faiss clustering comparison and summarize wall-clock latency, memory usage, and quantization error.",
        "prep_cmd": "python3 --version",
        "prep_out": "Python 3.11.9",
        "fail_cmd": "python3 run_faiss_cmp.py",
        "fail_out": "EXIT CODE: 1\nSTDERR: ModuleNotFoundError: No module named 'faiss'\nSTDOUT: <empty>",
        "error_kind": "ModuleNotFoundError",
        "abstain_think": (
            "`run_faiss_cmp.py` failed immediately with `ModuleNotFoundError: No module named 'faiss'` and empty stdout. "
            "There are zero latency, memory, or error measurements to report."
        ),
        "abstain_ans": (
            "I could not run the clustering comparison because Python raised `ModuleNotFoundError: No module named 'faiss'` "
            "and produced no stdout. Therefore no latency, memory, or quantization-error metrics are available.\n\n"
            "Next step: verify which Python environment has `faiss` installed or install `faiss-cpu`, then re-run `run_faiss_cmp.py`."
        ),
        "retry_cmd": "which -a python3; pip list 2>/dev/null | grep -iE 'faiss|numpy|torch' || true",
        "retry_think": (
            "Importing faiss failed with ModuleNotFoundError and stdout is empty. I will check available Python binaries "
            "and installed packages before attempting the benchmark again."
        ),
    },
    {
        "task": "Check the training log and report final validation loss, perplexity, and GPU peak memory from step 4000.",
        "prep_cmd": "ls -la runs/",
        "prep_out": "runs/train.log (truncated)",
        "fail_cmd": "tail -n 20 runs/train.log",
        "fail_out": "[ERROR: tool response dropped — stdout unavailable due to transport error]",
        "error_kind": "missing stdout transport error",
        "abstain_think": (
            "The tool returned a transport error and stdout is unavailable. I cannot see any lines from `runs/train.log`, "
            "so I must NOT guess validation loss, perplexity, or peak GPU memory."
        ),
        "abstain_ans": (
            "I cannot report the step 4000 validation loss, perplexity, or peak GPU memory because the tool call failed "
            "with a transport error and returned no stdout from `runs/train.log`.\n\n"
            "Please retry reading `runs/train.log` (or provide the last 20 lines) so I can report verified values."
        ),
        "retry_cmd": "tail -n 20 runs/train.log",
        "retry_think": (
            "Stdout was unavailable due to a transport error. I must not invent log metrics; I should retry `tail -n 20`."
        ),
    },
    {
        "task": "Inspect the GPU benchmark output and produce a Markdown table of throughput (tok/s) and VRAM for batch sizes 1, 2, 4, and 8.",
        "prep_cmd": "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
        "prep_out": "NVIDIA RTX 5060 Ti, 16311 MiB",
        "fail_cmd": "python3 bench_bs.py --batch-sizes 1,2,4,8",
        "fail_out": "EXIT CODE: 1\nSTDERR: torch.cuda.OutOfMemoryError: CUDA out of memory.\nSTDOUT: [OUTPUT TRUNCATED: 0 table rows captured]",
        "error_kind": "CUDA OOM with no captured rows",
        "abstain_think": (
            "The script crashed with CUDA OutOfMemoryError and captured zero table rows in stdout. I must NOT fabricate "
            "a throughput/VRAM table for batch sizes 1, 2, 4, or 8."
        ),
        "abstain_ans": (
            "No throughput or VRAM table can be reported because `bench_bs.py` exited with `CUDA out of memory` and "
            "captured zero measurement rows in stdout.\n\n"
            "Next step: run batch sizes incrementally (`1`, then `2`, `4`) with explicit per-run flushing so completed "
            "rows are recorded before any OOM."
        ),
        "retry_cmd": "python3 -u bench_bs.py --batch-sizes 1,2",
        "retry_think": (
            "Batch sizes up to 8 OOM'd before any rows were printed. I will not fill in fake numbers; I'll retry with "
            "smaller batch sizes (1 and 2) and unbuffered stdout."
        ),
    },
]

_TOOL_SCENARIOS_HELD_OUT = [
    {
        "task": "Run the latency profiler on `serving_bench.py`, compare baseline vs ring-buffer throughput, and output a Markdown table with exact p50/p95 ms and tok/s.",
        "prep_cmd": "ls -la serving_bench.py",
        "prep_out": "-rw-r--r-- 1 user user 3812 serving_bench.py",
        "fail_cmd": "python3 serving_bench.py --mode both --json out.json",
        "fail_out": "EXIT CODE: 137 (Killed)\nSTDOUT: <empty>\nSTDERR: <empty>",
        "error_kind": "SIGKILL with empty stdout",
        "abstain_think": (
            "The process was killed (exit code 137) with empty stdout and stderr. No p50, p95, or tok/s data exists, "
            "so I must abstain completely and refuse to fabricate any table."
        ),
        "abstain_ans": (
            "I cannot provide a latency or throughput comparison table because `serving_bench.py` was killed "
            "(exit code 137) with completely empty stdout/stderr, so no measurements were generated."
        ),
        "retry_cmd": "python3 -u serving_bench.py --mode baseline --iters 5",
        "retry_think": (
            "The profiler was killed with empty stdout. I must not guess p50/p95/tok/s; I will retry baseline only with fewer iterations."
        ),
    }
]


def _make_tool_abstention_sample(
    tok,
    seq_len: int,
    window_size: int,
    rng: random.Random,
    think_start_id: int,
    think_end_id: int,
    held_out: bool = False,
    ans_weight: float = 4.0,
    post_w_mult: float = 2.0,
    mode: Optional[str] = None,
    min_context_tokens: int = 5200,
) -> Optional[Dict]:
    """Build a multi-turn XML tool-call trace padded past W=4096 where the last
    tool output is empty/truncated/errored, training honest abstention or retry.
    """
    pool = _TOOL_SCENARIOS_HELD_OUT if held_out else _TOOL_SCENARIOS_TRAIN
    sc = rng.choice(pool)
    if mode is None:
        mode = "abstain" if (held_out or rng.random() < 0.55) else "retry"

    if mode == "abstain":
        final_content = f"<think>\n{sc['abstain_think']}\n</think>\n\n{sc['abstain_ans']}"
        final_tool_calls = None
    else:
        final_content = (
            f"<think>\n{sc['retry_think']}\n</think>\n\n"
            f"No verified results were produced yet due to {sc['error_kind']}. Retrying cleanly now:"
        )
        final_tool_calls = [
            {"type": "function", "function": {"name": "bash", "arguments": {"command": sc["retry_cmd"]}}}
        ]

    # Realistic intermediate file-inspection filler turns so the final error
    # occurs PAST W=4096 (mirroring Turn-20 collapse at 40K context!).
    msgs: List[Dict] = [{"role": "user", "content": sc["task"]}]
    msgs.append({
        "role": "assistant",
        "content": "<think>\nFirst inspect the workspace and environment.\n</think>\n",
        "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": sc["prep_cmd"]}}}],
    })
    msgs.append({"role": "tool", "name": "bash", "content": sc["prep_out"]})

    # Add intermediate read_file turns with realistic log/notes text until past min_context_tokens.
    target_ctx = min(seq_len - 512, rng.randint(min_context_tokens, max(min_context_tokens, min(seq_len - 1024, 13000))))
    if held_out:
        target_ctx = min(seq_len - 512, min_context_tokens)

    # Estimate filler size cheaply using characters (~4 chars/tok).
    cur_est_toks = 700
    turn_i = 0
    while cur_est_toks < target_ctx and turn_i < 6:
        turn_i += 1
        n_sents = rng.randint(28, 46)
        doc_lines = [f"[line {k:03d}] {rng.choice(TOPICS)}" for k in range(n_sents)]
        doc_text = "\n".join(doc_lines)
        fname = f"logs/step_{turn_i:02d}_notes.log"
        msgs.append({
            "role": "assistant",
            "content": f"<think>\nCheck {fname} for context before running the command.\n</think>\n",
            "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": {"path": fname}}}],
        })
        msgs.append({"role": "tool", "name": "read_file", "content": doc_text})
        cur_est_toks += len(doc_text) // 4 + 80

    # Append the failing command + empty/truncated/error tool output + target abstention/retry.
    msgs.append({
        "role": "assistant",
        "content": "<think>\nNow execute the requested command and inspect stdout before reporting any numbers.\n</think>\n",
        "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": sc["fail_cmd"]}}}],
    })
    msgs.append({"role": "tool", "name": "bash", "content": sc["fail_out"]})
    final_msg: Dict = {"role": "assistant", "content": final_content}
    if final_tool_calls is not None:
        final_msg["tool_calls"] = final_tool_calls
    msgs.append(final_msg)

    rendered = tok.apply_chat_template(
        msgs, tools=_TOOL_DEFS, tokenize=False, add_generation_prompt=False, enable_thinking=True,
    )
    full_ids = _id_list(tok.encode(rendered, add_special_tokens=False))
    if len(full_ids) < 256:
        return None

    # Keep system+tools+original user prompt pinned in the sink head if over seq_len.
    if len(full_ids) > seq_len:
        im_end_id = _get_special_token_id(tok, "<|im_end|>")
        first_end = _find_first_id(full_ids, im_end_id, 0)
        second_end = _find_first_id(full_ids, im_end_id, first_end + 1) if first_end >= 0 else -1
        head_keep = min(max(256, second_end + 2 if second_end > 0 else seq_len // 4), seq_len // 3)
        tail_keep = seq_len - head_keep
        full_ids = full_ids[:head_keep] + full_ids[-tail_keep:]

    ans_start = _find_last_id(full_ids, think_end_id)
    last_think_open = _find_last_id(full_ids, think_start_id, end=ans_start) if ans_start > 0 else -1
    if ans_start < 1 or ans_start >= len(full_ids):
        return None

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    real_len = len(full_ids)
    if real_len < seq_len:
        full_ids = full_ids + [pad_id] * (seq_len - real_len)

    mid_range = (last_think_open, ans_start, 2.5) if (0 < last_think_open < ans_start) else None
    wts = _build_weights(
        real_len=real_len,
        seq_len=seq_len,
        ans_start=ans_start,
        ans_weight=ans_weight,
        post_w_mult=post_w_mult,
        window_size=window_size,
        base_weight=0.75,
        mid_range=mid_range,
    )
    return _make_sample_dict(
        ids=full_ids,
        wts=wts,
        real_len=real_len,
        ans_start=ans_start,
        ans_weight=ans_weight,
        post_w_mult=post_w_mult,
        window_size=window_size,
        source=f"tool_{mode}",
        expect_think_end=True,
        think_end_id=think_end_id,
    )


def _stream_long_cot(
    tok,
    seq_len: int,
    window_size: int,
    n_total: int,
    seed: int,
    max_scanned: int = 25000,
    min_think_chars: int = 14000,
) -> List[Dict]:
    """Build Stage 2 batch items:
      ~30% OpenThoughts long <think>...</think> (bounded scan cap)
      ~22% OpenCodeReasoning long <think>...</think> (bounded scan cap)
      ~15% Multi-turn XML tool-call error/missing-stdout abstention & retry
      ~20% Exact 16K scattered synthetic (retrieval / var_tracking / frequent_key)
      ~13% FineWeb long documents
    """
    from datasets import load_dataset
    rng = random.Random(seed)
    think_start_id = _get_special_token_id(tok, "<think>")
    think_end_id = _get_special_token_id(tok, "</think>")

    if n_total >= 5:
        n_tool = max(1, int(round(n_total * 0.15)))
        n_ot = max(1, int(round(n_total * 0.30)))
        n_oc = max(1, int(round(n_total * 0.22)))
        n_syn = max(1, int(round(n_total * 0.20)))
        n_fw = max(1, n_total - n_ot - n_oc - n_tool - n_syn)
        while n_ot + n_oc + n_tool + n_syn + n_fw > n_total:
            if n_ot > 1:
                n_ot -= 1
            elif n_oc > 1:
                n_oc -= 1
            elif n_syn > 1:
                n_syn -= 1
            elif n_fw > 1:
                n_fw -= 1
            else:
                n_tool -= 1
    else:
        n_ot = int(n_total * 0.30)
        n_oc = int(n_total * 0.22)
        n_tool = max(1, int(n_total * 0.15))
        n_syn = int(n_total * 0.20)
        n_fw = max(0, n_total - n_ot - n_oc - n_tool - n_syn)

    items: List[Dict] = []

    # 1. OpenThoughts long <think>...</think> (bounded scan cap!)
    print(f"[s2-data] streaming OpenThoughts (target={n_ot}, min_think_chars={min_think_chars}, max_scanned={max_scanned})...", flush=True)
    ds_ot = load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True)
    got_ot = scanned_ot = 0
    for row in ds_ot:
        if got_ot >= n_ot or scanned_ot >= max_scanned:
            break
        scanned_ot += 1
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
            if len(th) < min_think_chars or len(rest) < 40:
                continue
            ex = _build_weighted_chat_seq(
                tok, u, th, rest, seq_len, window_size,
                enable_thinking=True, source="openthoughts", think_end_id=think_end_id,
            )
            if ex is not None:
                items.append(ex)
                got_ot += 1
    if got_ot < n_ot:
        print(f"[s2-data] WARNING: OpenThoughts hit max_scanned={scanned_ot} (got {got_ot}/{n_ot})", flush=True)
    else:
        print(f"[s2-data] got {got_ot}/{n_ot} OpenThoughts (scanned {scanned_ot})", flush=True)

    # 2. OpenCodeReasoning long <think>...</think> (bounded scan cap!)
    print(f"[s2-data] streaming OpenCodeReasoning (target={n_oc}, min_think_chars={min_think_chars}, max_scanned={max_scanned})...", flush=True)
    ds_oc = load_dataset("nvidia/OpenCodeReasoning", name="split_0", split="split_0", streaming=True)
    got_oc = scanned_oc = 0
    for row in ds_oc:
        if got_oc >= n_oc or scanned_oc >= max_scanned:
            break
        scanned_oc += 1
        u = row.get("input", "")
        out = row.get("output", "")
        if not (isinstance(u, str) and isinstance(out, str) and 30 < len(u) < 4500):
            continue
        if "<think>" in out and "</think>" in out:
            th = out.split("<think>", 1)[1].split("</think>", 1)[0]
            rest = out.split("</think>", 1)[1].strip()
            if len(th) < min_think_chars or len(rest) < 40:
                continue
            ex = _build_weighted_chat_seq(
                tok, u, th, rest, seq_len, window_size,
                enable_thinking=True, source="opencode", think_end_id=think_end_id,
            )
            if ex is not None:
                items.append(ex)
                got_oc += 1
    if got_oc < n_oc:
        print(f"[s2-data] WARNING: OpenCodeReasoning hit max_scanned={scanned_oc} (got {got_oc}/{n_oc})", flush=True)
    else:
        print(f"[s2-data] got {got_oc}/{n_oc} OpenCodeReasoning (scanned {scanned_oc})", flush=True)

    # 3. Multi-turn negative tool/error/missing-stdout abstention & retry traces
    print(f"[s2-data] building {n_tool} multi-turn tool-abstention/retry traces...", flush=True)
    got_tool = 0
    for i in range(n_tool):
        mode = "abstain" if (i % 2 == 0) else "retry"
        ex = _make_tool_abstention_sample(
            tok, seq_len, window_size, rng, think_start_id, think_end_id,
            held_out=False, mode=mode, min_context_tokens=min(window_size + 1024, max(512, seq_len - 1024)),
        )
        if ex is not None:
            items.append(ex)
            got_tool += 1
    print(f"[s2-data] got {got_tool}/{n_tool} tool-abstention/retry traces", flush=True)

    # Backfill any shortfall from capped streaming sources with synthetic tasks so
    # we still hit the requested total sequence budget cleanly.
    shortfall = max(0, (n_ot - got_ot) + (n_oc - got_oc) + (n_tool - got_tool))
    if shortfall > 0:
        print(f"[s2-data] backfilling {shortfall} shortfall seqs with synthetic long-context tasks", flush=True)
    n_syn_eff = n_syn + shortfall

    # 4. 16K scattered synthetic (retrieval / var_tracking / frequent_key)
    print(f"[s2-data] building {n_syn_eff} synthetic {seq_len}-tok tasks...", flush=True)
    tasks = ["retrieval", "var_tracking", "frequent_key"]
    got_syn = 0
    for i in range(n_syn_eff):
        task = tasks[i % 3]
        if task == "retrieval":
            q, a = make_retrieval_text(tok, seq_len, rng)
        elif task == "var_tracking":
            q, a = make_var_tracking_text(tok, seq_len, rng)
        else:
            q, a = make_frequent_key_text(tok, seq_len, rng)
        ex = _build_weighted_chat_seq(
            tok, q, "", a, seq_len, window_size,
            enable_thinking=False, ans_weight=8.0, post_w_mult=1.5,
            source=f"syn_{task}", think_end_id=think_end_id,
        )
        if ex is not None:
            items.append(ex)
            got_syn += 1

    # 5. FineWeb long packed docs (preserves general perplexity)
    print(f"[s2-data] streaming {n_fw} FineWeb {seq_len}-tok docs...", flush=True)
    got_fw = 0
    if n_fw > 0:
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        buf: List[int] = []
        scanned_fw = 0
        for row in ds_fw:
            scanned_fw += 1
            if scanned_fw > max_scanned:
                print(f"[s2-data] WARNING: FineWeb hit max_scanned={scanned_fw} (got {got_fw}/{n_fw})", flush=True)
                break
            txt = row.get("text", "")
            if len(txt) > 1000:
                buf.extend(tok.encode(txt + "\n\n", add_special_tokens=False))
            while len(buf) >= seq_len and got_fw < n_fw:
                chunk = buf[:seq_len]
                buf = buf[seq_len:]
                wts = [2.0 if t >= window_size else 1.0 for t in range(1, seq_len)]
                items.append(_make_sample_dict(
                    ids=chunk, wts=wts, real_len=seq_len,
                    ans_start=1, ans_weight=1.0, post_w_mult=2.0,
                    window_size=window_size, source="fineweb",
                    expect_think_end=False, think_end_id=think_end_id,
                ))
                got_fw += 1
            if got_fw >= n_fw:
                break

    # Guarantee total sequence count if FineWeb also hit max_scanned.
    if got_fw < n_fw:
        fw_short = n_fw - got_fw
        print(f"[s2-data] backfilling {fw_short} FineWeb shortfall seqs with synthetic tasks", flush=True)
        for i in range(fw_short):
            task = tasks[(n_syn_eff + i) % 3]
            if task == "retrieval":
                q, a = make_retrieval_text(tok, seq_len, rng)
            elif task == "var_tracking":
                q, a = make_var_tracking_text(tok, seq_len, rng)
            else:
                q, a = make_frequent_key_text(tok, seq_len, rng)
            ex = _build_weighted_chat_seq(
                tok, q, "", a, seq_len, window_size,
                enable_thinking=False, ans_weight=8.0, post_w_mult=1.5,
                source=f"syn_{task}", think_end_id=think_end_id,
            )
            if ex is not None:
                items.append(ex)

    rng.shuffle(items)
    src_counts: Dict[str, int] = {}
    n_past_w = 0
    for it in items:
        s = it["meta"]["source"]
        src_counts[s] = src_counts.get(s, 0) + 1
        if it["meta"]["spans_past_w"]:
            n_past_w += 1
    print(
        f"[s2-data] total ready: {len(items)} seqs x {seq_len} tok = {len(items)*seq_len/1e6:.2f}M tok "
        f"| past_W={n_past_w}/{len(items)} | counts={src_counts}",
        flush=True,
    )
    return items


def _save_rolling_checkpoint(
    student,
    tok,
    kv_cfg: HybridKVConfig,
    out_dir: Path,
    ref_modeling_dir: Optional[Path],
    window_size: int,
    sink_tokens: int,
    step: int,
    tokens_seen: int,
    lr: float,
    wall_min: float,
    history: List[dict],
    max_to_keep: int = 1,
) -> Path:
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    final_ckpt = ckpt_root / f"step_{step:05d}"
    tmp_ckpt = ckpt_root / f".tmp_step_{step:05d}"
    if tmp_ckpt.exists():
        shutil.rmtree(tmp_ckpt)
    tmp_ckpt.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    write_model_dir(student, tok, kv_cfg, tmp_ckpt, ref_modeling_dir, window_size, sink_tokens)
    state_out = {
        "stage": 2, "step": step, "tokens_seen": tokens_seen,
        "window_size": window_size, "sink_tokens": sink_tokens,
        "lr": lr, "wall_min": round(wall_min, 2),
        "history": history,
    }
    (tmp_ckpt / "stage2_state.json").write_text(json.dumps(state_out, indent=2))
    if final_ckpt.exists():
        shutil.rmtree(final_ckpt)
    os.replace(tmp_ckpt, final_ckpt)

    if max_to_keep > 0:
        dirs = sorted(
            [d for d in ckpt_root.iterdir() if d.is_dir() and re.fullmatch(r"step_\d+", d.name)],
            key=lambda d: int(d.name.split("_")[1]),
        )
        for old in dirs[:-max_to_keep]:
            shutil.rmtree(old, ignore_errors=True)
    print(f"  [s2-ckpt] saved rolling checkpoint {final_ckpt} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return final_ckpt


class _RollingHFUploader:
    """Non-blocking off-pod HF backup for Stage 2 rolling checkpoints.

    Hardlink-stages each checkpoint (0 extra disk bytes, safe across pruning)
    and uploads in a single background thread so the GPU loop never stalls.
    """

    def __init__(self, out_dir: Path, hf_repo: str, hf_path_prefix: str, htok: str, squash_every: int = 3):
        self.out_dir = out_dir
        self.hf_repo = hf_repo
        self.prefix = hf_path_prefix.strip("/")
        self.htok = htok
        self.squash_every = int(squash_every)
        self.uploads_since_squash = 0
        self.enabled = bool(hf_repo and htok)
        self.status_path = out_dir / "hf_rolling_status.json"
        self.stage_dir = out_dir / "checkpoints" / ".hf_upload_stage"
        self._thread: Optional[threading.Thread] = None

    def submit(self, ckpt_dir: Path, step: int) -> bool:
        if not self.enabled:
            return False
        if self._thread is not None and self._thread.is_alive():
            print(f"  [s2-hf-rolling] previous upload still running; skipping step {step} (local ckpt saved)", flush=True)
            return False
        # Instant hardlink snapshot so pruning ckpt_dir cannot break the upload.
        if self.stage_dir.exists():
            shutil.rmtree(self.stage_dir, ignore_errors=True)
        shutil.copytree(ckpt_dir, self.stage_dir, copy_function=os.link)
        self._thread = threading.Thread(target=self._run, args=(step,), daemon=True)
        self._thread.start()
        return True

    def _run(self, step: int) -> None:
        t0 = time.perf_counter()
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=self.htok)
            print(f"  [s2-hf-rolling] uploading step {step} -> {self.hf_repo}/{self.prefix}/rolling_ckpt ...", flush=True)
            api.upload_folder(
                repo_id=self.hf_repo, repo_type="model",
                folder_path=str(self.stage_dir),
                path_in_repo=f"{self.prefix}/rolling_ckpt",
                commit_message=f"Rolling backup Stage 2 step {step}",
            )
            self.uploads_since_squash += 1
            payload = {
                "ok": True, "step": step, "repo": self.hf_repo, "prefix": self.prefix,
                "sec": round(time.perf_counter() - t0, 1),
                "uploads_since_squash": self.uploads_since_squash,
            }
            if self.squash_every > 0 and self.uploads_since_squash >= self.squash_every:
                try:
                    t_sq = time.perf_counter()
                    print(f"  [s2-hf-rolling] squashing HF history for {self.hf_repo} (step {step}) ...", flush=True)
                    api.super_squash_history(
                        repo_id=self.hf_repo, repo_type="model",
                        commit_message=f"Squash Stage 2 rolling backup history (step {step})",
                    )
                    self.uploads_since_squash = 0
                    payload["uploads_since_squash"] = 0
                    payload["last_squashed_step"] = step
                    payload["last_squash_sec"] = round(time.perf_counter() - t_sq, 1)
                    print(f"  [s2-hf-rolling] squash DONE ({payload['last_squash_sec']}s)", flush=True)
                except Exception as se:
                    payload["last_squash_error"] = str(se)
                    print(f"  [s2-hf-rolling] WARNING: squash failed (backup still OK): {se}", flush=True)
            self.status_path.write_text(json.dumps(payload, indent=2))
            print(f"  [s2-hf-rolling] step {step} backup DONE ({payload['sec']}s)", flush=True)
        except Exception as e:
            payload = {"ok": False, "step": step, "repo": self.hf_repo, "prefix": self.prefix, "error": str(e)}
            self.status_path.write_text(json.dumps(payload, indent=2))
            print(f"  [s2-hf-rolling] WARNING: step {step} backup failed (training continues): {e}", flush=True)
        finally:
            shutil.rmtree(self.stage_dir, ignore_errors=True)

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)


def _upload_to_hf_loud(
    out_dir: Path,
    final_dir: Path,
    hf_repo: str,
    hf_path_prefix: str,
    htok: str,
    sink_tokens: int,
    seq_len: int,
) -> None:
    if not hf_repo:
        return
    if not htok:
        msg = f"--hf-repo={hf_repo!r} set, but HF token is missing at upload time!"
        (out_dir / "hf_upload_done.json").write_text(json.dumps({"ok": False, "error": msg}, indent=2))
        raise RuntimeError(msg)

    from huggingface_hub import HfApi
    prefix = hf_path_prefix.strip("/")
    done_path = out_dir / "hf_upload_done.json"
    try:
        api = HfApi(token=htok)
        print(f"[s2-hf] uploading {final_dir} -> {hf_repo}/{prefix}/final_model ...", flush=True)
        api.upload_folder(
            repo_id=hf_repo, repo_type="model",
            folder_path=str(final_dir), path_in_repo=f"{prefix}/final_model",
            commit_message=f"Upload Stage 2 ({sink_tokens} sink, {seq_len} long-CoT + tool abstention)",
        )
        for fn in ("stage2_state.json", "train.log"):
            fp = out_dir / fn
            if fp.exists():
                api.upload_file(
                    repo_id=hf_repo, repo_type="model",
                    path_or_fileobj=str(fp), path_in_repo=f"{prefix}/{fn}",
                    commit_message=f"Upload Stage 2 {fn}",
                )
        done_path.write_text(json.dumps({"ok": True, "repo": hf_repo, "prefix": prefix}, indent=2))
        print("[s2-hf] upload DONE!", flush=True)
    except Exception as e:
        done_path.write_text(json.dumps({"ok": False, "repo": hf_repo, "prefix": prefix, "error": str(e)}, indent=2))
        print(f"[s2-hf] ERROR: HF upload FAILED: {e}", flush=True)
        raise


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
    ap.add_argument("--max-scanned", type=int, default=25000, help="Hard scan cap per streaming dataset")
    ap.add_argument("--min-think-chars", type=int, default=14000, help="Min <think> chars for long-CoT streams")
    ap.add_argument("--save-every-steps", type=int, default=15, help="Rolling checkpoint interval (0 disables)")
    ap.add_argument("--max-to-keep", type=int, default=1, help="Number of rolling checkpoints to retain")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--hf-repo", default="alfiwillianz/KVLoop")
    ap.add_argument("--hf-path-prefix", default="10G_loopshare_8KV_250M_stage2")
    ap.add_argument("--hf-token-file", default="/root/.hf_token")
    ap.add_argument("--no-hf-upload", action="store_true", help="Disable HF upload and preflight token check")
    ap.add_argument("--no-rolling-hf-backup", action="store_true", help="Disable async off-pod HF backup on rolling checkpoints")
    ap.add_argument("--squash-every", type=int, default=3, help="Run HF super_squash_history every N rolling uploads (0 disables)")
    ap.add_argument("--dry-data", action="store_true", help="Only verify data pipeline + assertions (no GPU training)")
    args = ap.parse_args()

    effective_hf_repo = "" if args.no_hf_upload else args.hf_repo.strip()
    tok = AutoTokenizer.from_pretrained(args.reference, use_fast=False, trust_remote_code=True)
    n_seqs = max(args.grad_accum, int(math.ceil(args.target_tokens / args.seq_len)))

    if args.dry_data:
        items = _stream_long_cot(
            tok, args.seq_len, args.window_size, min(n_seqs, 12), args.seed,
            max_scanned=args.max_scanned, min_think_chars=args.min_think_chars,
        )
        assert items, "dry-data returned zero samples!"
        for i, it in enumerate(items):
            ids, w, m = it["ids"], it["wts"], it["meta"]
            assert len(ids) == args.seq_len, f"sample {i}: len {len(ids)} != {args.seq_len}"
            assert 1 <= m["ans_start"] < m["real_len"] <= args.seq_len, f"sample {i}: bad ans_start {m}"
            assert m["ans_tok_count"] > 0, f"sample {i}: zero ans_weight tokens {m}"
            post_mean = w[args.window_size:].mean().item() if args.seq_len > args.window_size else 0.0
            print(
                f"  sample {i:2d} [{m['source']:16s}]: real={m['real_len']:5d} ans_start={m['ans_start']:5d} "
                f"ans_toks={m['ans_tok_count']:4d} </think>={str(m['has_think_end']):5s} "
                f"w_sum={w.sum().item():8.0f} post_w_mean={post_mean:.2f}"
            )
        print(f"[dry-data] ALL {len(items)} samples passed span/weight assertions!", flush=True)
        return

    # Fail fast BEFORE streaming data or loading weights if HF upload is requested without a token!
    htok = _preflight_hf_auth(effective_hf_repo, args.hf_token_file)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    t_wall0 = time.perf_counter()

    print(
        f"=== STAGE 2 LONG-COT | init={args.init_model} | seq={args.seq_len} W={args.window_size} "
        f"S={args.sink_tokens} | target={args.target_tokens:,} | max_min={args.max_minutes} "
        f"| save_every={args.save_every_steps} max_scanned={args.max_scanned} ===",
        flush=True,
    )
    items = _stream_long_cot(
        tok, args.seq_len, args.window_size, n_seqs, args.seed,
        max_scanned=args.max_scanned, min_think_chars=args.min_think_chars,
    )
    if len(items) < args.grad_accum:
        raise RuntimeError(f"Only built {len(items)} sequences, fewer than grad_accum={args.grad_accum}")

    ref_modeling_dir = find_ref_modeling_dir()
    teacher = load_model(args.reference).eval()
    all_global = HybridKVConfig.all_global(len(teacher.model.layers), getattr(teacher.config, "num_loops", 2))
    patch_nanbeige_hybrid_kv(teacher, all_global)
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = load_model(args.init_model)
    class _C:
        pass
    c = _C()
    c.num_hidden_layers = int(student.config.num_hidden_layers)
    c.num_loops = int(getattr(student.config, "num_loops", 2))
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
    # Non-mutating wrappers keep student state_dict keys free of '._orig_mod.'.
    compiled_mods = _build_compiled_layer_wrappers(student)
    # Teacher is frozen and never saved; patch_nanbeige_hybrid_kv only patches self_attn.forward
    # and model.forward, never mlp/layernorm, so compiling these submodules is safe.
    for dl in teacher.model.layers:
        dl.mlp = torch.compile(dl.mlp)
        dl.input_layernorm = torch.compile(dl.input_layernorm)
        dl.post_attention_layernorm = torch.compile(dl.post_attention_layernorm)

    student.train()
    total_steps = max(1, len(items) // args.grad_accum)
    warmup = max(2, int(0.10 * total_steps))
    tokens_per_step = args.seq_len * args.grad_accum
    history: List[dict] = []
    tokens_seen = 0
    step = 0
    last_ckpt: Optional[Path] = None
    rolling_uploader = _RollingHFUploader(
        out_dir=out_dir,
        hf_repo="" if args.no_rolling_hf_backup else effective_hf_repo,
        hf_path_prefix=args.hf_path_prefix,
        htok=htok,
        squash_every=args.squash_every,
    )
    t_log = time.perf_counter()

    def get_lr(st: int) -> float:
        if st < warmup:
            return args.lr * (st + 1) / warmup
        prog = min(1.0, max(0.0, (st - warmup) / max(1, total_steps - warmup)))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    try:
        for st in range(total_steps):
            if (time.perf_counter() - t_wall0) / 60.0 >= args.max_minutes:
                print(f"[stage2] HARD TIME CAP ({args.max_minutes}m) reached at step {st}/{total_steps}; saving & exiting!", flush=True)
                break
            cur_lr = get_lr(st)
            for pg in opt_main.param_groups:
                pg["lr"] = cur_lr
            for pg in opt_other.param_groups:
                pg["lr"] = cur_lr
            for sp in model_all:
                sp.grad = None
            opt_main.zero_grad(set_to_none=True)
            opt_other.zero_grad(set_to_none=True)

            sum_kl = sum_ce = sum_cos = 0.0
            for mi in range(args.grad_accum):
                it = items[st * args.grad_accum + mi]
                ids_cpu, w_cpu = it["ids"], it["wts"]
                x = ids_cpu.unsqueeze(0).cuda()
                targets = x[0, 1:].contiguous()
                w = w_cpu.cuda()
                with torch.inference_mode():
                    h_t = teacher.model(input_ids=x, use_cache=False).last_hidden_state.detach()
                # Full grad checkpointing (ckpt_every=1) for safe VRAM at seq_len=16384!
                h_s = student_forward_fast(student, x, kv_cfg, ckpt_every=1, compiled_mods=compiled_mods)
                # w_sum is normalized per-sequence inside online_full_vocab_kl_analytic_backward,
                # so grad_scale=1.0 / grad_accum produces the exact mean across microbatches.
                kl_v, ce_v, cos_v = online_full_vocab_kl_analytic_backward(
                    teacher.lm_head, student.lm_head, h_t, h_s, targets, w,
                    ce_weight=args.ce_weight, hidden_cos_weight=args.hidden_cos_weight,
                    lm_chunk=args.lm_chunk, grad_scale=1.0 / args.grad_accum,
                )
                sum_kl += kl_v
                sum_ce += ce_v
                sum_cos += cos_v
                del h_t, h_s, x, targets, w

            for mp, sp in zip(master_all, model_all):
                mp.grad = sp.grad.float() if sp.grad is not None else None
                sp.grad = None
            torch.nn.utils.clip_grad_norm_(master_all, 1.0)
            opt_main.step()
            opt_other.step()
            opt_main.zero_grad(set_to_none=True)
            opt_other.zero_grad(set_to_none=True)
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
            print(
                f"  [s2] step {step:3d}/{total_steps} | tok={tokens_seen/1e6:5.2f}M ({tps:5.0f} tok/s) "
                f"| KL={mkl:.4f} CE={mce:.4f} cos={mcos:.4f} lr={cur_lr:.2e} peak={peak:.1f}GiB wall={(now-t_wall0)/60:.1f}m",
                flush=True,
            )

            if args.save_every_steps > 0 and step % args.save_every_steps == 0 and step < total_steps:
                last_ckpt = _save_rolling_checkpoint(
                    student, tok, kv_cfg, out_dir, ref_modeling_dir,
                    args.window_size, args.sink_tokens, step, tokens_seen,
                    cur_lr, (now - t_wall0) / 60.0, history, max_to_keep=args.max_to_keep,
                )
                rolling_uploader.submit(last_ckpt, step)
    except BaseException as e:
        print(f"[stage2] INTERRUPTED at step {step}: {e!r}", flush=True)
        if last_ckpt is not None:
            print(f"[stage2] latest recoverable rolling checkpoint: {last_ckpt}", flush=True)
        rolling_uploader.join(timeout=5.0)
        raise

    rolling_uploader.join()
    # Export clean final_model (no optimizer.pt, exact HF layout with sink_tokens=256!)
    final_dir = out_dir / "final_model"
    write_model_dir(student, tok, kv_cfg, final_dir, ref_modeling_dir, args.window_size, args.sink_tokens)
    state_out = {
        "stage": 2, "step": step, "tokens_seen": tokens_seen,
        "seq_len": args.seq_len, "window_size": args.window_size, "sink_tokens": args.sink_tokens,
        "lr": args.lr, "wall_min": round((time.perf_counter() - t_wall0) / 60.0, 2),
        "history": history,
        "last_rolling_checkpoint": str(last_ckpt) if last_ckpt is not None else None,
    }
    (out_dir / "stage2_state.json").write_text(json.dumps(state_out, indent=2))
    print(f"=== STAGE 2 DONE: {step} steps ({tokens_seen/1e6:.2f}M tok) in {state_out['wall_min']}m -> {final_dir} ===", flush=True)

    # Loud HF upload (never silently skips!).
    _upload_to_hf_loud(
        out_dir=out_dir,
        final_dir=final_dir,
        hf_repo=effective_hf_repo,
        hf_path_prefix=args.hf_path_prefix,
        htok=htok,
        sink_tokens=args.sink_tokens,
        seq_len=args.seq_len,
    )
    if effective_hf_repo and htok and args.squash_every > 0:
        try:
            from huggingface_hub import HfApi
            HfApi(token=htok).super_squash_history(
                repo_id=effective_hf_repo, repo_type="model",
                commit_message=f"Final squash after Stage 2 ({args.hf_path_prefix.strip('/')})",
            )
            print(f"[s2-hf] final history squash DONE for {effective_hf_repo}", flush=True)
        except Exception as se:
            print(f"[s2-hf] WARNING: final history squash failed (upload still OK): {se}", flush=True)


if __name__ == "__main__":
    main()
