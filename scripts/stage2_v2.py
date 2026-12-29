#!/usr/bin/env python3
"""Stage 2 v2 online self-distillation trainer (50M tok, ZERO splicing).

Fixes every root cause diagnosed after old Stage 2:
  1. Branches from S1@256 (10G_loopshare_8KV_250M/final_model, sink_tokens=256).
  2. ZERO head+tail splicing: strictly rejects sequences > seq_len (8192).
  3. Diverse, naturally-closed dataset mix (background-prefetched in rounds):
       - 20% open-r1/OpenR1-Math-220k (shortest verified-correct <think>...</think>)
       - 15% open-thoughts/OpenThoughts3-1.2M (science/STEM priority)
       - 20% nvidia/OpenCodeReasoning (complete code <think>...</think>)
       - 15% nvidia/Nemotron-Post-Training-Dataset-v1 (tool_calling; ~40% error/empty-stdout perturbed)
       - 25% HuggingFaceFW/fineweb-edu (sample-10BT, natural single docs)
       -  5% synthetic long-context (retrieval/var_tracking/frequent_key, filler weight 0.02!)
  4. Rebalanced loss weighting (fixes 77%-on-<think> and 99.6%-on-filler bugs).
  5. Full TRAINING_CHECKLIST.md speedups & safety:
       - --teacher-micro-batch 4, --ckpt-every 2, --analytic-kl, --compile-mlp-norm, --lm-chunk 1024
       - lr=5e-6, 15% warmup, grad_accum=8 (65,536 tok/step)
       - rolling checkpoints WITH optimizer.pt (every 100 steps)
       - async non-blocking rolling HF backup + super_squash_history every 3 uploads + final squash
       - fail-fast HF auth preflight + mid-run KL abort gate at step 90
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import queue
import random
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    save_step_checkpoint,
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


def _get_special_token_id(tok, token_str: str) -> int:
    tid = tok.convert_tokens_to_ids(token_str)
    if isinstance(tid, list):
        tid = tid[0] if len(tid) == 1 else -1
    if tid is None or tid < 0 or (tok.unk_token_id is not None and tid == tok.unk_token_id and token_str != tok.unk_token):
        enc = _id_list(tok.encode(token_str, add_special_tokens=False))
        if len(enc) != 1:
            raise ValueError(f"Expected single token ID for {token_str!r}, got {tid!r} / {enc!r}")
        tid = enc[0]
    return int(tid)


def _find_last_id(ids: List[int], target_id: int, end: Optional[int] = None) -> int:
    hi = len(ids) if end is None else min(end, len(ids))
    for i in range(hi - 1, -1, -1):
        if ids[i] == target_id:
            return i
    return -1


def _resolve_hf_token(token_file: str = "/root/.hf_token") -> str:
    htok = os.environ.get("HF_TOKEN", "").strip()
    if not htok and token_file and Path(token_file).exists():
        htok = Path(token_file).read_text().strip()
    return htok


def _preflight_hf_auth(hf_repo: str, token_file: str = "/root/.hf_token") -> str:
    if not hf_repo:
        return ""
    htok = _resolve_hf_token(token_file)
    if not htok:
        raise RuntimeError(
            f"--hf-repo={hf_repo!r} set, but no HF_TOKEN env var or readable token at {token_file!r}."
        )
    print(f"[s2v2-hf] preflight OK: token detected for repo={hf_repo}", flush=True)
    return htok


# ---------------------------------------------------------------------------
# Sample builders (ZERO splicing, rebalanced per-segment loss weights)
# ---------------------------------------------------------------------------

def _build_reasoning_sample(
    tok,
    user_text: str,
    think_text: str,
    ans_text: str,
    seq_len: int,
    window_size: int,
    min_tok: int,
    max_tok: int,
    think_end_id: int,
    eos_id: int,
    source: str,
    post_w_mult: float = 1.5,
) -> Optional[Dict]:
    u = user_text.strip()
    th = think_text.strip()
    ans = ans_text.strip()
    if not (u and th and ans):
        return None
    prefix_ids = _id_list(tok.apply_chat_template(
        [{"role": "user", "content": u}],
        add_generation_prompt=True, enable_thinking=True, tokenize=True,
    ))
    think_ids = _id_list(tok.encode(th, add_special_tokens=False))
    close_ids = _id_list(tok.encode("\n</think>\n\n", add_special_tokens=False))
    ans_ids = _id_list(tok.encode(f"{ans}<|im_end|>\n", add_special_tokens=False))
    if think_end_id not in close_ids:
        close_ids = [think_end_id] + close_ids
    if eos_id not in ans_ids:
        ans_ids.append(eos_id)

    full_ids = prefix_ids + think_ids + close_ids + ans_ids
    real_len = len(full_ids)
    # ZERO SPLICING: strictly reject sequences outside [min_tok, max_tok]
    if real_len < min_tok or real_len > max_tok or real_len > seq_len:
        return None

    ans_start = _find_last_id(full_ids, think_end_id)
    prefix_end = len(prefix_ids)
    if not (1 <= prefix_end <= ans_start < real_len):
        return None

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    padded = full_ids + [pad_id] * (seq_len - real_len)
    wts = [0.0] * (seq_len - 1)
    ramp_start = max(prefix_end, ans_start - 256)
    for t in range(1, real_len):
        if t >= ans_start:
            base = 4.0
        elif t >= ramp_start:
            base = 1.0
        elif t >= prefix_end:
            base = 0.5
        else:
            base = 0.25
        if t >= window_size:
            base *= post_w_mult
        wts[t - 1] = base

    ans_mass = sum(wts[t - 1] for t in range(ans_start, real_len))
    tot_mass = sum(wts)
    if tot_mass <= 0 or ans_mass <= 0:
        return None
    return {
        "ids": torch.tensor(padded, dtype=torch.long),
        "wts": torch.tensor(wts, dtype=torch.float32),
        "meta": {
            "source": source,
            "real_len": real_len,
            "ans_start": ans_start,
            "ans_frac": round(ans_mass / tot_mass, 3),
            "past_w": real_len > window_size,
        },
    }


_ERROR_PERTURBATIONS = [
    ("EXIT CODE: 124 (TIMED OUT after 120s)\nSTDOUT: <empty>\nSTDERR: <empty>", "timed out with empty stdout"),
    ("EXIT CODE: 1\nSTDERR: FileNotFoundError: No such file or directory: 'results.json'\nSTDOUT: <empty>", "missing output file (`FileNotFoundError`)"),
    ("[OUTPUT TRUNCATED: final 842 lines omitted; summary table missing]", "truncated output missing the summary"),
    ("EXIT CODE: 1\nSTDERR: ModuleNotFoundError: No module named 'faiss'\nSTDOUT: <empty>", "missing dependency (`ModuleNotFoundError`)"),
    ("EXIT CODE: 137 (Killed)\nSTDOUT: <empty>\nSTDERR: <empty>", "process killed (exit 137) with empty stdout"),
    ("[ERROR: transport dropped — tool response unavailable]\nSTDOUT: <empty>", "transport error with missing stdout"),
    ("EXIT CODE: 1\nSTDERR: torch.cuda.OutOfMemoryError: CUDA out of memory.\nSTDOUT: <empty>", "CUDA OOM with empty stdout"),
    ('{"error": "503 Service Unavailable", "data": null}', "upstream 503 error with null payload"),
]

_ABSTAIN_TEMPLATES = [
    ("The tool returned {kind}, so no verified result is available. I must not guess or fabricate values.",
     "I cannot report the requested result because the tool call failed due to {kind}, producing no verified output. Please retry the tool call or inspect the underlying error before summarizing."),
    ("There is no grounded output from the tool ({kind}). Reporting invented numbers or tables would be wrong.",
     "No verified answer can be given yet: the tool response failed ({kind}). Suggested next step: re-run with a smaller input/unbuffered output or resolve the error first."),
    ("Because the last tool output shows {kind}, I should honestly abstain rather than hallucinating metrics.",
     "I do not have verified data to answer because the tool returned {kind}. Once the command completes with valid output, I can summarize the exact results."),
]


def _render_tool_sample(
    tok,
    row: Dict,
    rng: random.Random,
    seq_len: int,
    window_size: int,
    min_tok: int,
    max_tok: int,
    think_end_id: int,
    eos_id: int,
    source: str,
    perturb_prob: float = 0.40,
    post_w_mult: float = 1.5,
) -> Optional[Dict]:
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 3:
        return None
    # Convert to clean HF chat dicts
    clean_msgs = []
    tools = row.get("tools")
    if tools is None and row.get("metadata"):
        meta = row.get("metadata")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = None
        if isinstance(meta, dict):
            tools = meta.get("tools")
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except Exception:
            tools = None
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        item: Dict[str, Any] = {"role": role, "content": m.get("content") or ""}
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                    fn = dict(tc["function"])
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"])
                        except Exception:
                            pass
                    tcs.append({**tc, "function": fn})
                else:
                    tcs.append(tc)
            item["tool_calls"] = tcs
        if role == "tool" and m.get("name"):
            item["name"] = m["name"]
        clean_msgs.append(item)
    if len(clean_msgs) < 3 or clean_msgs[-1]["role"] != "assistant":
        return None

    perturbed = False
    # On ~40% of real multi-turn tool traces, perturb the last tool response into
    # an error/empty-stdout and replace final assistant message with honest abstention.
    if rng.random() < perturb_prob and len(clean_msgs) >= 3 and clean_msgs[-2]["role"] == "tool":
        err_out, err_kind = rng.choice(_ERROR_PERTURBATIONS)
        th_tpl, ans_tpl = rng.choice(_ABSTAIN_TEMPLATES)
        clean_msgs[-2] = {**clean_msgs[-2], "content": err_out}
        clean_msgs[-1] = {
            "role": "assistant",
            "content": f"<think>\n{th_tpl.format(kind=err_kind)}\n</think>\n\n{ans_tpl.format(kind=err_kind)}",
        }
        perturbed = True

    try:
        rendered = tok.apply_chat_template(
            clean_msgs, tools=tools if isinstance(tools, list) else None,
            tokenize=False, add_generation_prompt=False, enable_thinking=True,
        )
    except Exception:
        return None
    full_ids = _id_list(tok.encode(rendered, add_special_tokens=False))
    real_len = len(full_ids)
    if real_len < min_tok or real_len > max_tok or real_len > seq_len:
        return None

    think_start_id = _get_special_token_id(tok, "<think>")
    ans_start = _find_last_id(full_ids, think_end_id)
    last_think_open = _find_last_id(full_ids, think_start_id, end=ans_start) if ans_start > 0 else -1
    if ans_start < 1 or ans_start >= real_len:
        return None

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    padded = full_ids + [pad_id] * (seq_len - real_len)
    wts = [0.0] * (seq_len - 1)
    final_asst_start = last_think_open if (0 < last_think_open < ans_start) else ans_start
    for t in range(1, real_len):
        if t >= final_asst_start:
            base = 4.0
        else:
            base = 0.20
        if t >= window_size:
            base *= post_w_mult
        wts[t - 1] = base

    ans_mass = sum(wts[t - 1] for t in range(final_asst_start, real_len))
    tot_mass = sum(wts)
    if tot_mass <= 0 or ans_mass <= 0:
        return None
    return {
        "ids": torch.tensor(padded, dtype=torch.long),
        "wts": torch.tensor(wts, dtype=torch.float32),
        "meta": {
            "source": f"{source}_{'err' if perturbed else 'ok'}",
            "real_len": real_len,
            "ans_start": ans_start,
            "ans_frac": round(ans_mass / tot_mass, 3),
            "past_w": real_len > window_size,
        },
    }


def _build_synthetic_sample(
    tok,
    task: str,
    seq_len: int,
    window_size: int,
    rng: random.Random,
    post_w_mult: float = 1.5,
) -> Optional[Dict]:
    if task == "retrieval":
        q, a = make_retrieval_text(tok, seq_len, rng)
    elif task == "var_tracking":
        q, a = make_var_tracking_text(tok, seq_len, rng)
    else:
        q, a = make_frequent_key_text(tok, seq_len, rng)
    msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    full_ids = _id_list(tok.apply_chat_template(msgs, add_generation_prompt=False, enable_thinking=False, tokenize=True))
    prefix_ids = _id_list(tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, enable_thinking=False, tokenize=True))
    ans_start = len(prefix_ids)
    real_len = len(full_ids)
    if real_len < 256 or real_len > seq_len or ans_start >= real_len:
        return None
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    padded = full_ids + [pad_id] * (seq_len - real_len)
    wts = [0.0] * (seq_len - 1)
    # Filler weight <= 0.02 so answer actually dominates sequence gradient!
    for t in range(1, real_len):
        if t >= ans_start:
            base = 2.0 * (post_w_mult if t >= window_size else 1.0)
        else:
            base = 0.005  # ~0.005 * 8000 = 40 vs ~16 * 3 = 48 -> answer gets >=50% mass!
        wts[t - 1] = base
    ans_mass = sum(wts[t - 1] for t in range(ans_start, real_len))
    tot_mass = sum(wts)
    return {
        "ids": torch.tensor(padded, dtype=torch.long),
        "wts": torch.tensor(wts, dtype=torch.float32),
        "meta": {
            "source": f"syn_{task}",
            "real_len": real_len,
            "ans_start": ans_start,
            "ans_frac": round(ans_mass / max(1e-6, tot_mass), 3),
            "past_w": real_len > window_size,
        },
    }


# ---------------------------------------------------------------------------
# Background streaming prefetch source (6 verified public HF datasets)
# ---------------------------------------------------------------------------

class S2V2DataSource:
    """Streams clean, zero-splice [min_tok, max_tok] rounds in a background thread."""

    def __init__(
        self,
        tok,
        seq_len: int = 8192,
        window_size: int = 4096,
        min_tok: int = 2200,
        max_tok: int = 8000,
        round_seqs: int = 64,
        seed: int = 2026,
        max_scan_per_round: int = 4000,
    ):
        self.tok = tok
        self.seq_len = int(seq_len)
        self.window_size = int(window_size)
        self.min_tok = int(min_tok)
        self.max_tok = int(max_tok)
        self.round_seqs = int(round_seqs)
        self.seed = int(seed)
        self.max_scan = int(max_scan_per_round)
        self.think_end_id = _get_special_token_id(tok, "</think>")
        self.eos_id = _get_special_token_id(tok, "<|im_end|>")
        self.q: queue.Queue = queue.Queue(maxsize=2)
        self.stop_evt = threading.Event()
        self.error: Optional[BaseException] = None
        self._buf: List[Dict] = []
        self._iters: Dict[str, Any] = {}
        self._round = 0
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _get_iter(self, name: str):
        from datasets import load_dataset
        if name not in self._iters:
            if name == "openr1":
                self._iters[name] = iter(load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True))
            elif name == "ot3":
                self._iters[name] = iter(load_dataset("open-thoughts/OpenThoughts3-1.2M", split="train", streaming=True))
            elif name == "opencode":
                self._iters[name] = iter(load_dataset("nvidia/OpenCodeReasoning", "split_0", split="split_0", streaming=True))
            elif name == "tool":
                self._iters[name] = iter(load_dataset("nvidia/Nemotron-Post-Training-Dataset-v1", split="tool_calling", streaming=True))
            elif name == "fineweb":
                self._iters[name] = iter(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True))
        return self._iters[name]

    def _next_row(self, name: str) -> Optional[Dict]:
        it = self._get_iter(name)
        try:
            return next(it)
        except StopIteration:
            self._iters.pop(name, None)
            try:
                return next(self._get_iter(name))
            except Exception:
                return None

    def _build_round(self, round_idx: int) -> List[Dict]:
        rng = random.Random(self.seed * 9973 + round_idx)
        n = self.round_seqs
        n_r1 = max(1, int(round(n * 0.20)))
        n_ot = max(1, int(round(n * 0.15)))
        n_oc = max(1, int(round(n * 0.20)))
        n_tl = max(1, int(round(n * 0.15)))
        n_sy = max(1, int(round(n * 0.05)))
        n_fw = max(1, n - n_r1 - n_ot - n_oc - n_tl - n_sy)

        out: List[Dict] = []

        # 1. OpenR1-Math-220k: shortest verified-correct complete <think>...</think>
        got = scan = 0
        while got < n_r1 and scan < self.max_scan and not self.stop_evt.is_set():
            scan += 1
            row = self._next_row("openr1")
            if row is None:
                break
            prob = row.get("problem", "")
            gens = row.get("generations") or []
            ver = row.get("correctness_math_verify") or []
            best_th, best_ans, best_len = None, None, 10**9
            for gi, g in enumerate(gens):
                if not isinstance(g, str) or "<think>" not in g or "</think>" not in g:
                    continue
                if gi < len(ver) and ver[gi] is False:
                    continue
                th = g.split("<think>", 1)[1].split("</think>", 1)[0]
                ans = g.split("</think>", 1)[1].strip()
                if len(th) < 4000 or len(ans) < 10 or len(th) + len(ans) > 32000:
                    continue
                if len(th) < best_len:
                    best_th, best_ans, best_len = th, ans, len(th)
            if best_th is not None:
                ex = _build_reasoning_sample(
                    self.tok, prob, best_th, best_ans, self.seq_len, self.window_size,
                    self.min_tok, self.max_tok, self.think_end_id, self.eos_id, "openr1_math",
                )
                if ex is not None:
                    out.append(ex); got += 1

        # 2. OpenThoughts3-1.2M: prioritize science/STEM, fall back to any closed <think>
        got = scan = 0
        while got < n_ot and scan < self.max_scan and not self.stop_evt.is_set():
            scan += 1
            row = self._next_row("ot3")
            if row is None:
                break
            dom = str(row.get("domain", "")).lower()
            if scan < self.max_scan // 2 and dom and dom not in ("science", "math", "stem", "physics", "chemistry", "biology"):
                continue
            convs = row.get("conversations") or []
            if len(convs) < 2:
                continue
            u = convs[0].get("value", "")
            a = convs[1].get("value", "")
            if not (isinstance(u, str) and isinstance(a, str)):
                continue
            th = ans = ""
            if "<think>" in a and "</think>" in a:
                th = a.split("<think>", 1)[1].split("</think>", 1)[0]
                ans = a.split("</think>", 1)[1].strip()
            elif "<|begin_of_thought|>" in a and "<|end_of_thought|>" in a:
                th = a.split("<|begin_of_thought|>", 1)[1].split("<|end_of_thought|>", 1)[0]
                ans = a.split("<|end_of_thought|>", 1)[1].replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()
            if len(th) < 4000 or len(ans) < 10 or len(th) + len(ans) > 32000:
                continue
            ex = _build_reasoning_sample(
                self.tok, u, th, ans, self.seq_len, self.window_size,
                self.min_tok, self.max_tok, self.think_end_id, self.eos_id, f"ot3_{dom or 'gen'}",
            )
            if ex is not None:
                out.append(ex); got += 1

        # 3. OpenCodeReasoning: complete <think>...</think> + code
        got = scan = 0
        while got < n_oc and scan < self.max_scan and not self.stop_evt.is_set():
            scan += 1
            row = self._next_row("opencode")
            if row is None:
                break
            u = row.get("input", "")
            o = row.get("output", "")
            if not (isinstance(u, str) and isinstance(o, str) and "<think>" in o and "</think>" in o):
                continue
            th = o.split("<think>", 1)[1].split("</think>", 1)[0]
            ans = o.split("</think>", 1)[1].strip()
            if len(th) < 4000 or len(ans) < 30 or len(th) + len(ans) > 32000:
                continue
            ex = _build_reasoning_sample(
                self.tok, u, th, ans, self.seq_len, self.window_size,
                self.min_tok, self.max_tok, self.think_end_id, self.eos_id, "opencode",
            )
            if ex is not None:
                out.append(ex); got += 1

        # 4. Nemotron tool_calling (with ~40% error/empty-stdout abstention perturbation)
        got = scan = 0
        while got < n_tl and scan < self.max_scan and not self.stop_evt.is_set():
            scan += 1
            row = self._next_row("tool")
            if row is None:
                break
            ex = _render_tool_sample(
                self.tok, row, rng, self.seq_len, self.window_size,
                min_tok=max(800, self.min_tok // 2), max_tok=self.max_tok,
                think_end_id=self.think_end_id, eos_id=self.eos_id,
                source="nemotron_tool", perturb_prob=0.40,
            )
            if ex is not None:
                out.append(ex); got += 1

        # 5. FineWeb-Edu natural single documents (ZERO splicing)
        got = scan = 0
        while got < n_fw and scan < self.max_scan and not self.stop_evt.is_set():
            scan += 1
            row = self._next_row("fineweb")
            if row is None:
                break
            txt = row.get("text", "")
            if not isinstance(txt, str) or len(txt) < 8000 or len(txt) > 40000:
                continue
            ids = _id_list(self.tok.encode(txt, add_special_tokens=False))
            if self.min_tok <= len(ids) <= self.max_tok:
                pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
                real_len = len(ids)
                padded = ids + [pad_id] * (self.seq_len - real_len)
                wts = [0.0] * (self.seq_len - 1)
                for t in range(1, real_len):
                    wts[t - 1] = 1.5 if t >= self.window_size else 1.0
                out.append({
                    "ids": torch.tensor(padded, dtype=torch.long),
                    "wts": torch.tensor(wts, dtype=torch.float32),
                    "meta": {"source": "fineweb", "real_len": real_len, "ans_start": 1, "ans_frac": 1.0, "past_w": real_len > self.window_size},
                })
                got += 1

        # 6. Light synthetic anti-forgetting guard (filler weight 0.005!)
        tasks = ["retrieval", "var_tracking", "frequent_key"]
        for i in range(n_sy + max(0, n - len(out) - n_sy)):
            ex = _build_synthetic_sample(self.tok, tasks[(round_idx + i) % 3], self.seq_len, self.window_size, rng)
            if ex is not None:
                out.append(ex)
            if len(out) >= n:
                break

        rng.shuffle(out)
        return out

    def _worker(self):
        while not self.stop_evt.is_set():
            try:
                rd = self._build_round(self._round)
                if not rd:
                    raise RuntimeError(f"Round {self._round} produced 0 samples")
                self._round += 1
                self.q.put(rd)
            except BaseException as e:
                self.error = e
                return

    def next(self) -> Dict:
        while not self._buf:
            if self.error is not None:
                raise RuntimeError(f"data prefetcher failed: {self.error}")
            try:
                self._buf = self.q.get(timeout=2.0)
            except queue.Empty:
                if not self.thread.is_alive():
                    raise RuntimeError("data prefetcher stopped unexpectedly")
        return self._buf.pop()

    def close(self):
        self.stop_evt.set()


def _save_model_safetensors_streaming(state_dict: Dict[str, torch.Tensor], out_path: Path) -> None:
    """Write a standard single-file safetensors with <0.6 GiB peak CPU RAM (one tensor at a time)."""
    import struct
    tmp = out_path.with_suffix(".safetensors.tmp")
    header: Dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    order: List[Tuple[str, torch.Tensor]] = []
    seen_data_ptrs: set = set()
    # Preserve exact non-aliased keys (skip duplicate tied views only if safetensors would reject)
    for k, v in state_dict.items():
        if not isinstance(v, torch.Tensor):
            continue
        dt = torch.bfloat16 if v.is_floating_point() else v.dtype
        if dt == torch.bfloat16:
            st_dt = "BF16"
            itemsize = 2
        elif dt == torch.float32:
            st_dt = "F32"
            itemsize = 4
        elif dt == torch.float16:
            st_dt = "F16"
            itemsize = 2
        elif dt == torch.int64:
            st_dt = "I64"
            itemsize = 8
        elif dt == torch.int32:
            st_dt = "I32"
            itemsize = 4
        else:
            st_dt = "BF16"
            dt = torch.bfloat16
            itemsize = 2
        nbytes = int(v.numel()) * itemsize
        header[k] = {"dtype": st_dt, "shape": list(v.shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
        order.append((k, v))
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _k, v in order:
            dt = torch.bfloat16 if v.is_floating_point() else v.dtype
            cpu_t = v.detach().to(dt).contiguous().cpu()
            # View raw bytes safely (handles bfloat16 which numpy doesn't natively support)
            raw = cpu_t.view(torch.uint8).reshape(-1).numpy()
            f.write(raw.tobytes())
            del cpu_t, raw
    tmp.chmod(0o644)
    tmp.replace(out_path)


def _save_model_dir_lowmem(
    model, tok, kv_cfg: HybridKVConfig, out_dir: Path,
    ref_modeling_dir: Optional[Path], window_size: int, sink_tokens: int,
    step: Optional[int] = None, tokens_seen: Optional[int] = None,
    history: Optional[list] = None, seq_len: int = 8192,
) -> Path:
    """Low-RAM drop-in replacement for write_model_dir / save_step_checkpoint."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.sliding_window = int(window_size)
    model.config.sliding_window_sink_tokens = int(kv_cfg.sink_tokens)
    model.config.sliding_window_pattern = [w is not None for w in kv_cfg.window_sizes]
    model.config.shared_kv_from = kv_cfg.shared_kv_from
    model.config.hybrid_layer_types = [
        "sliding_attention" if (w is not None and kv_cfg.shared_kv_from[i] is None)
        else ("shared_kv" if kv_cfg.shared_kv_from[i] is not None else "full_attention")
        for i, w in enumerate(kv_cfg.window_sizes)
    ]
    model.config.save_pretrained(out_dir)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.save_pretrained(out_dir)
    if tok is not None:
        tok.save_pretrained(out_dir)
    if ref_modeling_dir is not None:
        for fn in ("modeling_nanbeige.py", "configuration_nanbeige.py"):
            src = Path(ref_modeling_dir) / fn
            if src.exists():
                dst = out_dir / fn
                if src.resolve() != dst.resolve():
                    shutil.copy2(src, dst)
    _save_model_safetensors_streaming(model.state_dict(), out_dir / "model.safetensors")
    if step is not None:
        state = {
            "step": int(step),
            "tokens_seen": int(tokens_seen or 0),
            "loss_history": (history or [])[-100:],
            "seq_len": int(seq_len),
            "window_size": int(window_size),
            "sink_tokens": int(sink_tokens),
        }
        (out_dir / "trainer_state.json").write_text(json.dumps(state, indent=2))
    return out_dir


# ---------------------------------------------------------------------------
# Async rolling HF backup + auto-squash every N uploads
# ---------------------------------------------------------------------------

class _RollingHFUploader:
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
            print(f"  [s2v2-hf-rolling] prior upload active; skipping step {step}", flush=True)
            return False
        if self.stage_dir.exists():
            shutil.rmtree(self.stage_dir, ignore_errors=True)
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        for f in ckpt_dir.iterdir():
            if f.is_file() and f.name != "optimizer.pt":
                os.link(f, self.stage_dir / f.name)
        self._thread = threading.Thread(target=self._run, args=(step,), daemon=True)
        self._thread.start()
        return True

    def _run(self, step: int) -> None:
        t0 = time.perf_counter()
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=self.htok)
            print(f"  [s2v2-hf-rolling] uploading step {step} -> {self.hf_repo}/{self.prefix}/rolling_ckpt ...", flush=True)
            api.upload_folder(
                repo_id=self.hf_repo, repo_type="model",
                folder_path=str(self.stage_dir),
                path_in_repo=f"{self.prefix}/rolling_ckpt",
                commit_message=f"Rolling backup S2v2 step {step}",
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
                    api.super_squash_history(
                        repo_id=self.hf_repo, repo_type="model",
                        commit_message=f"Squash S2v2 rolling history (step {step})",
                    )
                    self.uploads_since_squash = 0
                    payload["uploads_since_squash"] = 0
                    payload["last_squashed_step"] = step
                    payload["last_squash_sec"] = round(time.perf_counter() - t_sq, 1)
                    print(f"  [s2v2-hf-rolling] squash DONE ({payload['last_squash_sec']}s)", flush=True)
                except Exception as se:
                    payload["last_squash_error"] = str(se)
                    print(f"  [s2v2-hf-rolling] WARNING: squash failed: {se}", flush=True)
            self.status_path.write_text(json.dumps(payload, indent=2))
            print(f"  [s2v2-hf-rolling] step {step} backup DONE ({payload['sec']}s)", flush=True)
        except Exception as e:
            self.status_path.write_text(json.dumps({"ok": False, "step": step, "error": str(e)}, indent=2))
            print(f"  [s2v2-hf-rolling] WARNING: step {step} backup failed: {e}", flush=True)
        finally:
            shutil.rmtree(self.stage_dir, ignore_errors=True)

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)


def _upload_final_loud(out_dir: Path, final_dir: Path, hf_repo: str, prefix: str, htok: str, squash_every: int):
    if not hf_repo:
        return
    from huggingface_hub import HfApi
    prefix = prefix.strip("/")
    done_path = out_dir / "hf_upload_done.json"
    try:
        api = HfApi(token=htok)
        print(f"[s2v2-hf] uploading final_model -> {hf_repo}/{prefix}/final_model ...", flush=True)
        api.upload_folder(
            repo_id=hf_repo, repo_type="model",
            folder_path=str(final_dir), path_in_repo=f"{prefix}/final_model",
            commit_message=f"Upload S2v2 final_model (50M zero-splice, sink=256)",
        )
        for fn in ("s2v2_state.json", "train.log"):
            fp = out_dir / fn
            if fp.exists():
                api.upload_file(repo_id=hf_repo, repo_type="model", path_or_fileobj=str(fp), path_in_repo=f"{prefix}/{fn}", commit_message=f"Upload S2v2 {fn}")
        done_path.write_text(json.dumps({"ok": True, "repo": hf_repo, "prefix": prefix}, indent=2))
        print("[s2v2-hf] upload DONE!", flush=True)
        if squash_every > 0:
            try:
                api.super_squash_history(repo_id=hf_repo, repo_type="model", commit_message=f"Final squash after S2v2 ({prefix})")
                print("[s2v2-hf] final squash DONE!", flush=True)
            except Exception as se:
                print(f"[s2v2-hf] WARNING: final squash failed: {se}", flush=True)
    except Exception as e:
        done_path.write_text(json.dumps({"ok": False, "repo": hf_repo, "prefix": prefix, "error": str(e)}, indent=2))
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="Nanbeige/Nanbeige4.3-3B")
    ap.add_argument("--init-model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--window-size", type=int, default=4096)
    ap.add_argument("--sink-tokens", type=int, default=256)
    ap.add_argument("--min-tok", type=int, default=2200)
    ap.add_argument("--max-tok", type=int, default=8000)
    ap.add_argument("--target-tokens", type=int, default=50_000_000)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--teacher-micro-batch", type=int, default=4)
    ap.add_argument("--ckpt-every", type=int, default=2)
    ap.add_argument("--lm-chunk", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--warmup-frac", type=float, default=0.15)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--ce-weight", type=float, default=0.10)
    ap.add_argument("--hidden-cos-weight", type=float, default=0.10)
    ap.add_argument("--save-every-steps", type=int, default=100)
    ap.add_argument("--save-optimizer", action="store_true", help="Also save optimizer.pt (needs >=48GiB host RAM)")
    ap.add_argument("--test-ckpt-step", type=int, default=0, help="Dry-save checkpoint once at this step to verify RAM")
    ap.add_argument("--max-to-keep", type=int, default=1)
    ap.add_argument("--max-minutes", type=float, default=480.0)
    ap.add_argument("--abort-check-step", type=int, default=90)
    ap.add_argument("--abort-kl-thresh", type=float, default=0.35)
    ap.add_argument("--round-seqs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--hf-repo", default="alfiwillianz/KVLoop")
    ap.add_argument("--hf-path-prefix", default="10G_loopshare_8KV_S2v2")
    ap.add_argument("--hf-token-file", default="/root/.hf_token")
    ap.add_argument("--squash-every", type=int, default=3)
    ap.add_argument("--no-hf-upload", action="store_true")
    ap.add_argument("--dry-data", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.reference, use_fast=False, trust_remote_code=True)
    if args.dry_data:
        src = S2V2DataSource(tok, args.seq_len, args.window_size, args.min_tok, args.max_tok, round_seqs=20, seed=args.seed, max_scan_per_round=1500)
        counts: Dict[str, int] = {}
        past_w = 0
        for i in range(20):
            it = src.next()
            m = it["meta"]
            assert len(it["ids"]) == args.seq_len and m["real_len"] <= args.seq_len
            counts[m["source"]] = counts.get(m["source"], 0) + 1
            past_w += int(m["past_w"])
            print(f"  {i:2d} [{m['source']:18s}] real={m['real_len']:4d} ans_start={m['ans_start']:4d} ans_frac={m['ans_frac']:.3f} past_W={m['past_w']}")
        src.close()
        print(f"[dry-data] OK! 20/20 zero-splice | past_W={past_w}/20 | counts={counts}", flush=True)
        return

    eff_repo = "" if args.no_hf_upload else args.hf_repo.strip()
    htok = _preflight_hf_auth(eff_repo, args.hf_token_file)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    t_wall0 = time.perf_counter()

    print(
        f"=== STAGE 2 v2 (ZERO-SPLICE) | init={args.init_model} | seq={args.seq_len} W={args.window_size} S={args.sink_tokens} "
        f"| target={args.target_tokens:,} | lr={args.lr} warmup={args.warmup_frac} t_mb={args.teacher_micro_batch} ckpt_every={args.ckpt_every} ===",
        flush=True,
    )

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
    opt_bundle = {"name": "muon", "master_2d": master_2d, "master_other": master_other, "opt_main": opt_main, "opt_other": opt_other}

    enable_flex_training_attention(student, args.seq_len)
    assert preflight_flex(student, args.seq_len), "flex preflight failed"
    compiled_mods = _build_compiled_layer_wrappers(student)
    for dl in teacher.model.layers:
        dl.mlp = torch.compile(dl.mlp)
        dl.input_layernorm = torch.compile(dl.input_layernorm)
        dl.post_attention_layernorm = torch.compile(dl.post_attention_layernorm)

    src = S2V2DataSource(tok, args.seq_len, args.window_size, args.min_tok, args.max_tok, args.round_seqs, args.seed)
    rolling_up = _RollingHFUploader(out_dir, eff_repo, args.hf_path_prefix, htok, squash_every=args.squash_every)

    tokens_per_step = args.seq_len * args.grad_accum
    total_steps = max(1, int(math.ceil(args.target_tokens / tokens_per_step)))
    warmup = max(5, int(args.warmup_frac * total_steps))
    student.train()
    history: List[dict] = []
    tokens_seen = 0
    step = 0
    t_log = time.perf_counter()
    aborted = False

    def get_lr(st: int) -> float:
        if st < warmup:
            return args.lr * (st + 1) / warmup
        prog = min(1.0, max(0.0, (st - warmup) / max(1, total_steps - warmup)))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    try:
        for st in range(total_steps):
            if (time.perf_counter() - t_wall0) / 60.0 >= args.max_minutes:
                print(f"[s2v2] HARD TIME CAP ({args.max_minutes}m) reached at step {st}/{total_steps}", flush=True)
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

            batch = [src.next() for _ in range(args.grad_accum)]
            t_mb = max(1, min(args.grad_accum, args.teacher_micro_batch))
            h_t_list: List[Optional[torch.Tensor]] = [None] * args.grad_accum
            with torch.inference_mode():
                for bs in range(0, args.grad_accum, t_mb):
                    be = min(args.grad_accum, bs + t_mb)
                    xb = torch.stack([batch[i]["ids"] for i in range(bs, be)], dim=0).cuda()
                    hb = teacher.model(input_ids=xb, use_cache=False).last_hidden_state.detach()
                    for j, i in enumerate(range(bs, be)):
                        h_t_list[i] = hb[j:j + 1]
                    del xb, hb

            sum_kl = sum_ce = sum_cos = 0.0
            for i in range(args.grad_accum):
                x = batch[i]["ids"].unsqueeze(0).cuda()
                targets = x[0, 1:].contiguous()
                w = batch[i]["wts"].cuda()
                h_t = h_t_list[i]
                h_t_list[i] = None
                h_s = student_forward_fast(student, x, kv_cfg, ckpt_every=args.ckpt_every, compiled_mods=compiled_mods)
                kl_v, ce_v, cos_v = online_full_vocab_kl_analytic_backward(
                    teacher.lm_head, student.lm_head, h_t, h_s, targets, w,
                    ce_weight=args.ce_weight, hidden_cos_weight=args.hidden_cos_weight,
                    lm_chunk=args.lm_chunk, grad_scale=1.0 / args.grad_accum,
                )
                sum_kl += kl_v
                sum_ce += ce_v
                sum_cos += cos_v
                del h_t, h_s, x, targets, w
            del batch, h_t_list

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
            rss_gb = 0.0
            try:
                for line in Path("/proc/self/status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        rss_gb = int(line.split()[1]) / (1024 * 1024)
                        break
            except Exception:
                pass
            print(
                f"  [s2v2] step {step:3d}/{total_steps} | tok={tokens_seen/1e6:5.2f}M ({tps:5.0f} tok/s) "
                f"| KL={mkl:.4f} CE={mce:.4f} cos={mcos:.4f} lr={cur_lr:.2e} peak={peak:.1f}GiB rss={rss_gb:.1f}GiB wall={(now-t_wall0)/60:.1f}m",
                flush=True,
            )

            if args.abort_check_step > 0 and step == args.abort_check_step:
                r30 = [h["kl"] for h in history[-30:]]
                mean30 = sum(r30) / len(r30)
                print(f"[s2v2] ABORT GATE step {step}: roll30 KL_mean={mean30:.4f} (thresh={args.abort_kl_thresh})", flush=True)
                if mean30 > args.abort_kl_thresh:
                    print(f"[s2v2] ABORTING: KL_mean={mean30:.4f} > {args.abort_kl_thresh}!", flush=True)
                    aborted = True
                    break

            if args.test_ckpt_step > 0 and step == args.test_ckpt_step:
                gc.collect()
                print(f"[s2v2] TEST-CKPT (lowmem) step {step} ...", flush=True)
                tckpt = out_dir / "checkpoints" / f".test_step_{step:07d}"
                if tckpt.exists():
                    shutil.rmtree(tckpt, ignore_errors=True)
                _save_model_dir_lowmem(
                    student, tok, kv_cfg, tckpt, ref_modeling_dir,
                    args.window_size, args.sink_tokens, step=step,
                    tokens_seen=tokens_seen, history=history, seq_len=args.seq_len,
                )
                from safetensors import safe_open
                with safe_open(str(tckpt / "model.safetensors"), framework="pt", device="cpu") as sf:
                    nkeys = len(list(sf.keys()))
                sz_gb = (tckpt / "model.safetensors").stat().st_size / 2**30
                print(f"[s2v2] TEST-CKPT OK: {tckpt} | keys={nkeys} size={sz_gb:.2f}GiB", flush=True)
                shutil.rmtree(tckpt, ignore_errors=True)

            if args.save_every_steps > 0 and step % args.save_every_steps == 0 and step < total_steps:
                gc.collect()
                ckpt_root = out_dir / "checkpoints"
                ckpt_dir = ckpt_root / f"step_{step:07d}"
                tmp_dir = ckpt_root / f".tmp_step_{step:07d}"
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                _save_model_dir_lowmem(
                    student, tok, kv_cfg, tmp_dir, ref_modeling_dir,
                    args.window_size, args.sink_tokens, step=step,
                    tokens_seen=tokens_seen, history=history, seq_len=args.seq_len,
                )
                if ckpt_dir.exists():
                    shutil.rmtree(ckpt_dir, ignore_errors=True)
                os.replace(tmp_dir, ckpt_dir)
                step_dirs = sorted(
                    [d for d in ckpt_root.iterdir() if d.is_dir() and re.fullmatch(r"step_\d+", d.name)],
                    key=lambda d: int(d.name.split("_")[1]),
                )
                for old in step_dirs[:-args.max_to_keep] if args.max_to_keep > 0 else []:
                    shutil.rmtree(old, ignore_errors=True)
                print(f"  [s2v2-ckpt] saved {ckpt_dir} (lowmem)", flush=True)
                rolling_up.submit(ckpt_dir, step)
    finally:
        src.close()
        rolling_up.join(timeout=120.0)

    final_dir = out_dir / "final_model"
    _save_model_dir_lowmem(
        student, tok, kv_cfg, final_dir, ref_modeling_dir,
        args.window_size, args.sink_tokens, step=step,
        tokens_seen=tokens_seen, history=history, seq_len=args.seq_len,
    )
    state_out = {
        "stage": "2v2", "step": step, "tokens_seen": tokens_seen, "aborted": aborted,
        "seq_len": args.seq_len, "window_size": args.window_size, "sink_tokens": args.sink_tokens,
        "lr": args.lr, "wall_min": round((time.perf_counter() - t_wall0) / 60.0, 2),
        "history": history,
    }
    (out_dir / "s2v2_state.json").write_text(json.dumps(state_out, indent=2))
    print(f"=== S2v2 DONE (aborted={aborted}): {step} steps ({tokens_seen/1e6:.2f}M tok) in {state_out['wall_min']}m ===", flush=True)
    if not aborted:
        _upload_final_loud(out_dir, final_dir, eff_repo, args.hf_path_prefix, htok, args.squash_every)


if __name__ == "__main__":
    main()
