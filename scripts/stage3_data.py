#!/usr/bin/env python3
"""Stage 3 data builders: prompt stream, replay stream, and MMLU MC prompts.

Implements STAGE3_PLAN.md section 3 ("Data mix") and checklist item 6:
  * prompt stream (60% OpenR1-Math-220k train, 25% OpenThoughts3 science/STEM,
    10% OpenCodeReasoning, 5% Nemotron tool-calling), prompts capped at 512
    tokens, preferring 200+ token prompts so the model sees > sink=256;
  * offline replay stream (curated closed long-CoT 8K-16K tokens, verified
    where available + 10% synthetic retrieval/var-tracking/frequent-key +
    5% tool-call/abstention);
  * MMLU STEM train-subset MC items with choices stored separately so GRPO can
    shuffle choices per rollout;
  * bounded stream scans (`--max-scanned`) with loud warnings and synthetic
    backfill so a slow/flaky HF stream can never stall a paid A100 run.

Only ``scripts/stage3_data.py --dry-data`` is needed before renting; it does
not require a GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import random
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stage2_v2 import (  # noqa: E402
    _build_reasoning_sample,
    _build_synthetic_sample,
    _get_special_token_id,
    _id_list,
    _render_tool_sample,
)

try:
    from distill_research_v2 import TOPICS  # type: ignore
except Exception:  # pragma: no cover - fallback for odd imports
    TOPICS = [
        "Distributed consensus nodes exchange heartbeat messages across racks.",
        "Oceanographic buoys record salinity gradients and surface wind vectors.",
        "Industrial robotics cells combine vision pose estimation and torque control.",
        "Historical archivists digitized municipal zoning ledgers.",
        "Semiconductor metrology teams measure thin-film thickness uniformity.",
    ]

_ZW_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff]")

MATH_PROMPT_TEMPLATES = [
    "Find the number of positive integers n <= {n} such that n^2 + {a}n + {b} is divisible by {k}. Explain your reasoning and put the final integer in \\boxed{{}}.",
    "Let f(x) = x^3 - {a}x^2 + {b}x - {k}. Compute the sum of the real roots of f(x). Put your final answer inside \\boxed{{}}.",
    "A bag contains {a} red and {b} blue balls. Two balls are drawn without replacement. What is the probability both are red? Express your answer as a reduced fraction inside \\boxed{{}}.",
    "Compute the remainder when {a}^{{{k}}} is divided by {n}. Show your steps and put the final integer in \\boxed{{}}.",
    "Solve for x: {a}x + {b} = {k}x - {n}. Give the value of x in \\boxed{{}}.",
    "Find the sum of the first {n} positive integers congruent to {a} modulo {k}. Put the final integer in \\boxed{{}}.",
]


def _chat_ids(tok, text: str) -> List[int]:
    return _id_list(tok.apply_chat_template(
        [{"role": "user", "content": text}],
        add_generation_prompt=True, enable_thinking=True, tokenize=True,
    ))


def _special_ids(tok) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for k, v in tok.get_vocab().items():
        kk = _ZW_RE.sub("", k)
        if "think" in kk and kk.startswith("<") and kk.startswith("</"):
            out.setdefault("think_end", int(v))
        elif "im_end" in kk:
            out.setdefault("im_end", int(v))
    if tok.eos_token_id is not None:
        out["eos"] = int(tok.eos_token_id)
    if "think_end" not in out:
        raise ValueError("could not resolve close-think special token")
    return out


def _synthetic_prompt_text(tok, rng: random.Random, prompt_min: int, prompt_max: int) -> str:
    """Build a 200-512 token synthetic math/STEM prompt (synthetic backfill)."""
    q = rng.choice(MATH_PROMPT_TEMPLATES).format(
        n=rng.randint(120, 900), a=rng.randint(2, 19), b=rng.randint(3, 29),
        k=rng.randint(3, 17),
    )
    body = q
    # Add deterministic context filler if the question is short (keeps prompt > sink).
    target_chars = max(1200, prompt_min * 5)
    while len(body) < target_chars:
        body = body + "\n\nContext: " + " ".join(rng.choice(TOPICS) for _ in range(2))
    ids = _chat_ids(tok, body)
    # Grow with more filler until we actually reach prompt_min tokens (or hit the cap).
    while len(ids) < prompt_min and len(body) < 12000:
        body = body + "\n\nContext: " + " ".join(rng.choice(TOPICS) for _ in range(4))
        ids = _chat_ids(tok, body)
    # Trim on the text side if over cap; this preserves a valid question at the front.
    while len(ids) > prompt_max and len(body) > 200:
        body = body[: max(200, int(len(body) * 0.9))]
        ids = _chat_ids(tok, body)
    if len(ids) > prompt_max:
        ids = ids[:prompt_max]
    return body if len(ids) >= max(8, min(prompt_min, prompt_max) // 2) else q


class _DuckDBShuffledShardIter:
    """Memory-lean, shard-shuffled HF Parquet iterator backed by DuckDB.

    Shuffles the list of Parquet shards deterministically, queries ONE shard at
    a time with column pruning + SQL predicate pushdown (e.g. OpenThoughts3
    science/math filtering) and ``ORDER BY random() LIMIT N``, avoiding HF
    ``datasets`` multi-shard InterleavedShardsExamplesIterable RAM blowups.
    """

    _SHARD_CACHE: Dict[Tuple[str, str], List[str]] = {}
    _CACHE_LOCK = threading.Lock()

    _SPECS: Dict[str, Dict[str, Any]] = {
        "openr1": {
            "repo": "open-r1/OpenR1-Math-220k",
            "prefix": "data/",
            "prompt_cols": ["problem"],
            "replay_cols": ["problem", "generations", "correctness_math_verify"],
            "prompt_where": "",
            "replay_where": "WHERE correctness_count > 0",
        },
        "ot3": {
            "repo": "open-thoughts/OpenThoughts3-1.2M",
            "prefix": "data/",
            "prompt_cols": ["domain", "conversations"],
            "replay_cols": ["domain", "conversations"],
            "prompt_where": "WHERE lower(domain) IN ('science', 'math', 'stem', 'physics', 'chemistry', 'biology')",
            "replay_where": "WHERE lower(domain) IN ('science', 'math', 'stem', 'physics', 'chemistry', 'biology')",
        },
        "opencode": {
            "repo": "nvidia/OpenCodeReasoning",
            "prefix": "split_0/",
            "prompt_cols": ["input"],
            "replay_cols": ["input", "output"],
            "prompt_where": "",
            "replay_where": "",
        },
        "tool": {
            "repo": "nvidia/Nemotron-Post-Training-Dataset-v1",
            "prefix": "data/tool-",
            "prompt_cols": ["messages", "metadata"],
            "replay_cols": ["messages", "metadata"],
            "prompt_where": "",
            "replay_where": "",
        },
    }

    def __init__(self, name: str, mode: str, seed: int, rows_per_shard: int = 400):
        import duckdb
        from huggingface_hub import HfApi

        spec = self._SPECS[name]
        self.name = name
        self.mode = mode
        self.repo = spec["repo"]
        self.prefix = spec["prefix"]
        self.cols = spec["prompt_cols"] if mode == "prompt" else spec["replay_cols"]
        self.where = spec["prompt_where"] if mode == "prompt" else spec["replay_where"]
        self.rows_per_shard = int(rows_per_shard)
        self.rng = random.Random(int(seed))
        self._epoch = 0

        tok = os.environ.get("HF_TOKEN", "").strip()
        if not tok and Path("/root/.hf_token").exists():
            tok = Path("/root/.hf_token").read_text().strip()
        self.con = duckdb.connect()
        if tok:
            safe_tok = tok.replace("'", "''")
            self.con.execute(f"CREATE SECRET hf (TYPE huggingface, TOKEN '{safe_tok}');")

        cache_key = (self.repo, self.prefix)
        with self._CACHE_LOCK:
            shards = self._SHARD_CACHE.get(cache_key)
            if shards is None:
                api = HfApi(token=tok or None)
                all_f = [f for f in api.list_repo_files(self.repo, repo_type="dataset") if f.endswith(".parquet")]
                shards = [f for f in all_f if f.startswith(self.prefix)] or all_f
                self._SHARD_CACHE[cache_key] = shards
        if not shards:
            raise RuntimeError(f"no parquet shards found for {self.repo} ({self.prefix})")
        self._all_shards = list(shards)
        self._shard_queue: List[str] = []
        self._buf: List[Dict[str, Any]] = []
        self._buf_idx = 0

    def _refill_shards(self) -> None:
        self._epoch += 1
        q = list(self._all_shards)
        self.rng.shuffle(q)
        self._shard_queue = q

    def _load_next_shard(self) -> bool:
        col_sql = ", ".join(self.cols)
        attempts = 0
        max_attempts = min(len(self._all_shards) * 2, 40)
        while attempts < max_attempts:
            if not self._shard_queue:
                self._refill_shards()
            shard = self._shard_queue.pop()
            attempts += 1
            url = f"hf://datasets/{self.repo}/{shard}"
            try:
                seed_f = (self.rng.randint(1, 999999) / 1000000.0)
                self.con.execute(f"SELECT setseed({seed_f});")
                q = (
                    f"SELECT {col_sql} FROM read_parquet('{url}') {self.where} "
                    f"ORDER BY random() LIMIT {self.rows_per_shard}"
                )
                rows = self.con.execute(q).fetchall()
                if not rows:
                    continue
                self._buf = [dict(zip(self.cols, r)) for r in rows]
                self._buf_idx = 0
                return True
            except Exception as e:  # noqa: BLE001
                print(f"[s3-duckdb] {self.name}/{self.mode} shard {shard} failed ({e}); skipping", flush=True)
        return False

    def __iter__(self):
        return self

    def __next__(self) -> Dict[str, Any]:
        if self._buf_idx >= len(self._buf):
            if not self._load_next_shard():
                raise StopIteration
        row = self._buf[self._buf_idx]
        self._buf_idx += 1
        return row


# ---------------------------------------------------------------------------
# On-policy prompt stream (problem text only; never GPQA Diamond / AIME 2026)
# ---------------------------------------------------------------------------

class Stage3PromptSource:
    MIX: List[Tuple[str, float]] = [
        ("openr1", 0.60), ("ot3", 0.25), ("opencode", 0.10), ("tool", 0.05),
    ]

    _DATASET_SPECS: Dict[str, List[Tuple[Tuple[str, ...], Dict[str, Any]]]] = {
        "openr1": [
            (("open-r1/OpenR1-Math-220k",), {"config_name": "default", "split": "train"}),
            (("open-r1/OpenR1-Math-220k",), {"split": "train"}),
        ],
        "ot3": [
            (("open-thoughts/OpenThoughts3-1.2M",), {"split": "train"}),
        ],
        "opencode": [
            (("nvidia/OpenCodeReasoning",), {"config_name": "split_0", "split": "split_0"}),
            (("nvidia/OpenCodeReasoning",), {"config_name": "split_1", "split": "split_1"}),
        ],
        "tool": [
            (("nvidia/Nemotron-Post-Training-Dataset-v1",), {"split": "tool_calling"}),
            (("nvidia/Nemotron-Post-Training-Dataset-v1",), {"split": "train"}),
        ],
    }

    def __init__(
        self,
        tok,
        prompt_max: int = 512,
        prompt_min: int = 200,
        seed: int = 2026,
        max_scanned: int = 2000,
        synthetic_only: bool = False,
    ):
        self.tok = tok
        self.prompt_max = int(prompt_max)
        self.prompt_min = int(prompt_min)
        self.seed = int(seed)
        self.rng = random.Random(seed + 991)
        self.max_scanned = int(max_scanned)
        self.synthetic_only = bool(synthetic_only)
        self._iters: Dict[str, Any] = {}
        self._failed: set = set()
        self._err_counts: Dict[str, int] = {}
        self.scanned: Dict[str, int] = {}
        self.counts: Dict[str, int] = {}
        self.long_prompts = 0
        self.total_prompts = 0
        self.synthetic_fallback = 0

    def _load_iter(self, name: str):
        # Prefer DuckDB single-shard shuffled Parquet reader (fast, <100MB RAM, SQL domain filter).
        if name in _DuckDBShuffledShardIter._SPECS:
            try:
                shuf_seed = self.seed + 313 + self._err_counts.get(name, 0) * 997
                it = _DuckDBShuffledShardIter(name, mode="prompt", seed=shuf_seed, rows_per_shard=600)
                first = next(it)
                print(f"[s3-data] {name}: DuckDB shuffled parquet active ({len(it._all_shards)} shards)", flush=True)
                return _PrefixedIter(first, it)
            except Exception as de:  # noqa: BLE001
                print(f"[s3-data] DuckDB reader for {name} unavailable ({de}); falling back to datasets", flush=True)

        from datasets import load_dataset
        last_err: Optional[BaseException] = None
        for args, kwargs in self._DATASET_SPECS[name]:
            try:
                kw = dict(kwargs)
                config_name = kw.pop("config_name", None)
                if config_name is not None:
                    ds = load_dataset(args[0], config_name, streaming=True, **kw)
                else:
                    ds = load_dataset(args[0], streaming=True, **kw)
                it = iter(ds)
                # Touch one element now so auth/network errors fail here, not later.
                first = next(it)
                return _PrefixedIter(first, it)
            except Exception as e:  # noqa: BLE001
                last_err = e
                print(f"[s3-data] dataset {name} spec {args}/{kwargs} failed: {e}", flush=True)
        print(f"[s3-data] WARNING: dataset {name} unavailable ({last_err}); using synthetic backfill", flush=True)
        return None

    def _get_iter(self, name: str):
        if name in self._failed:
            return None
        if name not in self._iters:
            it = self._load_iter(name)
            if it is None:
                self._failed.add(name)
                return None
            self._iters[name] = it
        return self._iters[name]

    def _next_row(self, name: str) -> Optional[Dict]:
        it = self._get_iter(name)
        if it is None:
            return None
        try:
            return next(it)
        except StopIteration:
            self._iters.pop(name, None)
            self._err_counts[name] = self._err_counts.get(name, 0) + 1
            return None
        except Exception as e:  # noqa: BLE001
            self._iters.pop(name, None)
            errs = self._err_counts.get(name, 0) + 1
            self._err_counts[name] = errs
            if errs >= 5:
                print(f"[s3-data] warning: stream {name} error #{errs} ({e}); disabling source", flush=True)
                self._failed.add(name)
            else:
                print(f"[s3-data] warning: stream {name} transient error #{errs} ({e}); will reconnect", flush=True)
            return None

    def _render_row(self, name: str, row: Dict) -> Optional[List[int]]:
        try:
            if name == "openr1":
                text = row.get("problem", "")
                if not isinstance(text, str) or not text.strip():
                    return None
                return _chat_ids(self.tok, text)
            if name == "ot3":
                convs = row.get("conversations") or []
                if len(convs) < 2:
                    return None
                dom = str(row.get("domain", "")).lower()
                if dom and dom not in ("science", "math", "stem", "physics", "chemistry", "biology"):
                    return None
                text = convs[0].get("value", "")
                if not isinstance(text, str) or not text.strip():
                    return None
                return _chat_ids(self.tok, text)
            if name == "opencode":
                text = row.get("input", row.get("problem", row.get("question", "")))
                if not isinstance(text, str) or not text.strip():
                    return None
                return _chat_ids(self.tok, text)
            if name == "tool":
                msgs = row.get("messages") or []
                if not isinstance(msgs, list):
                    return None
                clean = []
                last_user = -1
                for m in msgs:
                    if not isinstance(m, dict):
                        continue
                    role = m.get("role", "")
                    if role not in ("system", "user", "assistant", "tool"):
                        continue
                    clean.append({"role": role, "content": m.get("content") or ""})
                    if role == "user":
                        last_user = len(clean) - 1
                if last_user < 0:
                    return None
                clean = clean[: last_user + 1]
                tools = row.get("tools")
                meta = row.get("metadata")
                if isinstance(meta, str):
                    try:
                        meta = json.loads(meta)
                    except Exception:
                        meta = None
                if tools is None and isinstance(meta, dict):
                    tools = meta.get("tools")
                if isinstance(tools, str):
                    try:
                        tools = json.loads(tools)
                    except Exception:
                        tools = None
                rendered = self.tok.apply_chat_template(
                    clean, tools=tools if isinstance(tools, list) else None,
                    tokenize=True, add_generation_prompt=True, enable_thinking=True,
                )
                return _id_list(rendered)
        except Exception:
            return None
        return None

    def _synthetic_prompt(self) -> Dict:
        text = _synthetic_prompt_text(self.tok, self.rng, self.prompt_min, self.prompt_max)
        ids = _chat_ids(self.tok, text)
        if len(ids) > self.prompt_max:
            ids = ids[: self.prompt_max]
        self.synthetic_fallback += 1
        return self._record("synthetic", ids, text=text)

    def next_prompt(self, max_scan: int = 80, prefer_long: bool = True) -> Dict:
        if self.synthetic_only:
            return self._synthetic_prompt()
        names = [n for n, _ in self.MIX]
        weights = [w for _, w in self.MIX]
        first = self.rng.choices(names, weights=weights, k=1)[0]
        order = [first] + [n for n in names if n != first]
        # If every non-failed source hit max_scanned, clear scan counters so we
        # keep serving real prompts instead of starving earlier sources (e.g. openr1).
        active = [n for n in names if n not in self._failed]
        if active and self.max_scanned > 0 and all(self.scanned.get(n, 0) >= self.max_scanned for n in active):
            self.scanned.clear()
            print("[s3-data] info: all prompt sources hit max_scanned; resetting counters to stay balanced", flush=True)
        for name in order:
            if self.max_scanned > 0 and self.scanned.get(name, 0) >= self.max_scanned:
                continue
            fallback: Optional[Tuple[List[int], str]] = None
            for _ in range(max_scan):
                row = self._next_row(name)
                if row is None:
                    break
                self.scanned[name] = self.scanned.get(name, 0) + 1
                if self.max_scanned > 0 and self.scanned[name] > self.max_scanned:
                    break
                ids = self._render_row(name, row)
                if not ids:
                    continue
                if len(ids) > self.prompt_max:
                    continue
                if len(ids) >= self.prompt_min:
                    return self._record(name, ids)
                if fallback is None:
                    text = row.get("problem", row.get("input", "")) if isinstance(row, dict) else ""
                    fallback = (ids, str(text)[:512])
                if not prefer_long:
                    break
            if fallback is not None:
                return self._record(name, fallback[0], text=fallback[1])
        # Bounded scans / unavailable streams: synthetic backfill (loud).
        if self.total_prompts == 0 or self.synthetic_fallback % 25 == 0:
            print(
                f"[s3-data] WARNING: prompt sources exhausted/scanned={self.scanned}; "
                f"synthetic backfill count={self.synthetic_fallback}",
                flush=True,
            )
        return self._synthetic_prompt()

    def _record(self, name: str, ids: List[int], text: str = "") -> Dict:
        self.counts[name] = self.counts.get(name, 0) + 1
        self.total_prompts += 1
        is_long = len(ids) >= self.prompt_min
        if is_long:
            self.long_prompts += 1
        return {
            "ids": ids,
            "source": name,
            "prompt_tokens": len(ids),
            "long_prompt": is_long,
            "text": text,
        }


class _PrefixedIter:
    """Iterable wrapper that yields one pre-fetched row before the remaining iterator."""

    def __init__(self, first, rest):
        self.first = first
        self.rest = rest
        self.done_first = False

    def __iter__(self):
        return self

    def __next__(self):
        if not self.done_first:
            self.done_first = True
            return self.first
        return next(self.rest)


# ---------------------------------------------------------------------------
# Offline replay source (closed long-CoT 8K-16K, synthetic, tool/abstention)
# ---------------------------------------------------------------------------

class Stage3ReplaySource:
    MIX: List[Tuple[str, float]] = [
        ("openr1", 0.40), ("ot3", 0.25), ("opencode", 0.20),
        ("synthetic", 0.10), ("tool", 0.05),
    ]

    _DATASET_SPECS = Stage3PromptSource._DATASET_SPECS

    def __init__(
        self,
        tok,
        seq_len: int = 16384,
        window_size: int = 4096,
        min_tok: int = 8192,
        max_tok: int = 16000,
        seed: int = 2026,
        max_scanned: int = 2000,
        synthetic_only: bool = False,
        prefetch_batches: int = 2,
        prefetch_seqs: int = 4,
    ):
        self.tok = tok
        self.seq_len = int(seq_len)
        self.window_size = int(window_size)
        self.min_tok = int(min_tok)
        self.max_tok = int(max_tok)
        self.seed = int(seed)
        self.max_scanned = int(max_scanned)
        self.synthetic_only = bool(synthetic_only)
        self.prefetch_seqs = int(prefetch_seqs)
        _sp = _special_ids(tok)
        self.think_end_id = int(_sp["think_end"])
        self.eos_id = int(_sp.get("eos", _sp.get("im_end", -1)))
        self.rng = random.Random(seed + 1777)
        self._iters: Dict[str, Any] = {}
        self._failed: set = set()
        self._err_counts: Dict[str, int] = {}
        self.scanned: Dict[str, int] = {}
        self.counts: Dict[str, int] = {}
        self.q: queue.Queue = queue.Queue(maxsize=max(1, int(prefetch_batches)))
        self.stop_evt = threading.Event()
        self.error: Optional[BaseException] = None
        self._batch_idx = 0
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _next_row(self, name: str) -> Optional[Dict]:
        if name in self._failed:
            return None
        if name not in self._iters:
            if name in _DuckDBShuffledShardIter._SPECS:
                try:
                    shuf_seed = self.seed + 7919 + self._err_counts.get(name, 0) * 997
                    it = _DuckDBShuffledShardIter(name, mode="replay", seed=shuf_seed, rows_per_shard=200)
                    first = next(it)
                    print(f"[s3-replay] {name}: DuckDB shuffled parquet active ({len(it._all_shards)} shards)", flush=True)
                    self._iters[name] = _PrefixedIter(first, it)
                except Exception as de:  # noqa: BLE001
                    print(f"[s3-replay] DuckDB reader for {name} unavailable ({de}); falling back to datasets", flush=True)
            if name not in self._iters:
                from datasets import load_dataset
                last_err: Optional[BaseException] = None
                for args, kwargs in self._DATASET_SPECS[name]:
                    try:
                        kw = dict(kwargs)
                        cfg_name = kw.pop("config_name", None)
                        if cfg_name is not None:
                            ds = load_dataset(args[0], cfg_name, streaming=True, **kw)
                        else:
                            ds = load_dataset(args[0], streaming=True, **kw)
                        it = iter(ds)
                        first = next(it)
                        self._iters[name] = _PrefixedIter(first, it)
                        break
                    except Exception as e:  # noqa: BLE001
                        last_err = e
                        print(f"[s3-replay] dataset {name} spec {args}/{kwargs} failed: {e}", flush=True)
                if name not in self._iters:
                    print(f"[s3-replay] WARNING: dataset {name} unavailable ({last_err}); synthetic backfill", flush=True)
                    self._failed.add(name)
                    return None
        try:
            return next(self._iters[name])
        except StopIteration:
            self._iters.pop(name, None)
            self._err_counts[name] = self._err_counts.get(name, 0) + 1
            return None
        except Exception as e:  # noqa: BLE001
            self._iters.pop(name, None)
            errs = self._err_counts.get(name, 0) + 1
            self._err_counts[name] = errs
            if errs >= 5:
                print(f"[s3-replay] warning: stream {name} error #{errs} ({e}); disabling", flush=True)
                self._failed.add(name)
            else:
                print(f"[s3-replay] warning: stream {name} transient error #{errs} ({e}); will reconnect", flush=True)
            return None

    def _extract_trace(self, resp: str) -> Optional[Tuple[str, str]]:
        if not isinstance(resp, str):
            return None
        if "</think" not in resp:
            return None
        if "<think" in resp:
            before, after = resp.split("<think", 1)[1], resp.split("</think", 1)[1]
            th = before.split("</think", 1)[0]
            ans = after
        else:
            th, ans = resp.split("</think", 1)
        th = th.strip()
        ans = ans.lstrip(">\u200b\n\r ").strip()
        if len(th) < 2000 or len(ans) < 4:
            return None
        return th, ans

    def _from_openr1(self, rng: random.Random) -> Optional[Dict]:
        for _ in range(120):
            name = "openr1"
            if self.max_scanned > 0 and self.scanned.get(name, 0) >= self.max_scanned:
                return None
            row = self._next_row(name)
            if row is None:
                return None
            self.scanned[name] = self.scanned.get(name, 0) + 1
            prob = row.get("problem", "")
            gens = row.get("generations") or []
            ver = row.get("correctness_math_verify") or []
            if not isinstance(prob, str) or not prob.strip() or not isinstance(gens, list):
                continue
            candidates: List[Tuple[str, str]] = []
            for gi, g in enumerate(gens):
                if not isinstance(g, str):
                    continue
                if gi < len(ver) and ver[gi] is False:
                    continue
                parsed = self._extract_trace(g)
                if parsed is None:
                    continue
                th, ans = parsed
                if len(th) + len(ans) > 120000:  # > ~30K tokens; reject early
                    continue
                candidates.append(parsed)
            if not candidates:
                continue
            # Prefer verified-correct candidates when the flag list is present, but
            # do not only take the shortest trace (STAGE3_PLAN: no shortest-only).
            verified_cands = []
            for gi, g in enumerate(gens):
                if gi < len(ver) and ver[gi] is True:
                    parsed = self._extract_trace(g) if isinstance(g, str) else None
                    if parsed is not None:
                        verified_cands.append(parsed)
            if isinstance(ver, list) and ver and not verified_cands:
                # All generations failed math-verify; do not train on unverified traces.
                continue
            pool = verified_cands or candidates
            th, ans = pool[rng.randrange(len(pool))]
            ex = _build_reasoning_sample(
                self.tok, prob, th, ans, self.seq_len, self.window_size,
                self.min_tok, self.max_tok, self.think_end_id, self.eos_id,
                "openr1_math", post_w_mult=1.0,
            )
            if ex is not None:
                return ex
        return None

    def _from_ot3(self, rng: random.Random) -> Optional[Dict]:
        for _ in range(120):
            name = "ot3"
            if self.max_scanned > 0 and self.scanned.get(name, 0) >= self.max_scanned:
                return None
            row = self._next_row(name)
            if row is None:
                return None
            self.scanned[name] = self.scanned.get(name, 0) + 1
            dom = str(row.get("domain", "")).lower()
            if dom and dom not in ("science", "math", "stem", "physics", "chemistry", "biology"):
                continue
            convs = row.get("conversations") or []
            if len(convs) < 2:
                continue
            u = convs[0].get("value", "")
            a = convs[1].get("value", "")
            if not (isinstance(u, str) and isinstance(a, str)):
                continue
            parsed = self._extract_trace(a)
            if parsed is None:
                # OpenThoughts sometimes uses <begin_of_thought>/<end_of_thought>.
                if "<|begin_of_thought|>" in a and "<|end_of_thought|>" in a:
                    th = a.split("<|begin_of_thought|>", 1)[1].split("<|end_of_thought|>", 1)[0]
                    ans = a.split("<|end_of_thought|>", 1)[1]
                    ans = ans.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()
                    parsed = (th.strip(), ans) if len(th.strip()) >= 2000 and len(ans) >= 4 else None
            if parsed is None:
                continue
            th, ans = parsed
            ex = _build_reasoning_sample(
                self.tok, u, th, ans, self.seq_len, self.window_size,
                self.min_tok, self.max_tok, self.think_end_id, self.eos_id,
                f"ot3_{dom or 'gen'}", post_w_mult=1.0,
            )
            if ex is not None:
                return ex
        return None

    def _from_opencode(self, rng: random.Random) -> Optional[Dict]:
        for _ in range(120):
            name = "opencode"
            if self.max_scanned > 0 and self.scanned.get(name, 0) >= self.max_scanned:
                return None
            row = self._next_row(name)
            if row is None:
                return None
            self.scanned[name] = self.scanned.get(name, 0) + 1
            u = row.get("input", row.get("problem", ""))
            o = row.get("output", row.get("solution", ""))
            if not (isinstance(u, str) and isinstance(o, str)):
                continue
            parsed = self._extract_trace(o)
            if parsed is None:
                continue
            th, ans = parsed
            ex = _build_reasoning_sample(
                self.tok, u, th, ans, self.seq_len, self.window_size,
                self.min_tok, self.max_tok, self.think_end_id, self.eos_id,
                "opencode", post_w_mult=1.0,
            )
            if ex is not None:
                return ex
        return None

    def _from_tool(self, rng: random.Random) -> Optional[Dict]:
        for _ in range(120):
            name = "tool"
            if self.max_scanned > 0 and self.scanned.get(name, 0) >= self.max_scanned:
                return None
            row = self._next_row(name)
            if row is None:
                return None
            self.scanned[name] = self.scanned.get(name, 0) + 1
            ex = _render_tool_sample(
                self.tok, row, rng, self.seq_len, self.window_size,
                min_tok=min(self.min_tok, max(2048, self.min_tok // 2)),
                max_tok=self.max_tok, think_end_id=self.think_end_id,
                eos_id=self.eos_id, source="nemotron_tool", perturb_prob=0.50,
                post_w_mult=1.0,
            )
            if ex is not None:
                return ex
        return None

    def _from_synthetic(self, rng: random.Random) -> Optional[Dict]:
        task = rng.choice(["retrieval", "var_tracking", "frequent_key"])
        return _build_synthetic_sample(
            self.tok, task, self.seq_len, self.window_size, rng, post_w_mult=1.0,
        )

    def _build_one(self, name: str, rng: random.Random) -> Dict:
        if self.synthetic_only:
            ex = self._from_synthetic(rng)
        else:
            if name == "openr1":
                ex = self._from_openr1(rng)
            elif name == "ot3":
                ex = self._from_ot3(rng)
            elif name == "opencode":
                ex = self._from_opencode(rng)
            elif name == "tool":
                ex = self._from_tool(rng)
            else:
                ex = self._from_synthetic(rng)
            if ex is None:
                # Synthetic backfill on stream exhaustion/budget/scanned filter.
                self.counts["synthetic_fallback"] = self.counts.get("synthetic_fallback", 0) + 1
                ex = self._from_synthetic(rng)
                if ex is not None:
                    ex = dict(ex)
                    ex["meta"] = dict(ex["meta"])
                    ex["meta"]["source"] = "synthetic_backfill"
        if ex is None:
            raise RuntimeError("Stage3ReplaySource: could not build replay sample")
        source = ex["meta"].get("source", name)
        self.counts[source] = self.counts.get(source, 0) + 1
        return ex

    def _build_batch(self) -> List[Dict]:
        rng = random.Random(self.seed * 7919 + self._batch_idx * 104729)
        self._batch_idx += 1
        names = [n for n, _ in self.MIX]
        weights = [w for _, w in self.MIX]
        out = []
        for _ in range(self.prefetch_seqs):
            choice = rng.choices(names, weights=weights, k=1)[0]
            out.append(self._build_one(choice, rng))
        return out

    def _worker(self) -> None:
        try:
            while not self.stop_evt.is_set():
                batch = self._build_batch()
                self.q.put(batch)
        except BaseException as e:  # noqa: BLE001
            self.error = e

    def next(self) -> Dict:
        if not hasattr(self, "_buf"):
            self._buf: List[Dict] = []
        while not self._buf:
            if self.error is not None:
                raise RuntimeError(f"Stage3ReplaySource failed: {self.error}")
            try:
                batch = self.q.get(timeout=3.0)
                self._buf = list(batch)
                break
            except queue.Empty:
                if not self.thread.is_alive():
                    raise RuntimeError("Stage3ReplaySource thread stopped")
        return self._buf.pop(0)

    def close(self) -> None:
        self.stop_evt.set()


# ---------------------------------------------------------------------------
# MMLU STEM train-subset MC items (for Stage 3B GRPO)
# ---------------------------------------------------------------------------

MMLU_STEM_SUBJECTS = [
    "college_physics", "college_chemistry", "college_biology",
    "high_school_physics", "high_school_chemistry", "high_school_biology",
    "conceptual_physics", "astronomy", "college_computer_science",
    "high_school_computer_science", "college_mathematics", "high_school_mathematics",
]


def load_mmlu_mc_rows(
    max_rows: int = 200,
    max_scanned: int = 2000,
    seed: int = 2026,
    split: str = "auxiliary_train",
) -> List[Dict[str, Any]]:
    """Stream bounded MMLU train-split MC rows with choices kept unshuffled.

    ``cais/mmlu`` exposes its training pool as the ``all`` config's
    ``auxiliary_train`` split (per-subject configs only ship test/validation/dev).
    Each row is ``{"id", "subject", "question", "choices": [{"text", "correct"}]}``.
    GRPO shuffles ``choices`` per rollout and computes the gold letter after the
    shuffle, matching STAGE3_PLAN section 4.
    """
    from datasets import load_dataset
    rng = random.Random(seed + 4242)
    rows: List[Dict[str, Any]] = []
    scanned = 0
    streams: List[Tuple[str, Any]] = []
    # Primary: the real MMLU train split (mixed subjects, no GPQA overlap).
    try:
        streams.append((split, load_dataset("cais/mmlu", "all", split=split, streaming=True)))
    except Exception as e:  # noqa: BLE001
        print(f"[s3-mmlu] cais/mmlu all split {split} unavailable ({e}); trying subject splits", flush=True)
        for subj in MMLU_STEM_SUBJECTS:
            try:
                streams.append((f"{subj}_validation", load_dataset("cais/mmlu", subj, split="validation", streaming=True)))
            except Exception as e2:  # noqa: BLE001
                print(f"[s3-mmlu] subject {subj} unavailable ({e2}); skipping", flush=True)

    for tag, ds in streams:
        if len(rows) >= max_rows or (max_scanned > 0 and scanned >= max_scanned):
            break
        try:
            for r in ds:
                scanned += 1
                if max_scanned > 0 and scanned > max_scanned:
                    break
                subj = str(r.get("subject", "") or "").strip()
                if subj and subj not in MMLU_STEM_SUBJECTS and tag == split:
                    # auxiliary_train currently leaves subject empty; accept those,
                    # but if a labeled row is present keep only STEM subjects.
                    continue
                q = str(r.get("question", "")).strip()
                choices = r.get("choices") or []
                ans = r.get("answer")
                if not q or not isinstance(choices, list) or len(choices) < 2:
                    continue
                try:
                    ans_i = int(ans)
                except Exception:
                    continue
                if not (0 <= ans_i < len(choices)):
                    continue
                rows.append({
                    "id": f"mmlu_{subj or tag}_{len(rows)}",
                    "subject": subj or tag,
                    "question": q,
                    "choices": [
                        {"text": str(c).strip(), "correct": (i == ans_i)}
                        for i, c in enumerate(choices)
                    ],
                })
                if len(rows) >= max_rows:
                    break
        except Exception as e:  # noqa: BLE001
            print(f"[s3-mmlu] warning: stream {tag} error ({e}); continuing", flush=True)
    if len(rows) < max_rows:
        print(
            f"[s3-mmlu] WARNING: only {len(rows)}/{max_rows} real MMLU rows after scanning "
            f"{scanned}; synthetic MC backfill will be used by GRPO",
            flush=True,
        )
    return rows


def synthetic_mc_item(idx: int, rng: random.Random) -> Dict[str, Any]:
    """Simple synthetic STEM MC item for offline smoke / MMLU backfill."""
    a = rng.randint(4, 15)
    b = rng.randint(3, 12)
    correct = a * b
    wrongs = {correct + rng.randint(1, 9), correct - rng.randint(1, 9), correct + rng.randint(10, 25)}
    opts = [str(x) for x in wrongs] + [str(correct)]
    rng.shuffle(opts)
    return {
        "id": f"syn_mc_{idx}",
        "subject": "synthetic_arithmetic",
        "question": f"What is {a} * {b}?",
        "choices": [{"text": t, "correct": (int(t) == correct)} for t in opts],
    }


# ---------------------------------------------------------------------------
# CLI: dry-data validation before renting an A100
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="checkpoints/Tamaki-3B-preview")
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--window-size", type=int, default=4096)
    ap.add_argument("--prompt-min", type=int, default=200)
    ap.add_argument("--prompt-max", type=int, default=512)
    ap.add_argument("--replay-min-tok", type=int, default=8192)
    ap.add_argument("--replay-max-tok", type=int, default=16000)
    ap.add_argument("--max-scanned", type=int, default=2000)
    ap.add_argument("--n-prompts", type=int, default=16)
    ap.add_argument("--n-replay", type=int, default=8)
    ap.add_argument("--n-mmlu", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--synthetic-only", action="store_true")
    ap.add_argument("--dry-data", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok_path = args.reference
    if not Path(tok_path).exists():
        tok_path = "Nanbeige/Nanbeige4.3-3B"
    tok = AutoTokenizer.from_pretrained(tok_path, use_fast=False, trust_remote_code=True)
    print(f"[dry-data] tokenizer={tok_path} seq={args.seq_len} max_scanned={args.max_scanned}", flush=True)

    ps = Stage3PromptSource(
        tok, prompt_max=args.prompt_max, prompt_min=args.prompt_min,
        seed=args.seed, max_scanned=args.max_scanned, synthetic_only=args.synthetic_only,
    )
    prompt_lens: List[int] = []
    prompt_sources: Dict[str, int] = {}
    for i in range(args.n_prompts):
        p = ps.next_prompt()
        prompt_lens.append(p["prompt_tokens"])
        prompt_sources[p["source"]] = prompt_sources.get(p["source"], 0) + 1
        print(f"  prompt {i:2d} [{p['source']:15s}] tok={p['prompt_tokens']:4d} long={p['long_prompt']}")

    rs = Stage3ReplaySource(
        tok, args.seq_len, args.window_size, args.replay_min_tok, args.replay_max_tok,
        seed=args.seed, max_scanned=args.max_scanned, synthetic_only=args.synthetic_only,
        prefetch_seqs=2,
    )
    replay_lens: List[int] = []
    replay_sources: Dict[str, int] = {}
    closed_ok = 0
    for i in range(args.n_replay):
        s = rs.next()
        m = s["meta"]
        replay_lens.append(m["real_len"])
        replay_sources[m["source"]] = replay_sources.get(m["source"], 0) + 1
        res_tokens = int((s["wts"] > 0).sum().item())
        if res_tokens > 0:
            closed_ok += 1
        print(
            f"  replay {i:2d} [{m['source']:20s}] real={m['real_len']:5d} "
            f"ans_start={m['ans_start']:5d} ans_frac={m.get('ans_frac', 0):.3f} "
            f"past_w={m.get('past_w', False)} w_pos={res_tokens}"
        )
    rs.close()

    mmlu = load_mmlu_mc_rows(max_rows=args.n_mmlu, max_scanned=max(20, args.max_scanned // 10), seed=args.seed)
    print(f"[dry-data] prompts={args.n_prompts} sources={prompt_sources} "
          f"len[min/avg/max]={min(prompt_lens)}/{sum(prompt_lens)/max(1,len(prompt_lens)):.0f}/{max(prompt_lens)} "
          f"long={sum(l >= args.prompt_min for l in prompt_lens)}/{len(prompt_lens)}", flush=True)
    print(f"[dry-data] replay={args.n_replay} sources={replay_sources} "
          f"len[min/avg/max]={min(replay_lens)}/{sum(replay_lens)/max(1,len(replay_lens)):.0f}/{max(replay_lens)} "
          f"valid_w={closed_ok}/{len(replay_lens)}", flush=True)
    print(f"[dry-data] mmlu_rows={len(mmlu)} synthetic_mc_sample={synthetic_mc_item(0, random.Random(0))['question']}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({
            "prompts": {"sources": prompt_sources, "lengths": prompt_lens},
            "replay": {"sources": replay_sources, "lengths": replay_lens},
            "mmlu_rows": len(mmlu),
        }, indent=2))
    print("[dry-data] OK", flush=True)


if __name__ == "__main__":
    main()
