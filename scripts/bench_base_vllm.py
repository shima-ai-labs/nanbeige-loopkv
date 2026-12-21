#!/usr/bin/env python3
"""Comprehensive base-model benchmark suite for Nanbeige/Nanbeige4.3-3B over vLLM OpenAI API.

Covers the key benchmarks missing from the published model card (plus speed stats):
  1. AIME 2024 (30 probs, pass@1, enable_thinking=True)
  2. AIME 2025 (30 probs, pass@1, enable_thinking=True)
  3. RULER-style long-context (32K, 64K, 128K): multi-needle, variable tracking, aggregation
  4. Structured output / tool-call validity (50 JSON schema + 50 XML tool-call prompts)
  5. Optional: HumanEval (164 probs) via --with-humaneval
  6. Optional: GPQA Diamond (198 probs) via --with-gpqa

Saves incremental JSON after every benchmark so nothing is lost on spot/unverified hosts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx

BASE_URL = "http://127.0.0.1:8000/v1"
MODEL_ID = "Nanbeige/Nanbeige4.3-3B"


def _extract_boxed_int(text: str) -> Optional[int]:
    # Strip <think>...</think> if present
    if "</think>" in text:
        text = text.split("</think>")[-1]
    boxes = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxes:
        nums = re.findall(r"-?\d+", boxes[-1].replace(",", ""))
        if nums:
            return int(nums[-1])
    # Fallback: last integer on the final non-empty line
    for line in reversed(text.strip().splitlines()):
        nums = re.findall(r"-?\d+", line.replace(",", ""))
        if nums:
            return int(nums[-1])
    return None


async def chat_one(
    client: httpx.AsyncClient,
    messages: List[dict],
    max_tokens: int,
    temperature: float,
    top_p: float,
    enable_thinking: bool,
    sem: asyncio.Semaphore,
) -> Tuple[str, int, float]:
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    async with sem:
        t0 = time.perf_counter()
        for attempt in range(3):
            try:
                r = await client.post(f"{BASE_URL}/chat/completions", json=payload, timeout=900.0)
                r.raise_for_status()
                d = r.json()
                dt = time.perf_counter() - t0
                choice = d["choices"][0]["message"]
                content = (choice.get("reasoning_content") or "")
                if content:
                    content = content + "\n</think>\n"
                content += (choice.get("content") or "")
                toks = d.get("usage", {}).get("completion_tokens", 0)
                return content, toks, dt
            except Exception as e:
                if attempt == 2:
                    print(f"  [err] request failed: {e}")
                    return "", 0, time.perf_counter() - t0
                await asyncio.sleep(3 * (attempt + 1))
    return "", 0, 0.0


async def run_aime(client: httpx.AsyncClient, dataset_name: str, split: str, out_key: str, concurrency: int, max_tokens: int, cache: dict, out_path: Path) -> None:
    from datasets import load_dataset
    if dataset_name == "opencompass/AIME2025":
        probs = []
        for sub in ("AIME2025-I", "AIME2025-II"):
            ds = load_dataset(dataset_name, sub, split="test")
            for row in ds:
                probs.append((row["question"], int(str(row["answer"]).strip())))
    else:
        ds = load_dataset(dataset_name, split=split)
        probs = [(row["problem"], int(str(row["answer"]).strip())) for row in ds]

    print(f"\n=== {out_key}: {len(probs)} problems (concurrency={concurrency}, max_tokens={max_tokens}) ===")
    sem = asyncio.Semaphore(concurrency)
    t0 = time.perf_counter()
    tasks = [
        chat_one(
            client,
            [{"role": "user", "content": q + "\n\nSolve carefully and put your final integer answer inside \\boxed{}."}],
            max_tokens=max_tokens,
            temperature=0.6,
            top_p=0.95,
            enable_thinking=True,
            sem=sem,
        )
        for q, _ in probs
    ]
    outs = await asyncio.gather(*tasks)
    elapsed = time.perf_counter() - t0
    correct = 0
    total_toks = 0
    details = []
    for i, ((_, gold), (txt, toks, dt)) in enumerate(zip(probs, outs)):
        pred = _extract_boxed_int(txt)
        ok = (pred == gold)
        correct += int(ok)
        total_toks += toks
        details.append({"idx": i, "gold": gold, "pred": pred, "ok": ok, "completion_tokens": toks, "s": round(dt, 1)})
    acc = correct / len(probs)
    print(f"  {out_key}: {correct}/{len(probs)} ({acc*100:.2f}%) | {total_toks:,} gen tok in {elapsed:.1f}s ({total_toks/max(1,elapsed):.0f} tok/s agg)")
    cache[out_key] = {
        "correct": correct,
        "total": len(probs),
        "acc": acc,
        "total_completion_tokens": total_toks,
        "elapsed_s": round(elapsed, 1),
        "agg_tok_s": round(total_toks / max(1, elapsed), 1),
        "details": details,
    }
    out_path.write_text(json.dumps(cache, indent=2))


def _make_filler_sents() -> List[str]:
    return [
        "Quarterly regional logistics reviews indicate steady warehouse throughput across northern distribution hubs during mild weather periods.",
        "Software teams maintaining distributed services benefit from structured telemetry logs, deterministic retries, and clear circuit-breaker thresholds.",
        "Botanical surveys conducted along coastal limestone cliffs documented several drought-tolerant shrub species recovering after seasonal rainfall.",
        "Archive librarians cataloged nineteenth-century shipping manifests, noting freight insurance practices and harbor turnaround durations.",
        "Materials scientists evaluated ceramic thermal barriers under cyclic heating to quantify microcrack propagation across sintered grain boundaries.",
        "Municipal transit planners compared off-peak headway schedules on light rail corridors serving university campuses and hospital districts.",
    ]


def _make_ruler_prompt(task: str, ctx_chars_target: int, seed: int) -> Tuple[str, List[str]]:
    rng = random.Random(seed)
    sents = _make_filler_sents()

    def fill(chars: int) -> str:
        out = []
        n = 0
        while n < chars:
            s = rng.choice(sents) + " "
            out.append(s)
            n += len(s)
        return "".join(out)

    if task == "multi_needle":
        names = ["Orion", "Vesper", "Tundra", "Cobalt"]
        pairs = [(nm, f"{rng.randint(100000, 999999)}") for nm in names]
        parts = []
        seg = ctx_chars_target // (len(pairs) + 1)
        for nm, code in pairs:
            parts.append(fill(seg))
            parts.append(f"\n[LOG] Secret passkey for vault {nm} is {code}.\n")
        parts.append(fill(seg))
        q = "List the exact six-digit passkeys for vaults Orion, Vesper, Tundra, and Cobalt."
        return "Read carefully:\n\n" + "".join(parts) + "\n\n" + q, [c for _, c in pairs]

    if task == "var_tracking":
        # Chain of variable assignments spread across the whole context
        vnames = [f"var_{k}" for k in range(6)]
        val = f"{rng.randint(10000, 99999)}"
        seg = ctx_chars_target // (len(vnames) + 1)
        parts = [fill(seg // 2), f"\n{vnames[0]} = {val}\n"]
        for i in range(1, len(vnames)):
            parts.append(fill(seg))
            parts.append(f"\n{vnames[i]} = {vnames[i-1]}\n")
        parts.append(fill(seg // 2))
        q = f"What is the final numeric value of {vnames[-1]}? Reply with ONLY the digits."
        return "Trace the variable assignments in this log:\n\n" + "".join(parts) + "\n\n" + q, [val]

    # frequent_key: 1 target tag injected 5 times among 10 unique same-width distractors
    seg = ctx_chars_target // 16
    target = f"TAG_{rng.randint(1000, 9999)}"
    distractors = set()
    while len(distractors) < 10:
        d = f"TAG_{rng.randint(1000, 9999)}"
        if d != target:
            distractors.add(d)
    d_list = list(distractors)
    d_idx = 0
    parts = []
    pos_set = set(rng.sample(range(15), 5))
    for i in range(15):
        parts.append(fill(seg))
        if i in pos_set:
            parts.append(f"\nALERT_CODE={target}\n")
        else:
            parts.append(f"\nALERT_CODE={d_list[d_idx]}\n")
            d_idx += 1
    parts.append(fill(seg))
    q = "Which ALERT_CODE appears the most times (5 times)? Reply with ONLY the code."
    return "Inspect the alert stream:\n\n" + "".join(parts) + "\n\n" + q, [target]


async def run_ruler(client: httpx.AsyncClient, lengths: List[int], trials_per_task: int, concurrency: int, cache: dict, out_path: Path) -> None:
    print(f"\n=== RULER suite: lengths={lengths}, trials_per_task={trials_per_task} ===")
    ruler_out = {}
    for ctx_k in lengths:
        # Rough chars/token ~ 4.4 for English filler sentences -> target slightly under ctx_k
        char_target = int(ctx_k * 1024 * 4.2) - 500
        sem = asyncio.Semaphore(max(1, min(concurrency, 2 if ctx_k >= 64 else 4)))
        jobs = []
        meta = []
        for task in ("multi_needle", "var_tracking", "frequent_key"):
            for t in range(trials_per_task):
                prompt, golds = _make_ruler_prompt(task, char_target, seed=1000 * ctx_k + t * 31 + len(task))
                meta.append((task, golds))
                jobs.append(chat_one(client, [{"role": "user", "content": prompt}], max_tokens=96, temperature=0.0, top_p=1.0, enable_thinking=False, sem=sem))
        t0 = time.perf_counter()
        outs = await asyncio.gather(*jobs)
        dt = time.perf_counter() - t0
        by_task: Dict[str, List[float]] = {}
        for (task, golds), (txt, _, _) in zip(meta, outs):
            score = sum(1 for g in golds if g in txt) / len(golds)
            by_task.setdefault(task, []).append(score)
        summary = {k: round(sum(v) / len(v), 4) for k, v in by_task.items()}
        overall = sum(summary.values()) / len(summary)
        print(f"  RULER {ctx_k:3d}K: overall={overall*100:5.1f}% | {summary} ({dt:.1f}s)")
        ruler_out[f"{ctx_k}k"] = {"overall": round(overall, 4), "by_task": summary, "elapsed_s": round(dt, 1)}
        cache["ruler"] = ruler_out
        out_path.write_text(json.dumps(cache, indent=2))


async def run_structured_schema(client: httpx.AsyncClient, concurrency: int, cache: dict, out_path: Path) -> None:
    print("\n=== Structured JSON (50) + XML tool-call (50) schema validity ===")
    rng = random.Random(2026)
    cities = ["Seattle", "Tokyo", "Berlin", "Toronto", "Austin", "Singapore", "Dublin", "Osaka"]
    names = ["Maya Lin", "Alex Rivera", "Kenji Sato", "Nadia Patel", "Sam Chen", "Elena Novak"]
    sem = asyncio.Semaphore(concurrency)

    json_jobs, json_golds = [], []
    for _ in range(50):
        nm, age, city = rng.choice(names), rng.randint(21, 68), rng.choice(cities)
        prompt = f'Extract name, age (integer), and city from "{nm} is {age} years old and lives in {city}." Reply with ONLY a valid JSON object containing exactly those three keys.'
        json_golds.append((nm, age, city))
        json_jobs.append(chat_one(client, [{"role": "user", "content": prompt}], max_tokens=96, temperature=0.0, top_p=1.0, enable_thinking=False, sem=sem))

    xml_jobs, xml_golds = [], []
    for _ in range(50):
        city = rng.choice(cities)
        unit = rng.choice(["celsius", "fahrenheit"])
        prompt = (
            f'Emit a single XML tool call to `get_weather` with parameters city="{city}" and unit="{unit}". '
            "Format strictly as <tool_call><name>get_weather</name><arguments><city>...</city><unit>...</unit></arguments></tool_call>. Reply with ONLY that XML."
        )
        xml_golds.append((city, unit))
        xml_jobs.append(chat_one(client, [{"role": "user", "content": prompt}], max_tokens=96, temperature=0.0, top_p=1.0, enable_thinking=False, sem=sem))

    j_outs = await asyncio.gather(*json_jobs)
    x_outs = await asyncio.gather(*xml_jobs)

    j_ok = 0
    for (nm, age, city), (txt, _, _) in zip(json_golds, j_outs):
        clean = txt.strip()
        clean = re.sub(r"^```json\s*|\s*```$", "", clean).strip()
        try:
            obj = json.loads(clean)
            if isinstance(obj, dict) and set(obj.keys()) == {"name", "age", "city"} and obj["name"] == nm and obj["age"] == age and obj["city"] == city:
                j_ok += 1
        except Exception:
            pass

    x_ok = 0
    for (city, unit), (txt, _, _) in zip(xml_golds, x_outs):
        clean = txt.strip()
        clean = re.sub(r"^```xml\s*|\s*```$", "", clean).strip()
        try:
            root = ET.fromstring(clean)
            n = root.findtext("name")
            c = root.findtext("arguments/city")
            u = root.findtext("arguments/unit")
            if n == "get_weather" and c == city and u == unit:
                x_ok += 1
        except Exception:
            pass

    print(f"  JSON exact-3-key valid: {j_ok}/50 ({j_ok*2}%) | XML tool_call valid: {x_ok}/50 ({x_ok*2}%)")
    cache["schema_validity"] = {"json_exact": j_ok, "json_total": 50, "xml_exact": x_ok, "xml_total": 50}
    out_path.write_text(json.dumps(cache, indent=2))


async def run_gpqa(client: httpx.AsyncClient, concurrency: int, max_tokens: int, cache: dict, out_path: Path) -> None:
    from datasets import load_dataset
    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    rng = random.Random(42)
    probs = []
    for row in ds:
        opts = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
        order = list(range(4))
        rng.shuffle(order)
        shuf = [opts[i] for i in order]
        gold = "ABCD"[order.index(0)]
        prompt = row["Question"] + "\n\n" + "\n".join(f"{'ABCD'[i]}) {shuf[i]}" for i in range(4)) + "\n\nPut the final letter (A, B, C, or D) in \\boxed{}."
        probs.append((prompt, gold))
    print(f"\n=== GPQA Diamond: {len(probs)} problems ===")
    sem = asyncio.Semaphore(concurrency)
    t0 = time.perf_counter()
    outs = await asyncio.gather(*[
        chat_one(client, [{"role": "user", "content": q}], max_tokens=max_tokens, temperature=0.6, top_p=0.95, enable_thinking=True, sem=sem)
        for q, _ in probs
    ])
    correct = 0
    total_toks = 0
    for (_, gold), (txt, toks, _) in zip(probs, outs):
        if "</think>" in txt:
            txt = txt.split("</think>")[-1]
        boxes = re.findall(r"\\boxed\{([A-Da-d])\}", txt)
        pred = boxes[-1].upper() if boxes else ""
        correct += int(pred == gold)
        total_toks += toks
    dt = time.perf_counter() - t0
    print(f"  GPQA Diamond: {correct}/{len(probs)} ({correct/len(probs)*100:.2f}%) | {total_toks:,} tok in {dt:.1f}s")
    cache["gpqa_diamond"] = {"correct": correct, "total": len(probs), "acc": correct / len(probs), "elapsed_s": round(dt, 1), "total_tokens": total_toks}
    out_path.write_text(json.dumps(cache, indent=2))


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="base_eval_3090.json")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--aime-max-tokens", type=int, default=24576)
    ap.add_argument("--ruler-lengths", default="32,64,128")
    ap.add_argument("--ruler-trials", type=int, default=3)
    ap.add_argument("--with-gpqa", action="store_true")
    ap.add_argument("--with-aime26", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    cache = json.loads(out_path.read_text()) if out_path.exists() else {"model": MODEL_ID}

    async with httpx.AsyncClient() as client:
        # Wait briefly for server readiness
        for _ in range(3):
            r = await client.get(f"{BASE_URL}/models", timeout=10.0)
            r.raise_for_status()
            break

        await run_structured_schema(client, args.concurrency, cache, out_path)
        await run_ruler(client, [int(x) for x in args.ruler_lengths.split(",")], args.ruler_trials, args.concurrency, cache, out_path)
        await run_aime(client, "HuggingFaceH4/aime_2024", "train", "aime_2024", args.concurrency, args.aime_max_tokens, cache, out_path)
        await run_aime(client, "opencompass/AIME2025", "test", "aime_2025", args.concurrency, args.aime_max_tokens, cache, out_path)
        if args.with_aime26:
            await run_aime(client, "MathArena/aime_2026", "train", "aime_2026", args.concurrency, args.aime_max_tokens, cache, out_path)
        if args.with_gpqa:
            await run_gpqa(client, args.concurrency, 16384, cache, out_path)

    print(f"\n=== ALL DONE -> {out_path} ===")


if __name__ == "__main__":
    asyncio.run(main())
