#!/usr/bin/env python3
"""Real-workload benchmark for the patched hybrid-KV Nanbeige checkpoints (local Transformers).

Mirrors scripts/bench_base_vllm.py prompts/scoring exactly (same schema prompts, RULER tasks/seeds,
AIME datasets/prompt/answer extraction), but runs through the hybrid-KV patched model + single-stream
HybridSlidingCache instead of vLLM.

Suites (run in the order given by --suites, default fast -> slow):
  schema  : 50 JSON exact-3-key + 50 XML tool-call validity (greedy)
  ruler   : 32K / 64K / 128K multi_needle + var_tracking + frequent_key (greedy)
  aime_2024 / aime_2025 / aime_2026 : pass@1, thinking, temp 0.6 top_p 0.95

Results are saved incrementally to the --out JSON (resume-safe, skips completed suites).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from safetensors.torch import load_file as st_load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from hybrid_kv import HybridKVConfig, HybridSlidingCache, patch_nanbeige_hybrid_kv


# ---------------------------------------------------------------------------
# Model loading + generation (single-stream hybrid cache)
# ---------------------------------------------------------------------------

def load_model(ckpt_dir: Path):
    cfg = AutoConfig.from_pretrained(ckpt_dir, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    sd = st_load_file(str(ckpt_dir / "model.safetensors"))
    model.load_state_dict(sd, strict=True)
    del sd
    model = model.to(device="cuda", dtype=torch.bfloat16).eval()
    kv_cfg = HybridKVConfig(
        window_sizes=[cfg.sliding_window if f else None for f in cfg.sliding_window_pattern],
        sink_tokens=cfg.sliding_window_sink_tokens,
        shared_kv_from=cfg.shared_kv_from,
    )
    patch_nanbeige_hybrid_kv(model, kv_cfg)
    return model, tok, kv_cfg, cfg


def _sample_next(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    lg = logits.float() / temperature
    probs = torch.softmax(lg, dim=-1)
    sp, si = torch.sort(probs, descending=True, dim=-1)
    cum = torch.cumsum(sp, dim=-1)
    sp = sp.masked_fill(cum - sp > top_p, 0.0)
    sp = sp / sp.sum(dim=-1, keepdim=True)
    idx = torch.multinomial(sp, 1)
    return si.gather(-1, idx)


@torch.inference_mode()
def generate_chat(
    model, tok, kv_cfg: HybridKVConfig,
    user_prompt: str, enable_thinking: bool, max_new: int,
    temperature: float = 0.0, top_p: float = 1.0,
) -> Tuple[str, int, float]:
    ids = tok.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        add_generation_prompt=True, enable_thinking=enable_thinking, return_tensors="pt",
    )
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    elif isinstance(ids, dict):
        ids = ids["input_ids"]
    ids = torch.as_tensor(ids, dtype=torch.long)
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    ids = ids.cuda()
    T = ids.shape[1]

    model.set_hybrid_kv_config(kv_cfg)
    cache = HybridSlidingCache(kv_cfg)
    t0 = time.perf_counter()
    out = None
    for s in range(0, T, 2048):
        out = model.model(input_ids=ids[:, s:min(T, s + 2048)], past_key_values=cache, use_cache=True)
    logits = model.lm_head(out.last_hidden_state[:, -1:, :])

    gen: List[int] = []
    eos = tok.eos_token_id
    for _ in range(max_new):
        nxt = _sample_next(logits[:, -1, :], temperature, top_p)
        tid = int(nxt.item())
        gen.append(tid)
        if tid == eos:
            break
        out = model.model(input_ids=nxt, past_key_values=cache, use_cache=True)
        logits = model.lm_head(out.last_hidden_state[:, -1:, :])
    dt = time.perf_counter() - t0
    del cache
    return tok.decode(gen, skip_special_tokens=True), len(gen), dt


# ---------------------------------------------------------------------------
# Benchmarks (identical prompts/scoring to bench_base_vllm.py)
# ---------------------------------------------------------------------------

def run_schema(model, tok, kv_cfg, cache: dict, out_path: Path, max_tokens: int = 96) -> None:
    if "schema_validity" in cache:
        print(f"=== schema: cached {cache['schema_validity']}, skipping ===", flush=True)
        return
    print("\n=== Structured JSON (50) + XML tool-call (50) schema validity ===", flush=True)
    rng = random.Random(2026)
    cities = ["Seattle", "Tokyo", "Berlin", "Toronto", "Austin", "Singapore", "Dublin", "Osaka"]
    names = ["Maya Lin", "Alex Rivera", "Kenji Sato", "Nadia Patel", "Sam Chen", "Elena Novak"]

    json_jobs = []
    for _ in range(50):
        nm, age, city = rng.choice(names), rng.randint(21, 68), rng.choice(cities)
        prompt = f'Extract name, age (integer), and city from "{nm} is {age} years old and lives in {city}." Reply with ONLY a valid JSON object containing exactly those three keys.'
        json_jobs.append((prompt, (nm, age, city)))
    xml_jobs = []
    for _ in range(50):
        city = rng.choice(cities)
        unit = rng.choice(["celsius", "fahrenheit"])
        prompt = (
            f'Emit a single XML tool call to `get_weather` with parameters city="{city}" and unit="{unit}". '
            "Format strictly as <tool_call><name>get_weather</name><arguments><city>...</city><unit>...</unit></arguments></tool_call>. Reply with ONLY that XML."
        )
        xml_jobs.append((prompt, (city, unit)))

    t0 = time.perf_counter()
    j_ok = 0
    for idx, (prompt, (nm, age, city)) in enumerate(json_jobs):
        txt, _, _ = generate_chat(model, tok, kv_cfg, prompt, False, max_tokens, 0.0, 1.0)
        clean = re.sub(r"^```json\s*|\s*```$", "", txt.strip()).strip()
        try:
            obj = json.loads(clean)
            if isinstance(obj, dict) and set(obj.keys()) == {"name", "age", "city"} and obj["name"] == nm and obj["age"] == age and obj["city"] == city:
                j_ok += 1
        except Exception:
            pass
        if (idx + 1) % 10 == 0:
            print(f"  JSON {idx+1}/50 ok={j_ok} ({time.perf_counter()-t0:.0f}s)", flush=True)

    x_ok = 0
    for idx, (prompt, (city, unit)) in enumerate(xml_jobs):
        txt, _, _ = generate_chat(model, tok, kv_cfg, prompt, False, max_tokens, 0.0, 1.0)
        clean = re.sub(r"^```xml\s*|\s*```$", "", txt.strip()).strip()
        try:
            root = ET.fromstring(clean)
            n = root.findtext("name")
            c = root.findtext("arguments/city")
            u = root.findtext("arguments/unit")
            if n == "get_weather" and c == city and u == unit:
                x_ok += 1
        except Exception:
            pass
        if (idx + 1) % 10 == 0:
            print(f"  XML {idx+1}/50 ok={x_ok} ({time.perf_counter()-t0:.0f}s)", flush=True)

    print(f"  JSON exact-3-key valid: {j_ok}/50 | XML tool_call valid: {x_ok}/50 ({time.perf_counter()-t0:.0f}s)", flush=True)
    cache["schema_validity"] = {"json_exact": j_ok, "json_total": 50, "xml_exact": x_ok, "xml_total": 50}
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


def run_ruler(model, tok, kv_cfg, lengths: List[int], trials: int, cache: dict, out_path: Path) -> None:
    ruler_out = cache.get("ruler", {})
    for ctx_k in lengths:
        key = f"{ctx_k}k"
        if key in ruler_out:
            print(f"=== RULER {key}: cached {ruler_out[key]}, skipping ===", flush=True)
            continue
        print(f"\n=== RULER {ctx_k}K (trials={trials}) ===", flush=True)
        char_target = int(ctx_k * 1024 * 4.2) - 500
        by_task: Dict[str, List[float]] = {}
        t0 = time.perf_counter()
        for task in ("multi_needle", "var_tracking", "frequent_key"):
            for t in range(trials):
                prompt, golds = _make_ruler_prompt(task, char_target, seed=1000 * ctx_k + t * 31 + len(task))
                txt, ntok, dt = generate_chat(model, tok, kv_cfg, prompt, False, 96, 0.0, 1.0)
                score = sum(1 for g in golds if g in txt) / len(golds)
                by_task.setdefault(task, []).append(score)
                print(f"  RULER {ctx_k}K {task} #{t+1}: score={score:.2f} ({dt:.0f}s, {ntok} tok) -> {txt[:90]!r}", flush=True)
                torch.cuda.empty_cache()
        summary = {k: round(sum(v) / len(v), 4) for k, v in by_task.items()}
        overall = sum(summary.values()) / len(summary)
        elapsed = time.perf_counter() - t0
        print(f"  RULER {ctx_k:3d}K: overall={overall*100:5.1f}% | {summary} ({elapsed:.1f}s)", flush=True)
        ruler_out[key] = {"overall": round(overall, 4), "by_task": summary, "elapsed_s": round(elapsed, 1)}
        cache["ruler"] = ruler_out
        out_path.write_text(json.dumps(cache, indent=2))


def _extract_boxed_int(text: str) -> Optional[int]:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    boxes = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxes:
        nums = re.findall(r"-?\d+", boxes[-1].replace(",", ""))
        if nums:
            return int(nums[-1])
    for line in reversed(text.strip().splitlines()):
        nums = re.findall(r"-?\d+", line.replace(",", ""))
        if nums:
            return int(nums[-1])
    return None


def _load_aime_probs(dataset_name: str, split: str):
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
    return probs


def run_aime(model, tok, kv_cfg, key: str, dataset_name: str, split: str, max_tokens: int,
             cache: dict, out_path: Path) -> None:
    if key in cache and not cache[key].get("in_progress"):
        print(f"=== {key}: cached {cache[key]['correct']}/{cache[key]['total']}, skipping ===", flush=True)
        return
    probs = _load_aime_probs(dataset_name, split)
    details: List[dict] = list(cache.get(key, {}).get("details", [])) if cache.get(key, {}).get("in_progress") else []
    done_idx = {d["idx"] for d in details}
    print(f"\n=== {key}: {len(probs)} problems (thinking, max_tokens={max_tokens}, resumed={len(done_idx)}) ===", flush=True)
    t0 = time.perf_counter()
    total_toks = sum(d["completion_tokens"] for d in details)
    for i, (q, gold) in enumerate(probs):
        if i in done_idx:
            continue
        torch.manual_seed(202601 + i)
        prompt = q + "\n\nSolve carefully and put your final integer answer inside \\boxed{}."
        txt, ntok, dt = generate_chat(model, tok, kv_cfg, prompt, True, max_tokens, 0.6, 0.95)
        pred = _extract_boxed_int(txt)
        ok = (pred == gold)
        total_toks += ntok
        details.append({"idx": i, "gold": gold, "pred": pred, "ok": bool(ok), "completion_tokens": ntok, "s": round(dt, 1)})
        correct = sum(1 for d in details if d["ok"])
        elapsed = time.perf_counter() - t0
        cache[key] = {
            "correct": correct, "total": len(probs), "acc": correct / len(probs),
            "in_progress": True, "details": details,
            "total_completion_tokens": total_toks, "elapsed_s": round(elapsed, 1),
            "agg_tok_s": round(total_toks / max(1, elapsed), 1),
        }
        out_path.write_text(json.dumps(cache, indent=2))
        print(f"  {key} [{i+1}/{len(probs)}] pred={pred} gold={gold} ok={ok} | {ntok} tok in {dt:.0f}s | running {correct}/{len(details)} | total {elapsed/60:.1f} min", flush=True)
    correct = sum(1 for d in details if d["ok"])
    elapsed = time.perf_counter() - t0
    cache[key] = {
        "correct": correct, "total": len(probs), "acc": correct / len(probs),
        "total_completion_tokens": total_toks, "elapsed_s": round(elapsed, 1),
        "agg_tok_s": round(total_toks / max(1, elapsed), 1),
        "details": details,
    }
    out_path.write_text(json.dumps(cache, indent=2))
    print(f"  {key}: {correct}/{len(probs)} ({correct/len(probs)*100:.2f}%) | {total_toks:,} tok in {elapsed:.1f}s ({total_toks/max(1,elapsed):.0f} tok/s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suites", default="schema,ruler,aime_2024,aime_2025,aime_2026")
    ap.add_argument("--ruler-lengths", default="32,64,128")
    ap.add_argument("--ruler-trials", type=int, default=3)
    ap.add_argument("--aime-max-tokens", type=int, default=24576)
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(out_path.read_text()) if out_path.exists() else {"model": args.label, "ckpt": str(ckpt)}
    cache["model"] = args.label
    cache["ckpt"] = str(ckpt)

    print(f"[bench] loading {args.label} from {ckpt}", flush=True)
    t0 = time.perf_counter()
    model, tok, kv_cfg, cfg = load_model(ckpt)
    cache["kv_stats"] = kv_cfg.summary_stats(num_kv_heads=model.config.num_key_value_heads, head_dim=model.config.head_dim)
    cache["num_key_value_heads"] = int(model.config.num_key_value_heads)
    print(f"[bench] loaded in {time.perf_counter()-t0:.1f}s | mem={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    for s in suites:
        if s == "schema":
            run_schema(model, tok, kv_cfg, cache, out_path)
        elif s == "ruler":
            run_ruler(model, tok, kv_cfg, [int(x) for x in args.ruler_lengths.split(",")], args.ruler_trials, cache, out_path)
        elif s == "aime_2024":
            run_aime(model, tok, kv_cfg, "aime_2024", "HuggingFaceH4/aime_2024", "train", args.aime_max_tokens, cache, out_path)
        elif s == "aime_2025":
            run_aime(model, tok, kv_cfg, "aime_2025", "opencompass/AIME2025", "test", args.aime_max_tokens, cache, out_path)
        elif s == "aime_2026":
            run_aime(model, tok, kv_cfg, "aime_2026", "MathArena/aime_2026", "train", args.aime_max_tokens, cache, out_path)
        else:
            raise ValueError(f"unknown suite {s}")
    print(f"[bench] DONE {args.label} suites={suites} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
