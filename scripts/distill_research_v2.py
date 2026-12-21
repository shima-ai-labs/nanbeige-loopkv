#!/usr/bin/env python3
"""Fresh (from-stock) local offline distillation v2, informed by online research.

Changes vs the old continuous worker:
  * Starts from the stock Nanbeige 4.3-3B reference (no old checkpoints).
  * W=4096 sink=16, seq_len=8192 (so positions > W provide long-range signal).
  * Compiled block-sparse flex_attention for sliding+sink layers (fits 8K on 16GB).
  * Much larger trainable capacity: full q/k/v/o on the 10 physical layers that
    own global slots + LoRA r192 on the other attention projections + LoRA r64
    on all MLPs + norms (~560M params vs ~33M before).
  * Data mix adds variable-tracking chains and frequent-key aggregation and
    packs short chat/reasoning/code docs into full sequences.
  * Teacher top-32 logprobs cached per round on CPU; student LM head scored in
    256-token chunks (offline top-K KD ~ online KD per research).
  * Checkpoints/results under new paths so the old run is untouched.
"""

from __future__ import annotations

import argparse
import copy
import gc
import glob
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_file, save_file as st_save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hybrid_kv import (
    HybridKVConfig,
    patch_nanbeige_hybrid_kv,
    enable_flex_training_attention,
)
from distill_chat import (
    LoRALinear,
    _to_id_list,
    _render_chat_with_weights,
    merge_all_lora,
    student_forward_hidden,
    chunked_weighted_kl_ce_backward,
)
from distill_continuous import (
    TOP11_COMB,
    BEST_LOOPSHARE_PAIRS,
    build_teacher_cache,
)
from eval_coherent_kl import build_coherent_long_doc
from eval_final import _digit_prefix_hits, eval_multi_needle_16k, generate_chat
from profile_kv import eval_niah, eval_nll_and_kl

MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
DEFAULT_LIVE = ROOT / "checkpoints" / "research_8KV_W4096_live"
DEFAULT_BEST = ROOT / "checkpoints" / "research_8KV_W4096_best"
DEFAULT_RESULTS = ROOT / "results" / "research_v2"

TOPICS = [
    "Distributed consensus nodes exchange heartbeat messages across racks to detect transient packet drops before initiating leader election.",
    "Oceanographic buoys record salinity gradients and surface wind vectors to validate coupled atmosphere-ocean forecast simulations.",
    "Industrial robotics cells combine vision pose estimation with compliant torque control for precision fastener insertion tasks.",
    "Historical archivists digitized municipal zoning ledgers, indexing parcel boundaries against early railway right-of-way surveys.",
    "Semiconductor metrology teams measure thin-film thickness uniformity across wafer edges using spectroscopic ellipsometry sweeps.",
    "Urban forestry analysts monitor canopy density and soil compaction near stormwater bioswales during multi-year drought cycles.",
    "Biochemical assays track enzyme reaction kinetics across pH buffers to characterize competitive inhibitor binding affinities.",
    "Avionics verification engineers replay recorded bus telemetry through hardware-in-the-loop simulators under fault-injection schedules.",
    "Structural engineers inspected prestressed bridge girders for hairline flexural cracks following heavy seasonal freight traffic.",
    "Compiler teams eliminated redundant bounds checks inside tight vector loops using range-propagation metadata from SSA graphs.",
    "Municipal transit planners compared off-peak headway schedules on light rail corridors serving university campuses and hospitals.",
    "Materials scientists evaluated ceramic thermal barriers under cyclic heating to quantify microcrack propagation.",
    "Botanical surveys along coastal limestone cliffs documented drought-tolerant shrubs and seasonal flowering patterns.",
    "Quarterly regional logistics reviews indicate steady warehouse throughput across northern distribution hubs in mild weather.",
    "Software teams maintaining distributed services benefit from structured telemetry logs and deterministic retries.",
]

ENTITIES = ["Harbor", "Cypress", "Meridian", "Basalt", "Quarry", "Falcon", "Tundra",
            "Lantern", "Cobalt", "Summit", "Estuary", "Helix", "Cedar", "Granite", "Beacon"]
FIELDS = ["serial code", "clearance PIN", "build hash", "gate identifier",
          "batch ticket", "license key", "manifest number", "access token"]


def make_kv_config(window_size: int = 4096, sink_tokens: int = 16) -> HybridKVConfig:
    shared: List[Optional[int]] = [None] * 44
    for dst, src in BEST_LOOPSHARE_PAIRS:
        shared[dst] = src
    return HybridKVConfig.from_global_slots(
        TOP11_COMB, window_size=window_size, sink_tokens=sink_tokens, shared_kv_from=shared
    )


# ---------------------------------------------------------------------------
# Synthetic long-context task builders (chat-templated, padded to seq_len)
# ---------------------------------------------------------------------------

def _encoded_chat_len(tokenizer, msgs, enable_thinking: bool) -> int:
    return len(_to_id_list(tokenizer.apply_chat_template(
        msgs, add_generation_prompt=False, enable_thinking=enable_thinking, tokenize=True
    )))


def _choose_filler_n(tokenizer, make_user_content, answer: str, seq_len: int,
                     enable_thinking: bool = False, max_n: int = 4096) -> int:
    def length(n):
        msgs = [
            {"role": "user", "content": make_user_content(n)},
            {"role": "assistant", "content": answer},
        ]
        return _encoded_chat_len(tokenizer, msgs, enable_thinking)

    lo, hi = 0, 1
    while hi < max_n and length(hi) <= seq_len:
        lo, hi = hi, hi * 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if length(mid) <= seq_len:
            lo = mid
        else:
            hi = mid
    return lo


def _get_filler_slice(filler: List[str], rng: random.Random, start: int, end: int) -> List[str]:
    while len(filler) < end:
        filler.append(rng.choice(TOPICS))
    return filler[start:end]


def _scatter_content(intro: str, blocks: List[str], filler: List[str], rng: random.Random,
                     n: int, positions: List[float], question: str) -> str:
    """Place `blocks` at sorted fractional depths `positions` inside `n` filler sentences."""
    cuts = [0] + [max(0, min(n, int(round(n * p)))) for p in positions] + [n]
    for i in range(1, len(cuts)):
        if cuts[i] < cuts[i - 1]:
            cuts[i] = cuts[i - 1]
    parts = [intro]
    for i, blk in enumerate(blocks):
        seg = _get_filler_slice(filler, rng, cuts[i], cuts[i + 1])
        if seg:
            parts.append(" ".join(seg))
        parts.append(blk)
    tail = _get_filler_slice(filler, rng, cuts[-2], cuts[-1])
    if tail:
        parts.append(" ".join(tail))
    parts.append(question)
    return "\n\n".join(parts)


def make_retrieval_text(tokenizer, seq_len: int, rng: random.Random):
    filler = [rng.choice(TOPICS) for _ in range(1600)]

    n_needles = rng.choice([1, 1, 2, 3])
    chosen = rng.sample(ENTITIES, n_needles)
    q_ent = rng.choice(chosen)
    q_fld = rng.choice(FIELDS)

    def rand_code() -> str:
        r = rng.random()
        if r < 0.70:
            return f"{rng.randint(100000, 999999)}"
        if r < 0.88:
            return f"{rng.randint(10000000, 99999999)}"
        return f"{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"

    facts = []
    answer = ""
    for ent in chosen:
        fld = q_fld if ent == q_ent else rng.choice(FIELDS)
        val = rand_code()
        if ent == q_ent:
            answer = val
        style = rng.randint(0, 2)
        if style == 0:
            facts.append(f"[LOG NOTE] The assigned {fld} for project {ent} is: {val}.")
        elif style == 1:
            facts.append(f"[INTERNAL MEMO] Project {ent} uses {fld} {val} for deployment.")
        else:
            facts.append(f'Record({ent}): {fld.replace(" ", "_")} = "{val}";')

    intro = "Read the following technical log carefully."
    question = f"What is the exact {q_fld} for project {q_ent}? Reply with ONLY the value."
    # Scatter needles across the pre-window portion (0.04..0.46) so every needle
    # is strictly outside W=4096 at seq_len=8192 and longer contexts.
    if n_needles == 1:
        positions = [rng.uniform(0.04, 0.44)]
    else:
        base_positions = sorted(rng.uniform(0.04, 0.46) for _ in range(n_needles))
        positions = base_positions

    def content(n: int) -> str:
        return _scatter_content(intro, facts, filler, rng, n, positions, question)

    n = _choose_filler_n(tokenizer, content, answer, seq_len)
    return content(n), answer


def make_var_tracking_text(tokenizer, seq_len: int, rng: random.Random):
    filler = [rng.choice(TOPICS) for _ in range(1600)]
    val = f"{rng.randint(10000, 99999)}"
    n_hops = rng.choice([5, 6, 7])
    prefix = rng.choice(["var_", "v_", "reg_"])
    vnames = [f"{prefix}{k}" for k in range(n_hops)]
    assignments = [f"{vnames[0]} = {val}"] + [f"{vnames[i]} = {vnames[i - 1]}" for i in range(1, n_hops)]
    intro = "Process the following log of variable assignments carefully."
    question = f"What is the final numeric value of {vnames[-1]}? Reply with ONLY the digits."
    # Spread hops across the whole document (like RULER var_tracking) instead of
    # clustering them on one line.
    span_lo = rng.uniform(0.03, 0.08)
    span_hi = rng.uniform(0.75, 0.92)
    step = (span_hi - span_lo) / max(1, n_hops - 1)
    positions = [min(0.95, max(0.02, span_lo + i * step + rng.uniform(-0.25 * step, 0.25 * step))) for i in range(n_hops)]
    positions.sort()

    def content(n: int) -> str:
        return _scatter_content(intro, assignments, filler, rng, n, positions, question)

    n = _choose_filler_n(tokenizer, content, val, seq_len)
    return content(n), val


def make_frequent_key_text(tokenizer, seq_len: int, rng: random.Random):
    filler = [rng.choice(TOPICS) for _ in range(1600)]
    # Same 4-digit width for target and distractors (fixes the 3-vs-4 digit shortcut!).
    target = f"TAG_{rng.randint(1000, 9999)}"
    n_distractors = rng.randint(10, 14)
    distractors = set()
    while len(distractors) < n_distractors:
        d = f"TAG_{rng.randint(1000, 9999)}"
        if d != target:
            distractors.add(d)
    target_count = rng.choice([4, 5, 6])
    events = [target] * target_count + list(distractors)
    rng.shuffle(events)
    blocks = [f"ALERT_CODE={e}" for e in events]
    intro = "Read the following alert log carefully."
    question = "Which ALERT_CODE appears the most times? Reply with ONLY the code."
    # Scatter events across the entire context (like RULER frequent_key).
    m = len(blocks)
    positions = [((i + rng.uniform(0.2, 0.8)) / (m + 0.5)) * 0.94 + 0.03 for i in range(m)]
    positions.sort()

    def content(n: int) -> str:
        return _scatter_content(intro, blocks, filler, rng, n, positions, question)

    n = _choose_filler_n(tokenizer, content, target, seq_len)
    return content(n), target


def make_synthetic_item(tokenizer, task: str, seq_len: int, rng: random.Random, window_size: int):
    if task == "retrieval":
        content, answer = make_retrieval_text(tokenizer, seq_len, rng)
        assistant_weight = 8.0
    elif task == "var_tracking":
        content, answer = make_var_tracking_text(tokenizer, seq_len, rng)
        assistant_weight = 8.0
    elif task == "frequent_key":
        content, answer = make_frequent_key_text(tokenizer, seq_len, rng)
        assistant_weight = 8.0
    else:
        raise ValueError(task)
    msgs = [
        {"role": "user", "content": content},
        {"role": "assistant", "content": answer},
    ]
    return _render_chat_with_weights(
        tokenizer, msgs, seq_len=seq_len, enable_thinking=False,
        window_size=window_size, assistant_weight=assistant_weight,
    )


# ---------------------------------------------------------------------------
# Packed short-doc streams (chat/reasoning/code + FineWeb)
# ---------------------------------------------------------------------------

def _tokenize_doc_spec(tokenizer, msgs, enable_thinking: bool, seq_len: int,
                       assistant_weight: float):
    full_ids = _to_id_list(tokenizer.apply_chat_template(
        msgs, add_generation_prompt=False, enable_thinking=enable_thinking, tokenize=True
    ))
    prefix_ids = _to_id_list(tokenizer.apply_chat_template(
        msgs[:-1], add_generation_prompt=True, enable_thinking=enable_thinking, tokenize=True
    ))
    ans_start = min(len(prefix_ids), len(full_ids))
    if len(full_ids) > seq_len:
        overflow = len(full_ids) - seq_len
        tail_start = max(0, ans_start - 64)
        tail = full_ids[tail_start:]
        if len(tail) >= seq_len:
            cut = len(full_ids) - seq_len
            full_ids = full_ids[cut:]
            ans_start = max(0, ans_start - cut)
        else:
            head_len = seq_len - len(tail)
            full_ids = full_ids[:head_len] + tail
            ans_start = head_len + max(0, ans_start - tail_start)
    if len(full_ids) < 40 or ans_start >= len(full_ids):
        return None
    if len(full_ids) - ans_start < 8:
        return None
    spec = [0.0] * len(full_ids)
    for t in range(len(full_ids)):
        if t == 0:
            spec[t] = 0.0
        elif t >= ans_start:
            spec[t] = float(assistant_weight)
        else:
            spec[t] = -1.0
    return full_ids, spec


def _stream_valid(loader_fn, offset: int, want: int, make_doc):
    raw = offset
    docs = []
    for attempt in range(3):
        try:
            ds = loader_fn()
            if raw > 0:
                new_ds = ds.skip(raw)
                if new_ds is not None:
                    ds = new_ds
            for row in ds:
                raw += 1
                d = make_doc(row)
                if d is not None:
                    docs.append(d)
                    if len(docs) >= want:
                        return docs, raw
            break
        except Exception as e:
            print(f"    [stream warn] attempt {attempt+1}/3 at offset {raw}: {e}", flush=True)
            if attempt < 2:
                time.sleep(3 * (attempt + 1))
    return docs, raw


def _spec_to_pos_weights(spec: List[float], seq_len: int, window_size: int) -> List[float]:
    out = [0.0] * (seq_len - 1)
    for t in range(1, seq_len):
        sp = spec[t]
        if sp == 0.0:
            out[t - 1] = 0.0
        elif sp > 0:
            out[t - 1] = sp
        else:
            out[t - 1] = 1.0 if t >= window_size else 0.5
    return out


def build_packed_short_docs(tokenizer, n_seqs: int, seq_len: int, window_size: int,
                            offsets: dict, rng: random.Random):
    from datasets import load_dataset

    target_tokens = n_seqs * seq_len
    flat_ids: List[int] = []
    flat_spec: List[float] = []

    loaders = {
        "ultrachat": lambda: load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True),
        "openthoughts": lambda: load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True),
        "opencode": lambda: load_dataset("nvidia/OpenCodeReasoning", name="split_0", split="split_0", streaming=True),
    }

    def uc_doc(row):
        msgs = [
            {"role": m["role"], "content": m["content"].strip()}
            for m in row.get("messages", [])
            if m.get("role") in ("user", "assistant", "system")
            and isinstance(m.get("content"), str) and m["content"].strip()
        ]
        if len(msgs) < 2 or msgs[-1]["role"] != "assistant" or len(msgs[-1]["content"]) < 60:
            return None
        return _tokenize_doc_spec(tokenizer, msgs, False, seq_len, 4.0)

    def ot_doc(row):
        convs = row.get("conversations", [])
        if not isinstance(convs, list) or len(convs) < 2:
            return None
        u, a = convs[0].get("value", ""), convs[1].get("value", "")
        if not (isinstance(u, str) and isinstance(a, str) and 40 < len(u) < 4000 and len(a) > 100):
            return None
        use_think = rng.random() < 0.5
        a_clean = a.replace("<|begin_of_thought|>", "").replace("<|end_of_thought|>", "\n\n")
        if not use_think and "<|begin_of_solution|>" in a_clean:
            a_clean = a_clean.split("<|begin_of_solution|>")[-1]
        a_clean = a_clean.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()[:9000]
        msgs = [{"role": "user", "content": u.strip()}, {"role": "assistant", "content": a_clean}]
        return _tokenize_doc_spec(tokenizer, msgs, use_think, seq_len, 3.5)

    def oc_doc(row):
        inp, out = row.get("input", ""), row.get("output", "")
        if not (isinstance(inp, str) and isinstance(out, str) and 30 < len(inp) < 4500 and len(out) > 80):
            return None
        use_think = rng.random() < 0.5
        out_clean = out.strip()[:9000]
        if not use_think and "</think>" in out_clean:
            out_clean = out_clean.split("</think>")[-1].strip()
        elif use_think:
            out_clean = out_clean.replace("<think>", "").replace("</think>", "\n\n").strip()
        if len(out_clean) < 40:
            return None
        msgs = [{"role": "user", "content": inp.strip()}, {"role": "assistant", "content": out_clean}]
        return _tokenize_doc_spec(tokenizer, msgs, use_think, seq_len, 3.5)

    makers = {"ultrachat": uc_doc, "openthoughts": ot_doc, "opencode": oc_doc}
    order = ["ultrachat", "openthoughts", "opencode"]
    idx = 0
    while len(flat_ids) < target_tokens and idx < 1200:
        src = order[idx % 3]
        idx += 1
        docs, new_off = _stream_valid(loaders[src], offsets.get(src, 0), 10, makers[src])
        offsets[src] = new_off
        if not docs:
            continue
        for ids, spec in docs:
            flat_ids.extend(ids)
            flat_spec.extend(spec)
            if len(flat_ids) >= target_tokens:
                break
        print(f"    [packed-short] {src}: total tokens {len(flat_ids)} / {target_tokens}", flush=True)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    seqs, wts = [], []
    for s in range(0, target_tokens, seq_len):
        ids = flat_ids[s:s + seq_len]
        spec = flat_spec[s:s + seq_len]
        real = len(ids)
        if real < seq_len:
            ids = ids + [pad_id] * (seq_len - real)
            spec = spec + [0.0] * (seq_len - real)
        seqs.append(ids)
        wts.append(_spec_to_pos_weights(spec, seq_len, window_size))
        if len(seqs) >= n_seqs:
            break
    while len(seqs) < n_seqs:
        seqs.append([pad_id] * seq_len)
        wts.append([0.0] * (seq_len - 1))
    return seqs, wts


def build_packed_fineweb(tokenizer, n_seqs: int, seq_len: int, window_size: int, offsets: dict):
    from datasets import load_dataset

    target = n_seqs * seq_len
    flat: List[int] = []
    raw = int(offsets.get("fineweb", 0))
    for attempt in range(4):
        try:
            ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            if raw > 0:
                ds = ds.skip(raw)
            for row in ds:
                raw += 1
                txt = row.get("text", "")
                if len(txt) > 500:
                    flat.extend(tokenizer.encode(txt + "\n\n", add_special_tokens=False))
                if len(flat) >= target:
                    break
            break
        except Exception as e:
            print(f"    [fineweb warn] attempt {attempt+1}/4 at offset {raw}: {e}", flush=True)
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    offsets["fineweb"] = raw
    print(f"    [fineweb] tokens {len(flat)} / {target} (raw_offset={raw})", flush=True)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    seqs, wts = [], []
    for s in range(0, target, seq_len):
        ids = flat[s:s + seq_len]
        real = len(ids)
        if real < seq_len:
            ids = ids + [pad_id] * (seq_len - real)
        pw = [0.0] * (seq_len - 1)
        for t in range(1, seq_len):
            if t < real:
                pw[t - 1] = 1.0 if t >= window_size else 0.5
        seqs.append(ids)
        wts.append(pw)
        if len(seqs) >= n_seqs:
            break
    while len(seqs) < n_seqs:
        seqs.append([pad_id] * seq_len)
        wts.append([0.0] * (seq_len - 1))
    return seqs, wts


def _split_counts(n_seqs: int):
    # fractions: packed short 20%, fineweb 15%, retrieval 20%, var 25%, freq 20%
    fracs = [0.20, 0.15, 0.20, 0.25, 0.20]
    counts = [int(round(n_seqs * f)) for f in fracs]
    diff = n_seqs - sum(counts)
    counts[0] += diff
    if n_seqs >= 5:
        for i in range(5):
            counts[i] = max(1, counts[i])
        diff = n_seqs - sum(counts)
        counts[0] += diff
    return counts


def build_round_data(tokenizer, round_idx: int, n_seqs: int, seq_len: int,
                     window_size: int, offsets: dict, seed: int = 1234):
    rng = random.Random(seed + round_idx * 7919 + seq_len * 31)
    n_pack, n_fw, n_ret, n_var, n_freq = _split_counts(n_seqs)
    print(f"  [data] round {round_idx}: n={n_seqs} seq_len={seq_len} "
          f"(packed={n_pack}, fineweb={n_fw}, retrieval={n_ret}, var={n_var}, freq={n_freq})", flush=True)

    all_items: List[Tuple[List[int], List[float]]] = []

    t0 = time.time()
    p_seqs, p_wts = build_packed_short_docs(tokenizer, n_pack, seq_len, window_size, offsets, rng)
    all_items.extend(zip(p_seqs, p_wts))
    print(f"  [data] packed short done ({time.time()-t0:.0f}s)", flush=True)

    t0 = time.time()
    fw_seqs, fw_wts = build_packed_fineweb(tokenizer, n_fw, seq_len, window_size, offsets)
    all_items.extend(zip(fw_seqs, fw_wts))
    print(f"  [data] fineweb done ({time.time()-t0:.0f}s)", flush=True)

    t0 = time.time()
    for _ in range(n_ret):
        all_items.append(make_synthetic_item(tokenizer, "retrieval", seq_len, rng, window_size))
    for _ in range(n_var):
        all_items.append(make_synthetic_item(tokenizer, "var_tracking", seq_len, rng, window_size))
    for _ in range(n_freq):
        all_items.append(make_synthetic_item(tokenizer, "frequent_key", seq_len, rng, window_size))
    print(f"  [data] synthetic tasks done ({time.time()-t0:.0f}s)", flush=True)

    # validate lengths
    for i, (ids, wts) in enumerate(all_items):
        if len(ids) != seq_len or len(wts) != seq_len - 1:
            raise RuntimeError(f"bad item {i}: ids={len(ids)} wts={len(wts)}")

    idxs = list(range(len(all_items)))
    rng.shuffle(idxs)
    seqs = torch.tensor([all_items[i][0] for i in idxs], dtype=torch.long)
    wts = torch.tensor([all_items[i][1] for i in idxs], dtype=torch.float16)
    print(f"  [data] ready: seqs={tuple(seqs.shape)} wts={tuple(wts.shape)}", flush=True)
    return seqs, wts


# ---------------------------------------------------------------------------
# Model / trainables / checkpointing
# ---------------------------------------------------------------------------

def find_ref_modeling_dir() -> Path:
    hits = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Nanbeige--Nanbeige4.3-3B/snapshots/*/modeling_nanbeige.py"))
    if hits:
        return Path(hits[0]).parent
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(
        MODEL_ID, allow_patterns=["modeling_nanbeige.py", "configuration_nanbeige.py", "config.json", "generation_config.json"]
    ))


def load_student(ckpt_dir: Path):
    if (ckpt_dir / "model.safetensors").exists():
        cfg = AutoConfig.from_pretrained(ckpt_dir, trust_remote_code=True)
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
        sd = st_load_file(str(ckpt_dir / "model.safetensors"))
        model.load_state_dict(sd, strict=True)
        del sd
        model = model.to(device="cuda", dtype=torch.bfloat16)
        print(f"  [model] loaded merged checkpoint {ckpt_dir}", flush=True)
    else:
        print(f"  [model] fresh from stock reference {MODEL_ID}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, device_map="cuda",
            trust_remote_code=True, attn_implementation="sdpa",
        )
    return model


def setup_trainables(model: nn.Module, lora_attn_r: int, lora_mlp_r: int):
    cfg = model.model._hybrid_kv_state["config"]
    num_phys = len(model.model.layers)
    global_phys = {slot % num_phys for slot, w in enumerate(cfg.window_sizes) if w is None}
    print(f"  [trainable] full-attn physical layers: {sorted(global_phys)}", flush=True)

    for p in model.parameters():
        p.requires_grad_(False)
    base_params: List[nn.Parameter] = []
    lora_params: List[nn.Parameter] = []

    for li, layer in enumerate(model.model.layers):
        if li in global_phys:
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                lin = getattr(layer.self_attn, n)
                lin.weight.requires_grad_(True)
                base_params.append(lin.weight)
        else:
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                w = LoRALinear(getattr(layer.self_attn, n), r=lora_attn_r, alpha=float(lora_attn_r * 2))
                setattr(layer.self_attn, n, w)
                lora_params.extend([w.lora_A, w.lora_B])
        mr = lora_mlp_r
        for n in ("gate_proj", "up_proj", "down_proj"):
            w = LoRALinear(getattr(layer.mlp, n), r=mr, alpha=float(mr * 2))
            setattr(layer.mlp, n, w)
            lora_params.extend([w.lora_A, w.lora_B])
    for name, mod in model.named_modules():
        if "norm" in name.lower() and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
            mod.weight.requires_grad_(True)
            base_params.append(mod.weight)
    return base_params, lora_params


def save_ckpt_atomic(model, tokenizer, kv_cfg: HybridKVConfig, ckpt_dir: Path, ref_dir: Path, window_size: int):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.config.sliding_window = int(window_size)
    model.config.sliding_window_sink_tokens = kv_cfg.sink_tokens
    model.config.sliding_window_pattern = [w is not None for w in kv_cfg.window_sizes]
    model.config.shared_kv_from = kv_cfg.shared_kv_from
    model.config.hybrid_layer_types = [
        "sliding_attention" if (w is not None and kv_cfg.shared_kv_from[i] is None)
        else ("shared_kv" if kv_cfg.shared_kv_from[i] is not None else "full_attention")
        for i, w in enumerate(kv_cfg.window_sizes)
    ]
    orig_fwd = model.model._orig_forward
    orig_attns = [l.self_attn._orig_forward for l in model.model.layers]
    patched_fwd = model.model.forward
    patched_attns = [l.self_attn.forward for l in model.model.layers]
    model.model.forward = orig_fwd
    for l, oa in zip(model.model.layers, orig_attns):
        l.self_attn.forward = oa

    model.config.save_pretrained(ckpt_dir)
    model.generation_config.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    for fn in ("modeling_nanbeige.py", "configuration_nanbeige.py"):
        src = ref_dir / fn
        if src.exists() and (src.resolve() != (ckpt_dir / fn).resolve()):
            shutil.copy2(src, ckpt_dir / fn)

    tmp_st = ckpt_dir / "model.safetensors.tmp"
    sd = {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in model.state_dict().items()}
    st_save_file(sd, str(tmp_st), metadata={"format": "pt"})
    del sd
    gc.collect()
    tmp_st.chmod(0o644)
    tmp_st.replace(ckpt_dir / "model.safetensors")

    model.model.forward = patched_fwd
    for l, pa in zip(model.model.layers, patched_attns):
        l.self_attn.forward = pa


# ---------------------------------------------------------------------------
# Evaluation (coherent KL + NIAH + multi-needle + synthetic var/freq)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def eval_synthetic_task(model, tokenizer, kv_cfg: HybridKVConfig, task: str,
                        n: int = 4, seq_len: int = 16384, window_size: int = 4096):
    rng = random.Random(910000 + (11 if task == "var_tracking" else 29))
    hits = 0
    details = []
    for i in range(n):
        if task == "var_tracking":
            content, answer = make_var_tracking_text(tokenizer, seq_len, rng)
            max_new = 24
        elif task == "frequent_key":
            content, answer = make_frequent_key_text(tokenizer, seq_len, rng)
            max_new = 24
        else:
            raise ValueError(task)
        pred = generate_chat(model, tokenizer, kv_cfg, content, enable_thinking=False, max_new=max_new)
        ok = answer.lower() in pred.lower()
        hits += int(ok)
        details.append({"expected": answer, "pred": pred[:80], "ok": ok})
    return {"hits": hits, "total": n, "details": details}


def eval_round(model, tokenizer, kv_cfg: HybridKVConfig, coherent_doc: torch.Tensor,
               teacher_coh_lp: torch.Tensor, tag: str, window_size: int,
               full: bool = True) -> dict:
    model.eval()
    model.set_hybrid_kv_config(kv_cfg)
    t0 = time.time()
    coh = eval_nll_and_kl(
        model, coherent_doc, teacher_logprobs_cpu=teacher_coh_lp,
        chunk_size=2048, eval_tail_only=1024, kv_config=kv_cfg,
    )
    print(f"  [EVAL {tag}] coh16K KL={coh['kl']:.4f} top1={coh['top1_agree']*100:.1f}% PPL={coh['ppl']:.2f} ({time.time()-t0:.0f}s)", flush=True)

    out = {"coherent_16k": coh}
    if full:
        n8 = eval_niah(model, tokenizer, 8192, [0.05, 0.20, 0.40, 0.55, 0.70])
        n16 = eval_niah(model, tokenizer, 16384, [0.05, 0.20, 0.40, 0.55, 0.70])
        n32 = eval_niah(model, tokenizer, 32768, [0.10, 0.30, 0.50, 0.70])
        mn16 = eval_multi_needle_16k(model, tokenizer, kv_cfg)
        p8 = _digit_prefix_hits(n8["details"], 3)
        p16 = _digit_prefix_hits(n16["details"], 3)
        p32 = _digit_prefix_hits(n32["details"], 3)
        out.update({
            "niah_8k": {"hits": n8["hits"], "total": 5, "pfx3": p8},
            "niah_16k": {"hits": n16["hits"], "total": 5, "pfx3": p16},
            "niah_32k": {"hits": n32["hits"], "total": 4, "pfx3": p32},
            "niah_total_exact": n8["hits"] + n16["hits"] + n32["hits"],
            "niah_total_pfx3": p8 + p16 + p32,
            "multi_needle_16k": {"hits": mn16["hits"], "total": 3, "matched": mn16["matched"]},
        })
    vt = eval_synthetic_task(model, tokenizer, kv_cfg, "var_tracking", n=4,
                             seq_len=min(16384, 16384), window_size=window_size)
    fk = eval_synthetic_task(model, tokenizer, kv_cfg, "frequent_key", n=4,
                             seq_len=16384, window_size=window_size)
    out["var_tracking_16k"] = vt
    out["frequent_key_16k"] = fk

    if full:
        q_py = generate_chat(model, tokenizer, kv_cfg, "Write a Python one-liner to flatten a nested list of lists, and explain it in one sentence.", False, 100)
        q_json = generate_chat(model, tokenizer, kv_cfg, 'Extract name, age, and city from "Dr. Maya Lin is 34 years old and works in Seattle." Reply with ONLY valid JSON.', False, 64)
        q_math = generate_chat(model, tokenizer, kv_cfg, "What is 17 * 24 + 13? Give the final integer.", True, 160)
        out["qualitative"] = {"python_flatten": q_py[:220], "json_schema": q_json[:220], "math_think": q_math[:260]}

    print(f"  [EVAL {tag}] var={vt['hits']}/{vt['total']} freq={fk['hits']}/{fk['total']}"
          + (f" | NIAH {out['niah_total_exact']}/14 MN16={out['multi_needle_16k']['hits']}/3" if full else "")
          + f" ({time.time()-t0:.0f}s total)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Train + state / progress
# ---------------------------------------------------------------------------

def load_state(state_file: Path) -> dict:
    if state_file.exists():
        return json.loads(state_file.read_text())
    return {
        "next_round": 0,
        "offsets": {"ultrachat": 0, "openthoughts": 0, "opencode": 0, "fineweb": 0},
        "tokens_trained": 0,
        "best_kl": None,
        "best_round": None,
    }


def save_state(state_file: Path, st: dict) -> None:
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2))
    tmp.replace(state_file)


def get_lr(step: int, total_steps: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return peak * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def append_progress(md_path: Path, round_idx: int, state: dict, ev: dict, train_stats: dict, window_size: int):
    if not md_path.exists():
        md_path.write_text(
            "# Research v2 Offline Distillation (fresh from stock)\n\n"
            "| Round | Tokens | Coherent 16K KL | Top-1 | NIAH (8/16/32K) | MN-16K | Var-16K | Freq-16K | Train KL |\n"
            "|---:|---:|---:|---:|---|---:|---:|---:|---:|\n"
        )
    niah = f"{ev.get('niah_8k',{}).get('hits','-')}/5, {ev.get('niah_16k',{}).get('hits','-')}/5, {ev.get('niah_32k',{}).get('hits','-')}/4"
    line = (
        f"| {round_idx} | {state['tokens_trained']/1e6:.2f}M | "
        f"{ev['coherent_16k']['kl']:.4f} | {ev['coherent_16k']['top1_agree']*100:.1f}% | "
        f"{niah} | {ev.get('multi_needle_16k',{}).get('hits','-')}/3 | "
        f"{ev['var_tracking_16k']['hits']}/{ev['var_tracking_16k']['total']} | "
        f"{ev['frequent_key_16k']['hits']}/{ev['frequent_key_16k']['total']} | "
        f"{train_stats['train_kl_mean']:.3f} |\n"
    )
    with md_path.open("a") as f:
        f.write(line)


def run_round(round_idx: int, args, tokenizer, state: dict, coherent_doc, teacher_coh_lp,
              ref_modeling_dir: Path):
    t_round = time.time()
    res_dir = Path(args.results_dir)
    rounds_dir = res_dir / "rounds"
    rounds_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = res_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_live = Path(args.ckpt_live)
    ckpt_best = Path(args.ckpt_best)

    kv_cfg = make_kv_config(window_size=args.window_size, sink_tokens=args.sink_tokens)
    offsets = copy.deepcopy(state["offsets"])

    print(f"\n=== Round {round_idx}: building {args.n_seqs} x {args.seq_len} fresh sequences ===", flush=True)
    t0 = time.time()
    seqs, wts = build_round_data(
        tokenizer, round_idx, args.n_seqs, args.seq_len, args.window_size, offsets,
    )
    print(f"  data build done in {time.time()-t0:.0f}s", flush=True)

    print(f"  Caching teacher top-{args.topk} logprobs for {tuple(seqs.shape)}...", flush=True)
    t0 = time.time()
    t_idx, t_logp, t_rest = build_teacher_cache(seqs, topk=args.topk, lm_chunk=256)
    print(f"  teacher cache done in {time.time()-t0:.0f}s", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    # ---- train student ----
    torch.cuda.empty_cache()
    model = load_student(ckpt_live)
    patch_nanbeige_hybrid_kv(model, kv_cfg)
    base_params, lora_params = setup_trainables(model, args.lora_attn_r, args.lora_mlp_r)
    ntr = sum(p.numel() for p in base_params) + sum(p.numel() for p in lora_params)
    print(f"  trainable params: {ntr/1e6:.1f}M (base/full {sum(p.numel() for p in base_params)/1e6:.1f}M, "
          f"lora {sum(p.numel() for p in lora_params)/1e6:.1f}M)", flush=True)

    import bitsandbytes as bnb
    lr_decay = args.round_decay ** round_idx
    lr_base_peak = max(1.5e-5, args.lr_base * lr_decay)
    lr_lora_peak = max(3.0e-5, args.lr_lora * lr_decay)
    optimizer = bnb.optim.AdamW8bit(
        [
            {"params": base_params, "lr": lr_base_peak},
            {"params": lora_params, "lr": lr_lora_peak},
        ],
        betas=(0.9, 0.95), weight_decay=0.01,
    )
    enable_flex_training_attention(model, args.seq_len)
    model.train()

    n_seqs = seqs.shape[0]
    grad_accum = args.grad_accum
    total_steps = max(1, n_seqs // grad_accum)
    warmup = max(3, int(0.08 * total_steps))
    rng = random.Random(50000 + round_idx * 31)
    order = list(range(n_seqs))
    rng.shuffle(order)
    optimizer.zero_grad(set_to_none=True)

    losses = []
    kl_start = kl_end = 0.0
    t_train = time.time()
    print(f"--- Round {round_idx} training: lr_base={lr_base_peak:.2e} lr_lora={lr_lora_peak:.2e} "
          f"steps={total_steps} grad_accum={grad_accum} ---", flush=True)

    accum_kl = accum_ce = accum_cnt = 0.0
    opt_step = 0
    for micro_idx, si in enumerate(order):
        x = seqs[si:si + 1].cuda()
        targets = x[0, 1:].contiguous()
        h = student_forward_hidden(model, x, kv_cfg)
        kl_v, ce_v = chunked_weighted_kl_ce_backward(
            model.lm_head, h, targets, wts[si],
            t_idx[si], t_logp[si], t_rest[si],
            ce_weight=args.ce_weight, lm_chunk=256, grad_scale=1.0 / grad_accum,
        )
        accum_kl += kl_v
        accum_ce += ce_v
        accum_cnt += 1
        del h, x, targets

        if (micro_idx + 1) % grad_accum == 0 or (micro_idx + 1) == len(order):
            cur_base = get_lr(opt_step, total_steps, lr_base_peak, warmup)
            cur_lora = get_lr(opt_step, total_steps, lr_lora_peak, warmup)
            optimizer.param_groups[0]["lr"] = cur_base
            optimizer.param_groups[1]["lr"] = cur_lora
            torch.nn.utils.clip_grad_norm_(base_params + lora_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            mkl, mce = accum_kl / accum_cnt, accum_ce / accum_cnt
            losses.append({"step": opt_step, "kl": round(mkl, 4), "ce": round(mce, 4)})
            if opt_step == 1:
                kl_start = mkl
            kl_end = mkl
            if opt_step % 2 == 0 or opt_step == 1 or opt_step == total_steps:
                print(f"  [r{round_idx}] step {opt_step:2d}/{total_steps} | KL={mkl:.4f} CE={mce:.4f} "
                      f"lr_base={cur_base:.2e} lr_lora={cur_lora:.2e} "
                      f"({time.time()-t_train:.0f}s)", flush=True)
            accum_kl = accum_ce = accum_cnt = 0.0
    del optimizer
    torch.cuda.empty_cache()
    merge_all_lora(model)

    # ---- eval ----
    do_eval = (not args.skip_eval) and ((round_idx % max(1, args.eval_every)) == 0)
    if do_eval:
        ev = eval_round(model, tokenizer, kv_cfg, coherent_doc, teacher_coh_lp,
                        f"{args.tag}_r{round_idx:03d}", args.window_size, full=not args.smoke)
    else:
        ev = {"skipped": True, "coherent_16k": {"kl": float("nan"), "top1_agree": 0.0}}

    # ---- save ----
    print(f"  saving checkpoint to {ckpt_live}...", flush=True)
    save_ckpt_atomic(model, tokenizer, kv_cfg, ckpt_live, ref_modeling_dir, args.window_size)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    train_stats = {
        "lr_base_peak": lr_base_peak,
        "lr_lora_peak": lr_lora_peak,
        "train_kl_start": round(kl_start, 4),
        "train_kl_end": round(kl_end, 4),
        "train_kl_mean": round(sum(x["kl"] for x in losses[-10:]) / max(1, len(losses[-10:])), 4),
        "elapsed_train_s": round(time.time() - t_train, 1),
        "losses": losses,
    }

    state["offsets"] = offsets
    state["tokens_trained"] += int(seqs.numel())
    if do_eval:
        kl = ev["coherent_16k"]["kl"]
        if state["best_kl"] is None or kl < state["best_kl"]:
            state["best_kl"] = round(kl, 4)
            state["best_round"] = round_idx
            shutil.copytree(ckpt_live, ckpt_best, dirs_exist_ok=True)
            print(f"  new best coherent KL {kl:.4f} -> {ckpt_best}", flush=True)

    report = {
        "round": round_idx,
        "tag": args.tag,
        "seq_len": args.seq_len,
        "window_size": args.window_size,
        "sink_tokens": args.sink_tokens,
        "n_seqs": int(n_seqs),
        "tokens_this_round": int(seqs.numel()),
        "trainable_params": int(ntr),
        "offsets_after": dict(offsets),
        "train": train_stats,
        "eval": ev,
        "elapsed_s": round(time.time() - t_round, 1),
    }
    (rounds_dir / f"round_{round_idx:03d}.json").write_text(json.dumps(report, indent=2))
    if do_eval and not args.smoke:
        append_progress(res_dir / "PROGRESS.md", round_idx, state, ev, train_stats, args.window_size)
    state["next_round"] = round_idx + 1
    save_state(Path(args.state_file), state)
    print(f"=== Round {round_idx} COMPLETE in {time.time()-t_round:.0f}s -> "
          f"tokens={state['tokens_trained']/1e6:.2f}M best_kl={state['best_kl']} ===", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seqs", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=6144)
    ap.add_argument("--window-size", type=int, default=4096)
    ap.add_argument("--sink-tokens", type=int, default=16)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lora-attn-r", type=int, default=160)
    ap.add_argument("--lora-mlp-r", type=int, default=48)
    ap.add_argument("--lr-base", type=float, default=6e-5)
    ap.add_argument("--lr-lora", type=float, default=1.5e-4)
    ap.add_argument("--round-decay", type=float, default=0.92)
    ap.add_argument("--ce-weight", type=float, default=0.10)
    ap.add_argument("--rounds", type=int, default=0, help="number of rounds to run; 0=infinite")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--tag", default="research_8KV_W4096")
    ap.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    ap.add_argument("--ckpt-live", default=str(DEFAULT_LIVE))
    ap.add_argument("--ckpt-best", default=str(DEFAULT_BEST))
    ap.add_argument("--state-file", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny fast config for validation")
    args = ap.parse_args()

    if args.smoke:
        args.n_seqs = 8
        args.seq_len = 1024
        args.window_size = 512
        args.grad_accum = 2
        args.rounds = 1
        args.tag = "research_smoke"
        base = Path(str(args.results_dir) + "_smoke")
        args.results_dir = str(base)
        args.ckpt_live = str(Path(str(args.ckpt_live) + "_smoke"))
        args.ckpt_best = str(Path(str(args.ckpt_best) + "_smoke"))
        args.skip_eval = True
    if args.state_file is None:
        args.state_file = str(Path(args.results_dir) / "state.json")

    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "rounds").mkdir(parents=True, exist_ok=True)
    (res_dir / "tmp").mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False, trust_remote_code=True)

    # Reuse existing coherent 16k teacher logprobs if present (same stock teacher).
    coh_doc = build_coherent_long_doc(tokenizer, 16384)
    old_lp = ROOT / "results" / "tmp" / "teacher_coherent_16k_lp.pt"
    new_lp = res_dir / "tmp" / "teacher_coherent_16k_lp.pt"
    if old_lp.exists() and not new_lp.exists():
        shutil.copy2(old_lp, new_lp)
    if new_lp.exists():
        teacher_coh_lp = torch.load(new_lp, weights_only=True)
    else:
        teacher = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, attn_implementation="sdpa"
        ).eval()
        patch_nanbeige_hybrid_kv(teacher, HybridKVConfig.all_global())
        _, teacher_coh_lp = eval_nll_and_kl(teacher, coh_doc, None, chunk_size=2048, eval_tail_only=1024)
        torch.save(teacher_coh_lp, new_lp)
        del teacher
        gc.collect()
        torch.cuda.empty_cache()

    ref_modeling_dir = find_ref_modeling_dir()
    state = load_state(Path(args.state_file))
    rounds_done = 0
    while True:
        if args.rounds > 0 and rounds_done >= args.rounds:
            print(f"finished requested {args.rounds} rounds", flush=True)
            break
        round_idx = state["next_round"]
        try:
            run_round(round_idx, args, tokenizer, state, coh_doc, teacher_coh_lp, ref_modeling_dir)
            rounds_done += 1
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"!!! Round {round_idx} failed: {e}", flush=True)
            torch.cuda.empty_cache()
            gc.collect()
            # Exit non-zero so systemd restarts a clean process (no leaked
            # CUDA tensors held by tracebacks). State offsets are only saved
            # at round completion, so the same round is retried deterministically.
            sys.exit(1)


if __name__ == "__main__":
    main()
