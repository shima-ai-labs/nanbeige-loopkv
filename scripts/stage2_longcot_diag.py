#!/usr/bin/env python3
"""Fast diagnostic suite for Nanbeige4.3-3B-SWA (before/after Stage 2).

Runs on A100 80GB in ~6-10 min:
  1. Token-counted RULER at EXACT tokenized lengths (32768, 65536, 131072),
     max_new=256 (fixes the old 4.2 chars/tok and max_new=96 bugs!).
  2. GPQA-Diamond thinking probe (official Idavidrein/gpqa, limit=32,
     max_tokens=16384, temp=0.6, top_p=0.95, top_k=20, B=32) measuring:
       - overall acc, finished-only acc, truncation rate
       - verbatim rep_loops count
       - prompt_forgot count ("user's message" / "original problem")

Usage:
  python3 -u scripts/stage2_longcot_diag.py \
    --model-dir /workspace/nanbeige_a100_250M/final_model \
    --out /workspace/nanbeige_a100_250M/diag_before_stage2.json \
    --hf-token-file /root/.hf_token
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hybrid_kv import HybridKVConfig, HybridSlidingCache, patch_nanbeige_hybrid_kv

FILLERS = [
    "Distributed consensus nodes exchange heartbeat messages across racks to detect transient packet drops before initiating leader election.",
    "Oceanographic buoys record salinity gradients and surface wind vectors to validate coupled atmosphere-ocean forecast simulations.",
    "Industrial robotics cells combine vision pose estimation with compliant torque control for precision fastener insertion tasks.",
    "Historical archivists digitized municipal zoning ledgers, indexing parcel boundaries against early railway right-of-way surveys.",
    "Semiconductor metrology teams measure thin-film thickness uniformity across wafer edges using spectroscopic ellipsometry sweeps.",
    "Urban forestry analysts monitor canopy density and soil compaction near stormwater bioswales during multi-year drought cycles.",
    "Biochemical assays track enzyme reaction kinetics across pH buffers to characterize competitive inhibitor binding affinities.",
    "Avionics verification engineers replay recorded bus telemetry through hardware-in-the-loop simulators under fault-injection schedules.",
]


def _make_exact_ruler_prompt(tok, task: str, target_tok: int, seed: int) -> Tuple[str, str, int]:
    """Build a RULER prompt sized to ACTUAL tokenized length ~= target_tok."""
    rng = random.Random(seed)
    if task == "multi_needle":
        vals = [f"{rng.randint(100000, 999999)}" for _ in range(4)]
        tags = ["ALPHA", "BRAVO", "CHARLIE", "DELTA"]
        facts = [f"PASSKEY_{t} = {v}" for t, v in zip(tags, vals)]
        q_idx = rng.randint(0, 3)
        q = f"What is the exact value of PASSKEY_{tags[q_idx]}? Reply with ONLY the 6 digits."
        ans = vals[q_idx]
        positions = [0.08, 0.30, 0.55, 0.78]
    elif task == "var_tracking":
        ans = f"{rng.randint(10000, 99999)}"
        vn = [f"reg_{i}" for i in range(6)]
        facts = [f"{vn[0]} = {ans}"] + [f"{vn[i]} = {vn[i-1]}" for i in range(1, 6)]
        q = f"What is the final numeric value of {vn[-1]}? Reply with ONLY the digits."
        positions = [0.06, 0.22, 0.38, 0.54, 0.70, 0.86]
    elif task == "frequent_key":
        ans = f"TAG_{rng.randint(1000, 9999)}"
        dists = set()
        while len(dists) < 12:
            d = f"TAG_{rng.randint(1000, 9999)}"
            if d != ans:
                dists.add(d)
        events = [ans] * 5 + list(dists)
        rng.shuffle(events)
        facts = [f"ALERT_CODE={e}" for e in events]
        q = "Which ALERT_CODE appears the most times? Reply with ONLY the code."
        positions = [(i + 0.5) / len(facts) * 0.90 + 0.05 for i in range(len(facts))]
    else:
        raise ValueError(task)

    # Measure average tokens/filler sentence once
    sample_block = " ".join(rng.choice(FILLERS) for _ in range(40))
    toks_per_sent = max(8.0, len(tok.encode(sample_block, add_special_tokens=False)) / 40.0)
    n_sents = max(50, int((target_tok - 200) / toks_per_sent))

    def build(n: int) -> str:
        cuts = [0] + [max(0, min(n, int(round(n * p)))) for p in positions] + [n]
        for i in range(1, len(cuts)):
            if cuts[i] < cuts[i - 1]:
                cuts[i] = cuts[i - 1]
        parts = ["Read the following technical log carefully."]
        for i, f in enumerate(facts):
            seg = [FILLERS[(i * 7 + j) % len(FILLERS)] for j in range(cuts[i], cuts[i + 1])]
            if seg:
                parts.append(" ".join(seg))
            parts.append(f)
        tail = [FILLERS[j % len(FILLERS)] for j in range(cuts[-2], cuts[-1])]
        if tail:
            parts.append(" ".join(tail))
        parts.append(q)
        return "\n\n".join(parts)

    # 1 adjustment pass for tight exact token count
    text = build(n_sents)
    got = len(tok.encode(text, add_special_tokens=False))
    if abs(got - target_tok) > 512:
        n_sents = max(50, int(n_sents * (target_tok - 160) / max(1, got)))
        text = build(n_sents)
        got = len(tok.encode(text, add_special_tokens=False))
    return text, ans, got


def _generate_chunked(model, tok, kv_cfg, prompt_text: str, max_new: int = 256, chunk_size: int = 1024) -> Tuple[str, int]:
    ids = tok.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        add_generation_prompt=True, enable_thinking=False, tokenize=True,
    )
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    elif isinstance(ids, dict):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    ids = [int(x) for x in ids]
    eos = tok.eos_token_id
    cache = HybridSlidingCache(kv_cfg)
    gen = []
    with torch.inference_mode():
        for s in range(0, len(ids), chunk_size):
            ch = torch.tensor([ids[s:s + chunk_size]], device="cuda", dtype=torch.long)
            out = model(input_ids=ch, past_key_values=cache, use_cache=True)
        lg = out.logits[:, -1, :]
        for _ in range(max_new):
            tid = int(lg.argmax(dim=-1).item())
            if eos is not None and tid == eos:
                break
            gen.append(tid)
            out = model(input_ids=torch.tensor([[tid]], device="cuda", dtype=torch.long), past_key_values=cache, use_cache=True)
            lg = out.logits[:, -1, :]
    del cache
    return tok.decode(gen, skip_special_tokens=True).strip(), len(ids)


def _apply_rotary(q, k, cos, sin):
    def _rot(x):
        h = x.shape[-1] // 2
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)
    cos = cos.unsqueeze(1); sin = sin.unsqueeze(1)
    return (q * cos) + (_rot(q) * sin), (k * cos) + (_rot(k) * sin)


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


def _run_gpqa_probe(model, cfg, tok, hf_tok: Optional[str], limit: int = 32, max_tokens: int = 16384, seed: int = 202601):
    """Batched B=limit CUDAGraph + cuDNN GPQA-Diamond thinking probe."""
    from datasets import load_dataset
    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train", token=hf_tok or None)
    letters = ["A", "B", "C", "D"]
    rows = []
    for i, r in enumerate(ds):
        ch = [("c", str(r["Correct Answer"]).strip()), ("w", str(r["Incorrect Answer 1"]).strip()),
              ("w", str(r["Incorrect Answer 2"]).strip()), ("w", str(r["Incorrect Answer 3"]).strip())]
        random.Random(seed + i).shuffle(ch)
        gi = next(j for j, (k, _) in enumerate(ch) if k == "c")
        q = str(r["Question"]).strip() + "\n\n" + "\n".join(f"{letters[j]}. {t}" for j, (_, t) in enumerate(ch))
        q += "\n\nSolve carefully and put your final choice letter (A, B, C, or D) inside \\boxed{}."
        rows.append((i, q, letters[gi]))
    rows = rows[:limit]
    pids = []
    for _, q, _ in rows:
        ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, enable_thinking=True, tokenize=True)
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        elif isinstance(ids, dict):
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        pids.append([int(x) for x in ids])

    B = len(rows)
    lens = [len(x) for x in pids]
    max_len = max(lens)
    pad_lens = [max_len - l for l in lens]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    eos = tok.eos_token_id

    # Restore unpatched inner forward for direct fast graph loop
    inner = model.model
    layers = list(inner.layers)
    num_phys = len(layers)
    num_loops = int(getattr(cfg, "num_loops", 2))
    n_slots = num_phys * num_loops
    Hkv = int(cfg.num_key_value_heads)
    D = int(cfg.head_dim)
    shared = list(cfg.shared_kv_from)
    is_slide = list(cfg.sliding_window_pattern)
    sources = {s for s in shared if s is not None}
    real_w = int(cfg.sliding_window)
    real_s = int(cfg.sliding_window_sink_tokens)
    recent_len = max(1, real_w - real_s)
    keep_sink = real_s + max(pad_lens)
    slide_cap = ((max(keep_sink + recent_len, max_len) + 63) // 64) * 64
    glob_cap = ((max_len + max_tokens + 64 + 2047) // 2048) * 2048

    pad_col = torch.tensor(pad_lens, device="cuda", dtype=torch.long).view(B, 1)
    k_buf = [None if shared[s] is not None else torch.zeros((B, Hkv, slide_cap if is_slide[s] else glob_cap, D), dtype=torch.bfloat16, device="cuda") for s in range(n_slots)]
    v_buf = [None if shared[s] is not None else torch.zeros((B, Hkv, slide_cap if is_slide[s] else glob_cap, D), dtype=torch.bfloat16, device="cuda") for s in range(n_slots)]
    pos_slide = torch.full((slide_cap,), -1, dtype=torch.long, device="cuda")
    pos_glob = torch.full((glob_cap,), -1, dtype=torch.long, device="cuda")
    m_slide = torch.zeros((B, 1, 1, slide_cap), dtype=torch.bool, device="cuda")
    m_glob = torch.zeros((B, 1, 1, glob_cap), dtype=torch.bool, device="cuda")
    m_g2s = torch.zeros((B, 1, 1, glob_cap), dtype=torch.bool, device="cuda")

    inp = torch.full((B, max_len), pad_id, dtype=torch.long, device="cuda")
    pos_ids = torch.zeros((B, max_len), dtype=torch.long, device="cuda")
    for b, s in enumerate(pids):
        p = pad_lens[b]
        inp[b, p:] = torch.tensor(s, dtype=torch.long, device="cuda")
        pos_ids[b, p:] = torch.arange(len(s), dtype=torch.long, device="cuda")

    # Prefill
    qp = torch.arange(max_len, device="cuda", dtype=torch.long)
    pos_slide[:max_len].copy_(qp); pos_glob[:max_len].copy_(qp)
    pad_4d = pad_col.view(B, 1, 1, 1)
    qpv = qp.view(1, 1, max_len, 1); kpv = qp.view(1, 1, 1, max_len)
    base_m = ((kpv <= qpv) & (kpv >= pad_4d)) | ((~(qpv >= pad_4d)) & (kpv == qpv))
    slide_pf = base_m & ((kpv > (qpv - recent_len)) | ((kpv >= pad_4d) & (kpv < (pad_4d + real_s)))) | ((~(qpv >= pad_4d)) & (kpv == qpv))

    with torch.inference_mode():
        h = inner.embed_tokens(inp)
        sh_kv = {}
        for li in range(num_loops):
            for pi, dl in enumerate(layers):
                sl = li * num_phys + pi
                nh = dl.input_layernorm(h); sa = dl.self_attn
                q = sa.q_proj(nh).view(B, max_len, sa.num_heads, D).transpose(1, 2)
                cos, sin = sa.rotary_emb(q, pos_ids)
                src = shared[sl]
                if src is not None:
                    qr = _apply_rotary(q, q[:, :1], cos, sin)[0]; ka, va = sh_kv[src]
                else:
                    k = sa.k_proj(nh).view(B, max_len, Hkv, D).transpose(1, 2)
                    v = sa.v_proj(nh).view(B, max_len, Hkv, D).transpose(1, 2)
                    qr, kr = _apply_rotary(q, k, cos, sin)
                    k_buf[sl][:, :, :max_len].copy_(kr); v_buf[sl][:, :, :max_len].copy_(v)
                    ka, va = k_buf[sl][:, :, :max_len], v_buf[sl][:, :, :max_len]
                    if sl in sources: sh_kv[sl] = (ka, va)
                kvs = src if src is not None else sl
                msk = slide_pf if (is_slide[kvs] or is_slide[sl]) else base_m
                with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                    ao = F.scaled_dot_product_attention(qr, ka, va, attn_mask=msk, is_causal=False, enable_gqa=True)
                h = h + sa.o_proj(ao.transpose(1, 2).contiguous().view(B, max_len, sa.num_heads * D))
                h = h + dl.mlp(dl.post_attention_layernorm(h))
            h = inner.norm(h)
        logits = model.lm_head(h[:, -1:, :]).squeeze(1)

    def _dec(in_t, po_t, qp_t, wg_t, ws_t):
        pos_glob.index_copy_(0, wg_t, qp_t); pos_slide.index_copy_(0, ws_t, qp_t)
        pg = pos_glob.view(1, -1); ps = pos_slide.view(1, -1)
        m_glob.copy_((pg >= pad_col).view(B, 1, 1, -1))
        m_g2s.copy_(((pg >= pad_col) & ((pg < (pad_col + real_s)) | (pg > (qp_t - recent_len)))).view(B, 1, 1, -1))
        m_slide.copy_(((ps >= pad_col) & ((ps < (pad_col + real_s)) | (ps > (qp_t - recent_len)))).view(B, 1, 1, -1))
        hx = inner.embed_tokens(in_t)
        sh = {}
        for li in range(num_loops):
            for pi, dl in enumerate(layers):
                sl = li * num_phys + pi
                nh = dl.input_layernorm(hx); sa = dl.self_attn
                q = sa.q_proj(nh).view(B, 1, sa.num_heads, D).transpose(1, 2)
                cos, sin = sa.rotary_emb(q, po_t)
                src = shared[sl]
                if src is not None:
                    qr = _apply_rotary(q, q, cos, sin)[0]; ka, va = sh[src]
                else:
                    k = sa.k_proj(nh).view(B, 1, Hkv, D).transpose(1, 2)
                    v = sa.v_proj(nh).view(B, 1, Hkv, D).transpose(1, 2)
                    qr, kr = _apply_rotary(q, k, cos, sin)
                    wi = ws_t if is_slide[sl] else wg_t
                    k_buf[sl].index_copy_(2, wi, kr); v_buf[sl].index_copy_(2, wi, v)
                    ka, va = k_buf[sl], v_buf[sl]
                    if sl in sources: sh[sl] = (ka, va)
                kvs = src if src is not None else sl
                msk = m_slide if is_slide[kvs] else (m_g2s if is_slide[sl] else m_glob)
                with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                    ao = F.scaled_dot_product_attention(qr, ka, va, attn_mask=msk, is_causal=False, enable_gqa=True)
                hx = hx + sa.o_proj(ao.transpose(1, 2).contiguous().view(B, 1, sa.num_heads * D))
                hx = hx + dl.mlp(dl.post_attention_layernorm(hx))
            hx = inner.norm(hx)
        return model.lm_head(hx[:, -1:, :]).squeeze(1)

    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    gen = [[] for _ in range(B)]
    fin = [False] * B
    n_pos = torch.tensor(lens, device="cuda", dtype=torch.long).unsqueeze(1)
    g = None
    st_i = st_p = st_q = st_wg = st_ws = st_lg = None
    t0 = time.perf_counter()

    def sample(lg_bv):
        lg = lg_bv.float() / 0.6
        kv = torch.topk(lg, 20, dim=-1).values[:, -1:]
        lg = lg.masked_fill(lg < kv, float("-inf"))
        pr = torch.softmax(lg, dim=-1)
        sp, si = torch.sort(pr, descending=True, dim=-1)
        sp = sp.masked_fill((torch.cumsum(sp, dim=-1) - sp) > 0.95, 0.0)
        sp = sp / sp.sum(dim=-1, keepdim=True)
        return si.gather(-1, torch.multinomial(sp, 1)).squeeze(-1)

    with torch.inference_mode():
        for step in range(max_tokens):
            nxt = sample(logits)
            nc = nxt.tolist()
            all_d = True
            for b in range(B):
                if not fin[b]:
                    gen[b].append(int(nc[b]))
                    if eos is not None and nc[b] == eos:
                        fin[b] = True
                    else:
                        all_d = False
            if all_d:
                break
            wp = max_len + step
            ws = wp if wp < keep_sink else (keep_sink + ((wp - keep_sink) % recent_len))
            if g is None:
                st_i = nxt.unsqueeze(1).clone(); st_p = n_pos.clone()
                st_q = torch.tensor([wp], device="cuda", dtype=torch.long)
                st_wg = torch.tensor([wp], device="cuda", dtype=torch.long)
                st_ws = torch.tensor([ws], device="cuda", dtype=torch.long)
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    _ = _dec(st_i, st_p, st_q, st_wg, st_ws)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    st_lg = _dec(st_i, st_p, st_q, st_wg, st_ws)
                g.replay(); logits = st_lg
            else:
                st_i.copy_(nxt.unsqueeze(1)); st_p.copy_(n_pos)
                st_q.fill_(wp); st_wg.fill_(wp); st_ws.fill_(ws)
                g.replay(); logits = st_lg
            n_pos = n_pos + 1

    dt = time.perf_counter() - t0
    del k_buf, v_buf, g
    torch.cuda.empty_cache()
    details = []
    ok_all = ok_fin = n_fin = n_trunc = n_rep = n_forgot = 0
    for b, (idx, _, gold) in enumerate(rows):
        txt = tok.decode(gen[b], skip_special_tokens=True)
        pred = _extract_choice(txt)
        ok = (pred == gold)
        tr = (not fin[b]) and len(gen[b]) >= max_tokens
        tail = txt[-240:]
        rep = tr and any(tail.count(tail[i:i + 20]) >= 3 for i in range(0, max(0, len(tail) - 20), 4))
        forgot = tr and len(gen[b]) >= 4096 and any(k in txt[-600:].lower() for k in ["user's message", "user message", "original problem statement", "original problem"])
        ok_all += int(ok); n_trunc += int(tr); n_rep += int(rep); n_forgot += int(forgot)
        if not tr:
            n_fin += 1; ok_fin += int(ok)
        details.append({"idx": idx, "gold": gold, "pred": pred, "ok": ok, "truncated": tr, "rep_loop": rep, "prompt_forgot": forgot, "tokens": len(gen[b])})
    return {
        "total": B, "correct": ok_all, "acc": ok_all / B,
        "finished": n_fin, "finished_correct": ok_fin, "finished_acc": (ok_fin / n_fin) if n_fin else 0.0,
        "truncated": n_trunc, "trunc_rate": n_trunc / B,
        "rep_loops": n_rep, "prompt_forgot": n_forgot,
        "elapsed_s": round(dt, 1),
        "details": details,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hf-token-file", default="/root/.hf_token")
    ap.add_argument("--gpqa-limit", type=int, default=32)
    ap.add_argument("--gpqa-max-tokens", type=int, default=16384)
    ap.add_argument("--ruler-lens", default="32768,65536,131072")
    ap.add_argument("--ruler-trials", type=int, default=2)
    ap.add_argument("--override-sink", type=int, default=-1)
    ap.add_argument("--skip-gpqa", action="store_true")
    args = ap.parse_args()

    from safetensors.torch import load_file as st_load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    m_dir = Path(args.model_dir)
    cfg = AutoConfig.from_pretrained(m_dir, trust_remote_code=True)
    if args.override_sink >= 0:
        cfg.sliding_window_sink_tokens = int(args.override_sink)
    tok = AutoTokenizer.from_pretrained(m_dir, use_fast=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    model.load_state_dict(st_load_file(str(m_dir / "model.safetensors")), strict=True)
    model = model.to("cuda", torch.bfloat16).eval()

    kv_cfg = HybridKVConfig(
        window_sizes=[int(cfg.sliding_window) if f else None for f in cfg.sliding_window_pattern],
        sink_tokens=int(cfg.sliding_window_sink_tokens),
        shared_kv_from=list(cfg.shared_kv_from),
    )

    out_obj: dict = {
        "model_dir": str(m_dir),
        "sliding_window": int(cfg.sliding_window),
        "sink_tokens": int(cfg.sliding_window_sink_tokens),
    }

    # 1. GPQA probe BEFORE patch_nanbeige_hybrid_kv (uses direct fast CUDAGraph loop)
    if not args.skip_gpqa:
        hf_tok = os.environ.get("HF_TOKEN", "").strip()
        if not hf_tok and args.hf_token_file and Path(args.hf_token_file).exists():
            hf_tok = Path(args.hf_token_file).read_text().strip()
        print(f"[diag] running GPQA-Diamond thinking probe (n={args.gpqa_limit}, max_tok={args.gpqa_max_tokens})...", flush=True)
        out_obj["gpqa"] = _run_gpqa_probe(model, cfg, tok, hf_tok, limit=args.gpqa_limit, max_tokens=args.gpqa_max_tokens)
        g = out_obj["gpqa"]
        print(f"[diag] GPQA: {g['correct']}/{g['total']} ({100*g['acc']:.1f}%) | fin={g['finished_correct']}/{g['finished']} | trunc={g['truncated']} ({100*g['trunc_rate']:.1f}%) | rep={g['rep_loops']} forgot={g['prompt_forgot']} | {g['elapsed_s']}s", flush=True)

    # 2. Token-counted RULER (32K / 64K / 128K exact tokens, max_new=256)
    patch_nanbeige_hybrid_kv(model, kv_cfg)
    ruler_res = {}
    for target in [int(x) for x in args.ruler_lens.split(",") if x.strip()]:
        bucket = {}
        for task in ("multi_needle", "var_tracking", "frequent_key"):
            hits = 0
            tok_lens = []
            for t in range(args.ruler_trials):
                prompt, ans, got_tok = _make_exact_ruler_prompt(tok, task, target, seed=1000 * target + 31 * t + len(task))
                pred, prompt_tok = _generate_chunked(model, tok, kv_cfg, prompt, max_new=256, chunk_size=256)
                ok = ans in pred
                hits += int(ok)
                tok_lens.append(prompt_tok)
                print(f"  [ruler {target//1024}K] {task}#{t}: ok={ok} prompt_tok={prompt_tok} ans={ans} pred={pred[:48]!r}", flush=True)
            bucket[task] = {"acc": hits / args.ruler_trials, "hits": hits, "trials": args.ruler_trials, "avg_tok": int(sum(tok_lens) / len(tok_lens))}
        bucket["avg"] = sum(bucket[t]["acc"] for t in ("multi_needle", "var_tracking", "frequent_key")) / 3.0
        ruler_res[str(target)] = bucket
        print(f"[diag] RULER {target//1024}K avg={100*bucket['avg']:.1f}%", flush=True)
    out_obj["ruler_exact"] = ruler_res

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2))
    print(f"[diag] saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
