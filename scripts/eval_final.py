#!/usr/bin/env python3
"""Side-by-side evaluation: stock vs 10G_loopshare_8KV (W=2048/4096) vs 10G_loopshare_4KV (W=2048/4096).

Evaluates:
  - 16K PPL & NLL (tail-1K on held-out WikiText test + transformers code)
  - NIAH 8K (5 depths), 16K (5 depths), 32K (4 depths) — exact 6/6 AND >=3-digit prefix recall
  - Multi-needle 16K (3 distinct facts in one 16K document, all strictly >2048 tokens before query)
  - 4 qualitative prompts (Python coding, math reasoning with enable_thinking=True, JSON tool output, summary)
  - Exact measured BF16 KV cache MiB @ 8K, 16K, 32K
"""

from __future__ import annotations

import gc
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import torch
from safetensors.torch import load_file as st_load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hybrid_kv import HybridKVConfig, HybridSlidingCache, patch_nanbeige_hybrid_kv
from profile_kv import build_eval_tokens, build_haystack_sentences, eval_niah, eval_nll_and_kl

MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
OUT_JSON = ROOT / "results" / "final_eval.json"


def _digit_prefix_hits(details: List[dict], k: int = 3) -> int:
    hits = 0
    for row in details:
        exp = row["expected"]
        pred = "".join(ch for ch in row["pred"] if ch.isdigit())
        if len(pred) >= k and pred[:k] == exp[:k]:
            hits += 1
    return hits


@torch.inference_mode()
def generate_chat(model, tokenizer, kv_cfg: HybridKVConfig, user_prompt: str, enable_thinking: bool = False, max_new: int = 128) -> str:
    msgs = [{"role": "user", "content": user_prompt}]
    ids = tokenizer.apply_chat_template(
        msgs, add_generation_prompt=True, enable_thinking=enable_thinking, return_tensors="pt"
    )
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    ids = ids.long().cuda()
    cache = HybridSlidingCache(kv_cfg)
    model.set_hybrid_kv_config(kv_cfg)
    T = ids.shape[1]
    for s in range(0, T, 2048):
        out = model.model(input_ids=ids[:, s : min(T, s + 2048)], past_key_values=cache, use_cache=True)
    nxt = model.lm_head(out.last_hidden_state[:, -1:, :]).argmax(-1)
    gen = [int(nxt.item())]
    eos = tokenizer.eos_token_id
    for _ in range(max_new - 1):
        out = model.model(input_ids=nxt, past_key_values=cache, use_cache=True)
        nxt = model.lm_head(out.last_hidden_state[:, -1:, :]).argmax(-1)
        tid = int(nxt.item())
        gen.append(tid)
        if tid == eos:
            break
    del cache
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


@torch.inference_mode()
def eval_multi_needle_16k(model, tokenizer, kv_cfg: HybridKVConfig) -> dict:
    rng = random.Random(202601)
    sents = build_haystack_sentences()
    facts = [("North Wing", "482917"), ("South Vault", "739204"), ("East Relay", "615832")]
    parts = []
    for name, code in facts:
        parts.append(" ".join(rng.choice(sents) for _ in range(110)))
        parts.append(f" [SECURITY LOG] The access code for {name} is {code}. ")
    parts.append(" ".join(rng.choice(sents) for _ in range(320)))
    doc = " ".join(parts)
    prompt = (
        f"Read the document carefully.\n\n{doc}\n\n"
        "List the exact six-digit access codes for North Wing, South Vault, and East Relay."
    )
    ans = generate_chat(model, tokenizer, kv_cfg, prompt, enable_thinking=False, max_new=80)
    matched = [code for _, code in facts if code in ans]
    return {"hits": len(matched), "total": 3, "matched": matched, "response": ans[:240]}


def load_model_and_cfg(label: str, ckpt_dir: str | None, override_window: int | None = None):
    if ckpt_dir is None:
        tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, attn_implementation="sdpa"
        ).eval()
        kv_cfg = HybridKVConfig.all_global()
    else:
        p = Path(ckpt_dir)
        cfg = AutoConfig.from_pretrained(p, trust_remote_code=True)
        tok = AutoTokenizer.from_pretrained(p, use_fast=False, trust_remote_code=True)
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
        sd = st_load_file(str(p / "model.safetensors"))
        model.load_state_dict(sd, strict=True)
        del sd
        model = model.to(device="cuda", dtype=torch.bfloat16).eval()
        w = override_window if override_window is not None else cfg.sliding_window
        kv_cfg = HybridKVConfig(
            window_sizes=[w if flag else None for flag in cfg.sliding_window_pattern],
            sink_tokens=cfg.sliding_window_sink_tokens,
            shared_kv_from=cfg.shared_kv_from,
        )
    patch_nanbeige_hybrid_kv(model, kv_cfg)
    return model, tok, kv_cfg


def main() -> None:
    targets = [
        ("stock_full_8KV", None, None),
        ("10G_loopshare_8KV_W2048", str(ROOT / "checkpoints" / "10G_loopshare_8KV_best"), 2048),
        ("10G_loopshare_8KV_W4096", str(ROOT / "checkpoints" / "10G_loopshare_8KV_best"), 4096),
        ("10G_loopshare_4KV_W2048", str(ROOT / "checkpoints" / "10G_loopshare_4KV_best"), 2048),
        ("10G_loopshare_4KV_W4096", str(ROOT / "checkpoints" / "10G_loopshare_4KV_best"), 4096),
    ]
    qual_prompts = [
        ("python_flatten", "Write a Python one-liner to flatten a nested list of lists, and explain it in one sentence.", False, 100),
        ("json_schema", 'Extract name, age, and city from "Dr. Maya Lin is 34 years old and works in Seattle." Reply with ONLY valid JSON.', False, 64),
        ("math_think", "What is 17 * 24 + 13? Give the final integer.", True, 192),
    ]

    all_out: Dict[str, dict] = {}
    for label, ckpt_dir, win in targets:
        if ckpt_dir is not None and not (Path(ckpt_dir) / "model.safetensors").exists():
            print(f"[skip] {label}: checkpoint not found at {ckpt_dir}")
            continue
        print(f"\n==================== {label} ====================")
        model, tok, kv_cfg = load_model_and_cfg(label, ckpt_dir, override_window=win)
        tokens_16k = build_eval_tokens(tok, 16384)
        m16 = eval_nll_and_kl(model, tokens_16k, teacher_logprobs_cpu=None, chunk_size=2048, eval_tail_only=1024, kv_config=kv_cfg)
        if isinstance(m16, tuple):
            m16 = m16[0]
        n8 = eval_niah(model, tok, 8192, [0.05, 0.20, 0.40, 0.55, 0.70])
        n16 = eval_niah(model, tok, 16384, [0.05, 0.20, 0.40, 0.55, 0.70])
        n32 = eval_niah(model, tok, 32768, [0.10, 0.30, 0.50, 0.70])
        mn16 = eval_multi_needle_16k(model, tok, kv_cfg)
        stats = kv_cfg.summary_stats(num_kv_heads=model.config.num_key_value_heads, head_dim=model.config.head_dim)

        p8 = _digit_prefix_hits(n8["details"], 3)
        p16 = _digit_prefix_hits(n16["details"], 3)
        p32 = _digit_prefix_hits(n32["details"], 3)
        print(f"  16K PPL={m16['ppl']:.3f} | KV@512K(q4)={stats['q4_0_gib_512k']:.2f}G | KV@32K(bf16)={n32['kv_mib']:.1f} MiB")
        print(f"  NIAH 8K ={n8['hits']}/5 (pfx3={p8}/5) | 16K={n16['hits']}/5 (pfx3={p16}/5) | 32K={n32['hits']}/4 (pfx3={p32}/4)")
        print(f"  Multi-Needle 16K: {mn16['hits']}/3 -> {mn16['response']!r}")

        quals = {}
        for qname, qtext, ethink, mnew in qual_prompts:
            resp = generate_chat(model, tok, kv_cfg, qtext, enable_thinking=ethink, max_new=mnew)
            quals[qname] = resp
            print(f"  [{qname}]: {resp[:160]!r}")

        all_out[label] = {
            "eval_16k_tail1k": m16,
            "niah_8k": n8,
            "niah_16k": n16,
            "niah_32k": n32,
            "prefix3_hits": {"8k": p8, "16k": p16, "32k": p32},
            "multi_needle_16k": mn16,
            "qualitative": quals,
            "kv_stats": stats,
            "num_key_value_heads": model.config.num_key_value_heads,
        }
        del model
        gc.collect()
        torch.cuda.empty_cache()

    OUT_JSON.write_text(json.dumps(all_out, indent=2))
    print(f"\nSaved final eval report: {OUT_JSON}")


if __name__ == "__main__":
    main()
