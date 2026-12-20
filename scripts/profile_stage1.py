#!/usr/bin/env python3
"""Stage 1 profiling & ablation harness for Nanbeige4.3-3B hybrid sliding KV.

Phases:
  0. Parity check: verify patched `all_global` (both use_cache=False and chunked
     HybridSlidingCache) matches stock NanbeigeForCausalLM logits and enforces
     exact bounded KV cache sizes on sliding layers.
  1. Baseline full-KV evaluation:
       - Long-context NLL / PPL at 8K and 16K on real technical/prose text
       - Needle-in-a-Haystack (NIAH) at 8K and 16K (depths 10%, 25%, 50%, 75%, 90%)
         plus 32K check for top configs.
  2. 44-slot sliding-window sensitivity profiling:
       - One-pass long-range attention mass outside W=2048 (with & without sink 16)
       - Leave-one-out single-slot sliding(W=2048) KL divergence vs full-KV teacher
  3. 22-layer loop-KV sharing sensitivity profiling:
       - Single-layer loop-1 reusing loop-0's K/V: KL divergence & delta NLL
  4. Zero-training head-to-head benchmark across Tiers A–E:
       - Stock (44G, 8KV)
       - StreamingLLM lower bound (0G, 44L W=2048, S=16)
       - Tier A-fixed: [L,L,L,G]x11 (W=2048 S=0/16, and W=4096 S=0)
       - Tier A-profiled: Top-11 global slots (W=2048 S=0/16, and W=4096 S=16)
       - Tier B-fixed: ~7:1 (6G, 38L W=2048)
       - Tier B-profiled: Top-6 global slots (W=2048 S=0/16)
       - Tier C: Top-11G + loop-KV sharing on lowest-KL loop-1 layers
       - Pure GQA baselines: 44G with 8->4 and 8->2 (mean vs exact cluster_act)
       - Tier D: Top-11G/33L + GQA 8->4 and 8->2 (cluster_act)
       - Tier E: Top-6G/38L + GQA 8->4 and 8->2 (cluster_act)

Saves incremental JSON results to `results/stage1_results.json`.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hybrid_kv import (
    HybridKVConfig,
    HybridSlidingCache,
    backup_attention_weights,
    compress_gqa_heads,
    patch_nanbeige_hybrid_kv,
    restore_attention_weights,
)

MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
RESULTS_FILE = RESULTS_DIR / "stage1_results.json"


# ---------------------------------------------------------------------------
# Evaluation Corpus (real text, deterministic, cached locally)
# ---------------------------------------------------------------------------

def build_eval_tokens(tokenizer, target_len: int = 20000) -> torch.Tensor:
    """Build a deterministic long token sequence from local/HF real prose + code text."""
    cache_path = RESULTS_DIR / f"eval_tokens_{target_len}.pt"
    if cache_path.exists():
        toks = torch.load(cache_path, weights_only=True)
        if toks.numel() >= target_len:
            return toks[:target_len]

    texts: List[str] = []
    # Try pulling wikitext-2-raw-v1 test split (small, fast, real prose)
    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        for row in ds["text"]:
            if row and row.strip():
                texts.append(row.strip())
    except Exception as e:
        print(f"[warn] Could not load wikitext: {e}")

    # Also mix in real Python code from transformers library for agentic/coding relevance
    try:
        import transformers
        tf_dir = Path(transformers.__file__).parent
        for py_name in ("modeling_utils.py", "generation/utils.py", "cache_utils.py"):
            p = tf_dir / py_name
            if p.exists():
                texts.append(f"\n\n# FILE: {py_name}\n" + p.read_text(encoding="utf-8", errors="ignore")[:25000])
    except Exception:
        pass

    # Fallback: add repo files
    if len(texts) < 10:
        for p in sorted(ROOT.rglob("*.py")):
            texts.append(p.read_text(encoding="utf-8", errors="ignore"))

    joined = "\n\n".join(texts)
    ids = tokenizer.encode(joined, add_special_tokens=False)
    if len(ids) < target_len:
        # Repeat only if needed (should not happen with wikitext + code)
        reps = (target_len // len(ids)) + 1
        ids = (ids * reps)
    toks = torch.tensor(ids[:target_len], dtype=torch.long)
    torch.save(toks, cache_path)
    return toks


def build_haystack_sentences() -> List[str]:
    """Diverse realistic filler sentences for Needle-in-a-Haystack tests."""
    return [
        "Quarterly regional logistics reviews indicate steady warehouse throughput across northern distribution hubs during mild weather periods.",
        "Software teams maintaining distributed services benefit from structured telemetry logs, deterministic retries, and clear circuit-breaker thresholds.",
        "Botanical surveys conducted along coastal limestone cliffs documented several drought-tolerant shrub species recovering after seasonal rainfall.",
        "Archive librarians cataloged nineteenth-century shipping manifests, noting freight insurance practices and harbor turnaround durations.",
        "Materials scientists evaluated ceramic thermal barriers under cyclic heating to quantify microcrack propagation across sintered grain boundaries.",
        "Municipal transit planners compared off-peak headway schedules on light rail corridors serving university campuses and hospital districts.",
        "Agricultural cooperatives calibrated soil moisture sensors across terraced orchards to balance irrigation schedules with reservoir capacity.",
        "Acoustic engineers measured reverberation decay times inside renovated concert halls using swept-sine impulse responses and diffuse panels.",
        "Marine biologists tracked seasonal zooplankton migration patterns beneath thermoclines using autonomous moored fluorescence instruments.",
        "Financial auditors reconciled multi-currency ledger entries by verifying settlement timestamps against clearinghouse confirmation notices.",
        "Grid operators scheduled battery storage dispatch windows around afternoon solar peaks to reduce transmission line congestion.",
        "Archaeological excavations revealed layered kiln foundations, ceramic spindle whorls, and copper slag indicating sustained workshop activity.",
    ]


def make_niah_prompt(tokenizer, ctx_tokens: int, depth_frac: float, seed: int) -> Tuple[torch.Tensor, str]:
    """Construct a chat-templated NIAH prompt of ~`ctx_tokens` length with a unique passkey
    placed at `depth_frac`. Uses enable_thinking=False so the model outputs only the 6 digits.
    """
    rng = random.Random(seed)
    code_digits = f"{rng.randint(100000, 999999)}"
    needle = f" [ARCHIVAL RECORD] The secret verification passkey for the Orion vault is: {code_digits}. Remember this exact six-digit passkey ({code_digits}). "
    sents = build_haystack_sentences()

    # Estimate tokens per sentence (~19 tok); build doc body to hit ctx_tokens closely
    sample_avg = max(12.0, sum(len(tokenizer.encode(s + " ", add_special_tokens=False)) for s in sents) / len(sents))
    # Overhead for chat template + instruction + needle (~90 tokens)
    n_sents_total = max(20, int((ctx_tokens - 110) / sample_avg))
    n_before = max(2, int(n_sents_total * depth_frac))
    n_after = max(2, n_sents_total - n_before)

    before = " ".join(rng.choice(sents) for _ in range(n_before))
    after = " ".join(rng.choice(sents) for _ in range(n_after))
    doc = before + needle + after
    msgs = [{
        "role": "user",
        "content": (
            f"Read the following archival document carefully.\n\n{doc}\n\n"
            "What is the exact six-digit secret verification passkey for the Orion vault? "
            "Reply with ONLY the six digits."
        ),
    }]
    ids = tokenizer.apply_chat_template(
        msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt"
    )
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    return ids.long(), code_digits


# ---------------------------------------------------------------------------
# Chunked Logit Metrics (avoids 5–11 GiB full-sequence logit allocation!)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def forward_hidden_chunked_cache(
    model,
    input_ids: torch.Tensor,
    chunk_size: int = 2048,
    kv_config: Optional[HybridKVConfig] = None,
) -> Tuple[torch.Tensor, int, float]:
    """Run prefill in chunks using HybridSlidingCache.
    Returns (hidden_states [1, T, H] on CPU/fp16? no, kept on GPU if T<=16384 else CPU, kv_bytes, elapsed_s).
    """
    device = next(model.parameters()).device
    if kv_config is None:
        kv_config = model.model._hybrid_kv_state["config"]
    else:
        # Ensure patched_forward uses the exact same window_sizes / sink_tokens / shared_kv_from!
        model.set_hybrid_kv_config(kv_config)
    cache = HybridSlidingCache(kv_config)
    T = input_ids.shape[1]
    h_chunks = []
    t0 = time.perf_counter()
    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        x = input_ids[:, start:end].to(device)
        out = model.model(input_ids=x, past_key_values=cache, use_cache=True)
        h_chunks.append(out.last_hidden_state.detach())
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    kv_bytes = cache.memory_bytes()
    h_all = torch.cat(h_chunks, dim=1)
    del cache
    return h_all, kv_bytes, elapsed


@torch.inference_mode()
def eval_nll_and_kl(
    model,
    token_ids_1d: torch.Tensor,
    teacher_logprobs_cpu: Optional[torch.Tensor] = None,
    chunk_size: int = 2048,
    lm_chunk: int = 256,
    eval_tail_only: Optional[int] = None,
    kv_config: Optional[HybridKVConfig] = None,
) -> Dict[str, float]:
    """Compute exact NLL, PPL, and (optionally) KL(teacher || student) & top-1 agreement.
    Only evaluates logits on positions `[eval_start, T-1)` where `eval_start = T - eval_tail_only`
    (or `0` for full sequence). When `eval_tail_only` is set, only positions past the sliding
    window are scored — super sensitive to long-range context degradation!
    """
    device = next(model.parameters()).device
    input_ids = token_ids_1d.unsqueeze(0)  # [1, T]
    T = input_ids.shape[1]
    h_all, kv_bytes, elapsed = forward_hidden_chunked_cache(model, input_ids, chunk_size=chunk_size, kv_config=kv_config)

    # Shift: position i predicts token i+1
    eval_start = 0 if eval_tail_only is None else max(0, T - 1 - eval_tail_only)
    eval_end = T - 1
    targets = token_ids_1d[eval_start + 1 : eval_end + 1].to(device)

    total_nll = 0.0
    total_kl = 0.0
    total_top1 = 0
    n_tok = eval_end - eval_start
    lm_head = model.lm_head

    # Collect compact teacher logprobs (top-k) OR full fp16 logprobs if requested
    store_teacher = teacher_logprobs_cpu is None and eval_tail_only is not None and n_tok <= 2048
    saved_teacher = [] if store_teacher else None

    pos = 0
    for s in range(eval_start, eval_end, lm_chunk):
        e = min(eval_end, s + lm_chunk)
        h_slice = h_all[:, s:e, :]
        logits = lm_head(h_slice).squeeze(0).float()  # [C, V]
        logp = F.log_softmax(logits, dim=-1)
        tgt = targets[pos : pos + (e - s)]
        nll = -logp.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1).sum().item()
        total_nll += nll

        if store_teacher:
            # Store top-64 teacher logprobs+indices (tiny: 2048*64*6B < 1 MB) for ultra-fast KL!
            # Actually for exact KL on 1024 tail tokens: 1024*166144*2B = 340 MB CPU RAM — totally fine!
            saved_teacher.append(logp.half().cpu())
        elif teacher_logprobs_cpu is not None:
            t_logp = teacher_logprobs_cpu[pos : pos + (e - s)].to(device=device, dtype=torch.float32)
            t_prob = t_logp.exp()
            kl = (t_prob * (t_logp - logp)).sum(dim=-1).sum().item()
            total_kl += kl
            t_top1 = t_logp.argmax(dim=-1)
            s_top1 = logp.argmax(dim=-1)
            total_top1 += int((t_top1 == s_top1).sum().item())

        pos += (e - s)

    del h_all
    mean_nll = total_nll / n_tok
    res = {
        "nll": mean_nll,
        "ppl": math.exp(min(mean_nll, 20.0)),
        "kv_mib": kv_bytes / (1024 ** 2),
        "prefill_s": elapsed,
    }
    if teacher_logprobs_cpu is not None:
        res["kl"] = total_kl / n_tok
        res["top1_agree"] = total_top1 / n_tok
    if store_teacher:
        return res, torch.cat(saved_teacher, dim=0)
    return res


@torch.inference_mode()
def eval_niah(
    model,
    tokenizer,
    ctx_tokens: int,
    depths: List[float],
    chunk_size: int = 2048,
    max_new_tokens: int = 12,
    base_seed: int = 42,
) -> Dict[str, object]:
    """Run exact greedy passkey NIAH using true bounded HybridSlidingCache."""
    device = next(model.parameters()).device
    kv_cfg = model.model._hybrid_kv_state["config"]
    hits = 0
    details = []
    kv_mibs = []

    for i, d in enumerate(depths):
        prompt_ids, passkey = make_niah_prompt(tokenizer, ctx_tokens, d, seed=base_seed + i * 17 + ctx_tokens)
        cache = HybridSlidingCache(kv_cfg)
        T = prompt_ids.shape[1]
        for s in range(0, T, chunk_size):
            e = min(T, s + chunk_size)
            out = model.model(input_ids=prompt_ids[:, s:e].to(device), past_key_values=cache, use_cache=True)
        logits = model.lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1)
        next_tok = logits.argmax(dim=-1, keepdim=True)
        generated = [int(next_tok.item())]
        for _ in range(max_new_tokens - 1):
            out = model.model(input_ids=next_tok, past_key_values=cache, use_cache=True)
            logits = model.lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1)
            next_tok = logits.argmax(dim=-1, keepdim=True)
            tok_id = int(next_tok.item())
            generated.append(tok_id)
            if tok_id == tokenizer.eos_token_id:
                break

        pred = tokenizer.decode(generated, skip_special_tokens=True).strip()
        ok = passkey in pred
        hits += int(ok)
        kv_mibs.append(cache.memory_bytes() / (1024 ** 2))
        details.append({"depth": d, "expected": passkey, "pred": pred[:32], "ok": ok})
        del cache

    return {
        "ctx": ctx_tokens,
        "acc": hits / len(depths),
        "hits": hits,
        "total": len(depths),
        "kv_mib": sum(kv_mibs) / len(kv_mibs),
        "details": details,
    }


def save_results(data: dict) -> None:
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print(f"=== Nanbeige4.3-3B Stage 1 Hybrid KV Profiling ===")
    torch.manual_seed(0)
    torch.cuda.empty_cache()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.eval()
    vram_model_gib = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"Loaded {MODEL_ID} on CUDA: {vram_model_gib:.2f} GiB weights")
    print(f"  physical_layers={len(model.model.layers)}, num_loops={model.config.num_loops}, "
          f"Q={model.config.num_attention_heads}, KV={model.config.num_key_value_heads}, "
          f"head_dim={model.config.head_dim}")

    # Load eval corpus (16384 tokens for fast profiling; 8192 for ablation speed)
    tokens_16k = build_eval_tokens(tokenizer, 16384)
    tokens_8k = tokens_16k[:8192]
    print(f"Eval corpus ready: 8K={tokens_8k.numel()}, 16K={tokens_16k.numel()} tokens")

    results: dict = {
        "model_id": MODEL_ID,
        "vram_weights_gib": round(vram_model_gib, 3),
        "num_physical_layers": len(model.model.layers),
        "num_loops": model.config.num_loops,
        "num_logical_layers": len(model.model.layers) * model.config.num_loops,
    }

    # --- Phase 0: Exact parity verification (stock vs patched all_global) ---
    print("\n--- Phase 0: Parity & bounded-cache verification ---")
    test_ids = tokens_8k[:512].unsqueeze(0).cuda()
    with torch.inference_mode():
        stock_logits = model(input_ids=test_ids, use_cache=False).logits.float()

    patch_nanbeige_hybrid_kv(model, HybridKVConfig.all_global())
    with torch.inference_mode():
        patched_logits = model(input_ids=test_ids, use_cache=False).logits.float()
        max_diff_nocache = (stock_logits - patched_logits).abs().max().item()
        mean_diff_nocache = (stock_logits - patched_logits).abs().mean().item()

        # Chunked HybridSlidingCache parity (2 chunks of 256)
        cache = HybridSlidingCache(HybridKVConfig.all_global())
        h1 = model.model(input_ids=test_ids[:, :256], past_key_values=cache, use_cache=True).last_hidden_state
        h2 = model.model(input_ids=test_ids[:, 256:], past_key_values=cache, use_cache=True).last_hidden_state
        chunked_logits = model.lm_head(torch.cat([h1, h2], dim=1)).float()
        max_diff_chunked = (stock_logits - chunked_logits).abs().max().item()
        mean_diff_chunked = (stock_logits - chunked_logits).abs().mean().item()
        global_bytes = cache.memory_bytes()
        global_lens = cache.slot_lengths()
        del cache

        # Verify bounded sliding cache + seen_tokens fix on W=128, S=8 with 512 tokens
        test_swa_cfg = HybridKVConfig.uniform_pattern(global_every=4, offset=3, window_size=128, sink_tokens=8)
        cache_swa = HybridSlidingCache(test_swa_cfg)
        for s in range(0, 512, 128):
            _ = model.model(input_ids=test_ids[:, s : s + 128], past_key_values=cache_swa, use_cache=True)
        lens_swa = cache_swa.slot_lengths()
        seen_swa = cache_swa.seen_tokens
        swa_bytes = cache_swa.memory_bytes()
        assert seen_swa == 512, f"Expected seen_tokens=512, got {seen_swa}"
        assert lens_swa[0] == 128, f"Expected sliding slot 0 len=128, got {lens_swa[0]}"
        assert lens_swa[3] == 512, f"Expected global slot 3 len=512, got {lens_swa[3]}"
        # Decode 1 token and verify position advances & slot 0 stays capped at 128
        _ = model.model(input_ids=test_ids[:, 511:512], past_key_values=cache_swa, use_cache=True)
        assert cache_swa.seen_tokens == 513
        assert cache_swa.slot_lengths()[0] == 128
        assert cache_swa.slot_lengths()[3] == 513
        del cache_swa

    del stock_logits, patched_logits, chunked_logits
    torch.cuda.empty_cache()
    results["parity"] = {
        "max_diff_nocache": max_diff_nocache,
        "mean_diff_nocache": mean_diff_nocache,
        "max_diff_chunked": max_diff_chunked,
        "mean_diff_chunked": mean_diff_chunked,
        "global_512_kv_mib": round(global_bytes / 1024**2, 3),
        "swa_w128_512_kv_mib": round(swa_bytes / 1024**2, 3),
        "seen_tokens_ok": True,
    }
    print(f"  no-cache diff: max={max_diff_nocache:.5f} mean={mean_diff_nocache:.6f}")
    print(f"  chunked  diff: max={max_diff_chunked:.5f} mean={mean_diff_chunked:.6f}")
    print(f"  512-tok KV: all_global={global_bytes/1024**2:.2f} MiB vs 3:1(W=128)={swa_bytes/1024**2:.2f} MiB (seen_tokens fix verified!)")
    save_results(results)

    # --- Phase 1: Baseline Full-KV Metrics + Teacher Logprobs + Attention Mass + KV Acts ---
    print("\n--- Phase 1: Full-KV baseline + attention stats + KV activation capture ---")
    model.set_hybrid_kv_config(HybridKVConfig.all_global())

    # Capture teacher logprobs on the last 1024 tokens of 8K (for fast, ultra-sensitive KL profiling!)
    # Wait: tail 1024 of 8K means positions [7167..8190] have 7K+ history well outside W=2048!
    base_8k, teacher_lp_8k = eval_nll_and_kl(
        model, tokens_8k, teacher_logprobs_cpu=None, chunk_size=2048, eval_tail_only=1024
    )
    print(f"  Baseline 8K tail-1K: NLL={base_8k['nll']:.4f} PPL={base_8k['ppl']:.3f} KV={base_8k['kv_mib']:.1f} MiB ({base_8k['prefill_s']:.2f}s)")

    base_16k, teacher_lp_16k = eval_nll_and_kl(
        model, tokens_16k, teacher_logprobs_cpu=None, chunk_size=2048, eval_tail_only=1024
    )
    print(f"  Baseline 16K tail-1K: NLL={base_16k['nll']:.4f} PPL={base_16k['ppl']:.3f} KV={base_16k['kv_mib']:.1f} MiB ({base_16k['prefill_s']:.2f}s)")

    # One-pass attention stats + pre-RoPE K/V activation capture on 8K (for exact GQA clustering)
    st = model.model._hybrid_kv_state
    st["record_attn_stats"] = True
    st["window_for_stats"] = 2048
    st["stats_chunk_queries"] = 128
    st["attn_stats"] = {}
    st["record_kv_acts"] = True
    st["kv_acts"] = {}
    with torch.inference_mode():
        _ = model.model(input_ids=tokens_8k.unsqueeze(0).cuda(), use_cache=False)
    st["record_attn_stats"] = False
    st["record_kv_acts"] = False
    kv_acts = st["kv_acts"]
    attn_stats = st["attn_stats"]
    torch.cuda.empty_cache()

    attn_mass_summary = []
    for slot in range(44):
        m_all = attn_stats[slot]["outside_mass"]
        m_ns = attn_stats[slot]["outside_no_sink_mass"]
        attn_mass_summary.append({
            "slot": slot,
            "loop": slot // 22,
            "layer": slot % 22,
            "mean_outside_2k": float(m_all.mean().item()),
            "max_head_outside_2k": float(m_all.max().item()),
            "mean_outside_2k_nosink": float(m_ns.mean().item()),
            "max_head_outside_2k_nosink": float(m_ns.max().item()),
        })

    # Baseline NIAH (8K & 16K, 5 depths — ALL strictly > W=2048 from the end!)
    depths_5 = [0.05, 0.20, 0.40, 0.55, 0.70]
    niah_8k_base = eval_niah(model, tokenizer, 8192, depths_5)
    print(f"  Baseline NIAH 8K:  {niah_8k_base['hits']}/{niah_8k_base['total']} ({niah_8k_base['acc']*100:.0f}%) KV={niah_8k_base['kv_mib']:.1f} MiB")
    niah_16k_base = eval_niah(model, tokenizer, 16384, depths_5)
    print(f"  Baseline NIAH 16K: {niah_16k_base['hits']}/{niah_16k_base['total']} ({niah_16k_base['acc']*100:.0f}%) KV={niah_16k_base['kv_mib']:.1f} MiB")

    # Build a single teacher-forced 8K NIAH probe to measure exact per-slot retrieval sensitivity!
    probe_prompt, probe_code = make_niah_prompt(tokenizer, 8192, 0.35, seed=777)
    probe_code_ids = tokenizer.encode(probe_code, add_special_tokens=False)
    probe_full = torch.cat([probe_prompt, torch.tensor([probe_code_ids], dtype=torch.long)], dim=1)
    n_code_toks = len(probe_code_ids)
    @torch.inference_mode()
    def eval_passkey_nll(kv_cfg: HybridKVConfig) -> float:
        h_p, _, _ = forward_hidden_chunked_cache(model, probe_full, chunk_size=2048, kv_config=kv_cfg)
        T_p = probe_full.shape[1]
        # Positions predicting the passkey tokens
        logits_p = model.lm_head(h_p[:, T_p - n_code_toks - 1 : T_p - 1, :]).squeeze(0).float()
        tgt_p = probe_full[0, T_p - n_code_toks :].to(logits_p.device)
        val = F.cross_entropy(logits_p, tgt_p).item()
        del h_p
        return val
    base_pk_nll = eval_passkey_nll(HybridKVConfig.all_global())
    print(f"  Baseline NIAH-8K passkey NLL (code={probe_code}, {n_code_toks} tok): {base_pk_nll:.5f}")

    results["baseline"] = {
        "eval_8k_tail1k": base_8k,
        "eval_16k_tail1k": base_16k,
        "niah_8k": niah_8k_base,
        "niah_16k": niah_16k_base,
        "niah_probe_pk_nll": base_pk_nll,
        "attn_mass_outside_2k": attn_mass_summary,
    }
    save_results(results)

    # --- Phase 2: 44-slot leave-one-out sliding(W=2048, S=16) KL + retrieval sensitivity ---
    print("\n--- Phase 2: 44-slot single-slot sliding(W=2048, S=16) KL + passkey retrieval sensitivity ---")
    slot_sens = []
    for slot in range(44):
        wins: List[Optional[int]] = [None] * 44
        wins[slot] = 2048
        cfg = HybridKVConfig(window_sizes=wins, sink_tokens=16)
        m = eval_nll_and_kl(model, tokens_8k, teacher_logprobs_cpu=teacher_lp_8k, chunk_size=2048, eval_tail_only=1024, kv_config=cfg)
        pk_nll = eval_passkey_nll(cfg)
        pk_drop = pk_nll - base_pk_nll
        entry = {
            "slot": slot,
            "loop": slot // 22,
            "layer": slot % 22,
            "kl": m["kl"],
            "delta_nll": m["nll"] - base_8k["nll"],
            "top1_agree": m["top1_agree"],
            "pk_nll": pk_nll,
            "delta_pk_nll": pk_drop,
            "outside_2k_nosink": attn_mass_summary[slot]["mean_outside_2k_nosink"],
            "max_head_nosink": attn_mass_summary[slot]["max_head_outside_2k_nosink"],
        }
        slot_sens.append(entry)
        print(f"  slot {slot:2d} (L{slot//22}.{slot%22:02d}): KL={m['kl']:.5f} dPK={pk_drop:+.4f} "
              f"dNLL={entry['delta_nll']:+.4f} top1={m['top1_agree']*100:5.1f}% attn_out={entry['outside_2k_nosink']:.4f}")

    slot_sens_kl = sorted(slot_sens, key=lambda x: x["kl"], reverse=True)
    slot_sens_pk = sorted(slot_sens, key=lambda x: x["delta_pk_nll"], reverse=True)
    # Combined normalized score: KL sensitivity + passkey retrieval sensitivity + max-head long-range mass
    max_kl = max(x["kl"] for x in slot_sens) or 1.0
    max_pk = max(max(0.0, x["delta_pk_nll"]) for x in slot_sens) or 1.0
    max_at = max(x["max_head_nosink"] for x in slot_sens) or 1.0
    for x in slot_sens:
        x["combined_score"] = (x["kl"] / max_kl) + 1.5 * (max(0.0, x["delta_pk_nll"]) / max_pk) + 0.5 * (x["max_head_nosink"] / max_at)
    slot_sens_comb = sorted(slot_sens, key=lambda x: x["combined_score"], reverse=True)

    top11_kl = sorted([x["slot"] for x in slot_sens_kl[:11]])
    top6_kl = sorted([x["slot"] for x in slot_sens_kl[:6]])
    top11_comb = sorted([x["slot"] for x in slot_sens_comb[:11]])
    top6_comb = sorted([x["slot"] for x in slot_sens_comb[:6]])
    top11_attn = sorted([x["slot"] for x in sorted(attn_mass_summary, key=lambda x: x["mean_outside_2k_nosink"], reverse=True)[:11]])
    print(f"  Top-11 by KL:       {top11_kl}")
    print(f"  Top-11 by combined: {top11_comb}")
    print(f"  Top-6  by combined: {top6_comb}")
    print(f"  Top-11 by attn_out: {top11_attn}")
    print(f"  Top-11 by dPK:      {sorted([x['slot'] for x in slot_sens_pk[:11]])}")

    results["slot_sensitivity_8k_s16"] = slot_sens
    results["top11_kl"] = top11_kl
    results["top6_kl"] = top6_kl
    results["top11_comb"] = top11_comb
    results["top6_comb"] = top6_comb
    results["top11_attn"] = top11_attn
    save_results(results)

    # --- Phase 3: 22-layer loop-KV sharing sensitivity (loop 1 reuses loop 0) ---
    print("\n--- Phase 3: Loop-KV sharing sensitivity (slot 22+l reuses slot l) ---")
    loop_share_sens = []
    for l in range(22):
        shared: List[Optional[int]] = [None] * 44
        shared[22 + l] = l
        cfg = HybridKVConfig(window_sizes=[None] * 44, sink_tokens=0, shared_kv_from=shared)
        m = eval_nll_and_kl(model, tokens_8k, teacher_logprobs_cpu=teacher_lp_8k, chunk_size=2048, eval_tail_only=1024, kv_config=cfg)
        pk_drop = eval_passkey_nll(cfg) - base_pk_nll
        entry = {
            "layer": l,
            "kl": m["kl"],
            "delta_pk_nll": pk_drop,
            "delta_nll": m["nll"] - base_8k["nll"],
            "top1_agree": m["top1_agree"],
        }
        loop_share_sens.append(entry)
        print(f"  loop1.L{l:02d} <- loop0.L{l:02d}: KL={m['kl']:.5f} dPK={pk_drop:+.4f} dNLL={entry['delta_nll']:+.4f} top1={m['top1_agree']*100:5.1f}%")

    results["loop_kv_sharing_sens"] = loop_share_sens
    save_results(results)

    # --- Phase 4: Head-to-head Zero-Training Tier A–E Evaluation ---
    print("\n--- Phase 4: Zero-training Tier A–E benchmark (16K PPL/KL + 8K/16K NIAH) ---")
    orig_attn = backup_attention_weights(model)

    def run_eval(name: str, kv_cfg: HybridKVConfig, gqa_kv: int = 8, gqa_method: str = "mean", do_niah16: bool = True) -> dict:
        restore_attention_weights(model, orig_attn)
        partitions = None
        if gqa_kv < 8:
            partitions = compress_gqa_heads(model, target_kv_heads=gqa_kv, method=gqa_method, kv_acts=kv_acts)
        model.set_hybrid_kv_config(kv_cfg)
        m16 = eval_nll_and_kl(model, tokens_16k, teacher_logprobs_cpu=teacher_lp_16k, chunk_size=2048, eval_tail_only=1024, kv_config=kv_cfg)
        n8 = eval_niah(model, tokenizer, 8192, depths_5)
        n16 = eval_niah(model, tokenizer, 16384, depths_5) if do_niah16 else None
        stats = kv_cfg.summary_stats(num_kv_heads=gqa_kv, head_dim=model.config.head_dim)
        rec = {
            "name": name,
            "gqa_kv": gqa_kv,
            "gqa_method": gqa_method if gqa_kv < 8 else "none",
            "global_slots": kv_cfg.global_slots(),
            "sink_tokens": kv_cfg.sink_tokens,
            "eval_16k_tail1k": m16,
            "niah_8k": n8,
            "niah_16k": n16,
            "extrapolated_kv": stats,
        }
        n16_str = f"{n16['hits']}/{n16['total']}" if n16 else "skip"
        print(f"  [{name:<30}] KV@512K(q4)={stats['q4_0_gib_512k']:5.2f}G | "
              f"16K PPL={m16['ppl']:6.2f} KL={m16['kl']:.4f} top1={m16['top1_agree']*100:4.1f}% | "
              f"NIAH 8K={n8['hits']}/{n8['total']} 16K={n16_str}")
        return rec

    tier_results = []
    # 0. Lower bound: all sliding (0 global, sink=16)
    tier_results.append(run_eval("0G_all_SWA_W2048_S16", HybridKVConfig.from_global_slots([], 2048, sink_tokens=16)))

    # A. 3:1 SWA (11G, 33L)
    tier_results.append(run_eval("A_fixed_3to1_W2048_S0", HybridKVConfig.uniform_pattern(4, 3, 2048, 0)))
    tier_results.append(run_eval("A_fixed_3to1_W2048_S16", HybridKVConfig.uniform_pattern(4, 3, 2048, 16)))
    tier_results.append(run_eval("A_fixed_3to1_W4096_S16", HybridKVConfig.uniform_pattern(4, 3, 4096, 16)))
    tier_results.append(run_eval("A_top11_KL_W2048_S0", HybridKVConfig.from_global_slots(top11_kl, 2048, 0)))
    tier_results.append(run_eval("A_top11_KL_W2048_S16", HybridKVConfig.from_global_slots(top11_kl, 2048, 16)))
    tier_results.append(run_eval("A_top11_comb_W2048_S16", HybridKVConfig.from_global_slots(top11_comb, 2048, 16)))
    tier_results.append(run_eval("A_top11_comb_W4096_S16", HybridKVConfig.from_global_slots(top11_comb, 4096, 16)))
    tier_results.append(run_eval("A_top11_attn_W2048_S16", HybridKVConfig.from_global_slots(top11_attn, 2048, 16)))

    # B. ~7:1 SWA (6G, 38L)
    tier_results.append(run_eval("B_fixed_7to1_W2048_S16", HybridKVConfig.from_global_slots([7, 14, 21, 28, 35, 43], 2048, 16)))
    tier_results.append(run_eval("B_top6_KL_W2048_S16", HybridKVConfig.from_global_slots(top6_kl, 2048, 16)))
    tier_results.append(run_eval("B_top6_comb_W2048_S16", HybridKVConfig.from_global_slots(top6_comb, 2048, 16)))

    # C. Full Loop-KV sharing (all 22 loop-1 slots reuse loop-0) & Hybrid C (top11G + best loop shares)
    all_loop_shared: List[Optional[int]] = [None] * 22 + list(range(22))
    tier_results.append(run_eval("C_all_global_loopshare22", HybridKVConfig(window_sizes=[None]*44, sink_tokens=0, shared_kv_from=all_loop_shared)))
    # Top-11 lowest-KL loop-1 shares combined with top11 global (where a global slot in loop 1 gets shared only if low-KL)
    best_loop1_shares = sorted(loop_share_sens, key=lambda x: x["kl"])[:11]
    c_shared: List[Optional[int]] = [None] * 44
    c_gslots = list(top11_comb)
    for e in best_loop1_shares:
        l = e["layer"]
        c_shared[22 + l] = l
    tier_results.append(run_eval("C_top11comb_S16_loopshare11", HybridKVConfig.from_global_slots(c_gslots, 2048, 16, shared_kv_from=c_shared)))

    # Pure GQA baselines (44G, 8->4 and 8->2)
    tier_results.append(run_eval("GQA_44G_4KV_mean", HybridKVConfig.all_global(), gqa_kv=4, gqa_method="mean"))
    tier_results.append(run_eval("GQA_44G_4KV_cluster", HybridKVConfig.all_global(), gqa_kv=4, gqa_method="cluster_act"))
    tier_results.append(run_eval("GQA_44G_2KV_mean", HybridKVConfig.all_global(), gqa_kv=2, gqa_method="mean"))
    tier_results.append(run_eval("GQA_44G_2KV_cluster", HybridKVConfig.all_global(), gqa_kv=2, gqa_method="cluster_act"))

    # D. Tier D: Top-11G/33L + GQA 8->4 and 8->2
    tier_results.append(run_eval("D_top11comb_S16_4KV_cluster", HybridKVConfig.from_global_slots(top11_comb, 2048, 16), gqa_kv=4, gqa_method="cluster_act"))
    tier_results.append(run_eval("D_top11comb_S16_2KV_cluster", HybridKVConfig.from_global_slots(top11_comb, 2048, 16), gqa_kv=2, gqa_method="cluster_act"))

    # E. Tier E: Top-6G/38L + GQA 8->4 and 8->2
    tier_results.append(run_eval("E_top6comb_S16_4KV_cluster", HybridKVConfig.from_global_slots(top6_comb, 2048, 16), gqa_kv=4, gqa_method="cluster_act"))
    tier_results.append(run_eval("E_top6comb_S16_2KV_cluster", HybridKVConfig.from_global_slots(top6_comb, 2048, 16), gqa_kv=2, gqa_method="cluster_act"))

    restore_attention_weights(model, orig_attn)
    results["tiers"] = tier_results
    save_results(results)
    print(f"\n=== Done! Results saved to {RESULTS_FILE} ===")


if __name__ == "__main__":
    main()
