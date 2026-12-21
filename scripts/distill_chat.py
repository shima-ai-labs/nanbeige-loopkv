#!/usr/bin/env python3
"""Chat-Weighted Self-Distillation for Nanbeige4.3-3B Hybrid Sliding KV + Loop-KV Sharing.

Fixes both gaps found in the offline run:
1. Balanced real chat/reasoning/code + varied multi-needle exact-copy retrieval corpus
   (UltraChat 200K + OpenThoughts-114K + OpenCodeReasoning + WikiText + Python + multi-format QA).
2. Token-level loss weighting (`assistant=4.0x`, `retrieval answer=8.0x`, `pos>=W=1.0x`, `pos<W=0.5x`)
   so chat formatting (`enable_thinking=False` and `True`) and exact multi-digit copying drive
   real gradient signal instead of being drowned out at 0.13%.
3. Warm-starts directly from exported offline checkpoints (`--init-checkpoint`) and writes
   clean merged `model.safetensors` + `config.json` + tokenizer + modeling files.
"""

from __future__ import annotations

import argparse
import gc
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
from torch.utils.checkpoint import checkpoint as ckpt_fn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hybrid_kv import (
    HybridKVConfig,
    HybridSlidingCache,
    compress_gqa_heads,
    patch_nanbeige_hybrid_kv,
)

MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
EXCLUDED_PY = {"modeling_utils.py", "utils.py", "cache_utils.py"}


# ---------------------------------------------------------------------------
# LoRA wrapper (BF16 activations, FP32 master weights, exact merge)
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        in_f, out_f = base.in_features, base.out_features
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, in_f), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        delta = (self.lora_B @ self.lora_A) * self.scaling
        self.base.weight.add_(delta.to(self.base.weight.dtype))
        self.base.weight.requires_grad_(False)
        return self.base


def apply_trainable_modules(
    model: nn.Module,
    lora_r: int = 32,
    train_kv_full: bool = False,
    lora_mlp: bool = True,
) -> List[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)
    trainable: List[nn.Parameter] = []
    alpha = float(lora_r * 2)
    for layer in model.model.layers:
        a = layer.self_attn
        if train_kv_full:
            for name in ("k_proj", "v_proj"):
                lin = getattr(a, name)
                lin.weight.requires_grad_(True)
                trainable.append(lin.weight)
        else:
            for name in ("k_proj", "v_proj"):
                w = LoRALinear(getattr(a, name), r=lora_r, alpha=alpha)
                setattr(a, name, w)
                trainable.extend([w.lora_A, w.lora_B])
        for name in ("q_proj", "o_proj"):
            w = LoRALinear(getattr(a, name), r=lora_r, alpha=alpha)
            setattr(a, name, w)
            trainable.extend([w.lora_A, w.lora_B])
        if lora_mlp:
            m = layer.mlp
            mr = max(16, lora_r // 2)
            for name in ("gate_proj", "up_proj", "down_proj"):
                w = LoRALinear(getattr(m, name), r=mr, alpha=float(mr * 2))
                setattr(m, name, w)
                trainable.extend([w.lora_A, w.lora_B])
    for name, mod in model.named_modules():
        if "norm" in name.lower() and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
            mod.weight.requires_grad_(True)
            trainable.append(mod.weight)
    return trainable


def merge_all_lora(model: nn.Module) -> None:
    for layer in model.model.layers:
        for parent, names in (
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for name in names:
                mod = getattr(parent, name)
                if isinstance(mod, LoRALinear):
                    setattr(parent, name, mod.merge_to_linear())


# ---------------------------------------------------------------------------
# Helpers for chat tokenizing with exact assistant-token weight mask
# ---------------------------------------------------------------------------

def _to_id_list(out) -> List[int]:
    if hasattr(out, "input_ids"):
        out = out.input_ids
    if hasattr(out, "tolist"):
        out = out.tolist()
    if len(out) > 0 and isinstance(out[0], list):
        out = out[0]
    return [int(x) for x in out]


def _render_chat_with_weights(
    tokenizer,
    msgs: List[dict],
    seq_len: int,
    enable_thinking: bool,
    window_size: int,
    assistant_weight: float = 4.0,
) -> Tuple[List[int], List[float]]:
    """Render a conversation and mark the final assistant reply (prompt->end) with `assistant_weight`.
    Pads/trims cleanly so the assistant reply stays inside `seq_len`.
    """
    full_ids = _to_id_list(
        tokenizer.apply_chat_template(
            msgs, add_generation_prompt=False, enable_thinking=enable_thinking, tokenize=True
        )
    )
    prefix_ids = _to_id_list(
        tokenizer.apply_chat_template(
            msgs[:-1], add_generation_prompt=True, enable_thinking=enable_thinking, tokenize=True
        )
    )
    ans_start = min(len(prefix_ids), len(full_ids))

    # Build weights aligned to tokens `1..len(full_ids)-1` (predicting token `t` from `t-1`)
    # First keep full_ids length <= seq_len by trimming excess user/middle context when needed
    if len(full_ids) > seq_len:
        overflow = len(full_ids) - seq_len
        if ans_start > 1800:
            # Trim from middle of user prompt to preserve system/head AND final question+answer
            keep_head = min(1400, max(256, ans_start - overflow - 200))
            if keep_head + overflow < ans_start - 100:
                full_ids = full_ids[:keep_head] + full_ids[keep_head + overflow :]
                ans_start -= overflow
            else:
                full_ids = full_ids[:seq_len]
                ans_start = min(ans_start, seq_len)
        else:
            full_ids = full_ids[:seq_len]
            ans_start = min(ans_start, seq_len)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    real_len = len(full_ids)
    weights = [0.0] * (seq_len - 1)
    for t_pos in range(1, real_len):
        if t_pos >= ans_start:
            weights[t_pos - 1] = assistant_weight
        else:
            weights[t_pos - 1] = 1.0 if t_pos >= window_size else 0.5

    if real_len < seq_len:
        full_ids = full_ids + [pad_id] * (seq_len - real_len)
    return full_ids, weights


def _make_long_retrieval_item(
    tokenizer, seq_len: int, rng: random.Random, window_size: int
) -> Tuple[List[int], List[float]]:
    """Varied multi-format long-context exact-copy retrieval (1–3 needles, 6–8 digit & alnum codes).
    Uses entities & wording completely disjoint from held-out `Orion vault` eval!
    """
    topics = [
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
    ]
    entities = [
        "Harbor", "Cypress", "Meridian", "Basalt", "Quarry", "Falcon", "Tundra",
        "Lantern", "Cobalt", "Summit", "Estuary", "Helix", "Cedar", "Granite", "Beacon",
    ]
    fields = [
        "serial code", "clearance PIN", "build hash", "gate identifier",
        "batch ticket", "license key", "manifest number", "access token",
    ]
    n_needles = rng.choice([1, 1, 2, 3])
    chosen = rng.sample(entities, n_needles)
    q_ent = rng.choice(chosen)
    q_fld = rng.choice(fields)

    def rand_code() -> str:
        r = rng.random()
        if r < 0.70:
            return f"{rng.randint(100000, 999999)}"
        if r < 0.88:
            return f"{rng.randint(10000000, 99999999)}"
        return f"{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(10,99)}-{rng.randint(1000,9999)}"

    facts = []
    answer_val = ""
    for ent in chosen:
        fld = q_fld if ent == q_ent else rng.choice(fields)
        val = rand_code()
        if ent == q_ent:
            answer_val = val
        style = rng.randint(0, 2)
        if style == 0:
            facts.append(f" [LOG NOTE] The assigned {fld} for project {ent} is: {val}. ")
        elif style == 1:
            facts.append(f" [INTERNAL MEMO] Project {ent} uses {fld} {val} for deployment. ")
        else:
            facts.append(f" Record({ent}): {fld.replace(' ', '_')} = \"{val}\"; ")

    # Place all needles strictly before token ~1700, followed by >2200 tokens of filler!
    chunks = []
    for f in facts:
        chunks.append(" ".join(rng.choice(topics) for _ in range(rng.randint(12, 24))))
        chunks.append(f)
    n_after = rng.randint(135, 165)
    chunks.append(" ".join(rng.choice(topics) for _ in range(n_after)))
    doc = " ".join(chunks)

    msgs = [
        {
            "role": "user",
            "content": (
                f"Read the following technical log carefully.\n\n{doc}\n\n"
                f"What is the exact {q_fld} for project {q_ent}? Reply with ONLY the value."
            ),
        },
        {"role": "assistant", "content": answer_val},
    ]
    ids, wts = _render_chat_with_weights(
        tokenizer, msgs, seq_len=seq_len, enable_thinking=False, window_size=window_size, assistant_weight=8.0
    )
    return ids, wts


# ---------------------------------------------------------------------------
# Chat Corpus Builder
# ---------------------------------------------------------------------------

def build_chat_corpus(
    tokenizer, n_seqs: int = 200, seq_len: int = 4096, window_size: int = 2048, seed: int = 3030
) -> Tuple[torch.Tensor, torch.Tensor]:
    seqs_path = RESULTS_DIR / f"chat_seqs_n{n_seqs}_L{seq_len}_s{seed}.pt"
    wts_path = RESULTS_DIR / f"chat_wts_n{n_seqs}_L{seq_len}_s{seed}.pt"
    if seqs_path.exists() and wts_path.exists():
        s = torch.load(seqs_path, weights_only=True)
        w = torch.load(wts_path, weights_only=True)
        if tuple(s.shape) == (n_seqs, seq_len) and tuple(w.shape) == (n_seqs, seq_len - 1):
            print(f"Reusing existing chat corpus: {seqs_path}")
            return s, w

    rng = random.Random(seed)
    n_chat = int(n_seqs * 0.30)      # 60 UltraChat multi-turn (enable_thinking=False)
    n_reason = int(n_seqs * 0.25)    # 50 OpenThoughts / OpenCodeReasoning
    n_ret = int(n_seqs * 0.30)       # 60 varied chat-templated long-range exact-copy retrieval
    n_lm = n_seqs - n_chat - n_reason - n_ret  # 30 WikiText + Python code

    print(f"Building chat corpus: {n_seqs} x {seq_len} tok "
          f"(chat={n_chat}, reason_code={n_reason}, retrieval={n_ret}, prose_code={n_lm})")

    items: List[Tuple[List[int], List[float]]] = []

    # 1. Multi-turn chat from UltraChat 200K (enable_thinking=False)
    from datasets import load_dataset
    try:
        ds_uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        got = 0
        for row in ds_uc:
            if got >= n_chat:
                break
            msgs = row.get("messages", [])
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            clean = []
            for m in msgs:
                r, c = m.get("role", ""), m.get("content", "")
                if r in ("user", "assistant", "system") and isinstance(c, str) and c.strip():
                    clean.append({"role": r, "content": c.strip()})
            if len(clean) < 2 or clean[-1]["role"] != "assistant":
                continue
            # Require decent reply length
            if len(clean[-1]["content"]) < 60:
                continue
            ids, wts = _render_chat_with_weights(
                tokenizer, clean, seq_len=seq_len, enable_thinking=False, window_size=window_size, assistant_weight=4.0
            )
            if sum(1 for v in wts if v >= 3.5) >= 20:
                items.append((ids, wts))
                got += 1
        print(f"  loaded UltraChat: {got}/{n_chat}")
    except Exception as e:
        print(f"  [warn] UltraChat failed: {e}")

    # 2. Real reasoning + coding from OpenThoughts-114k (mix thinking True & False!)
    try:
        ds_ot = load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True)
        got = 0
        for row in ds_ot:
            if got >= n_reason:
                break
            convs = row.get("conversations", [])
            if not isinstance(convs, list) or len(convs) < 2:
                continue
            u = convs[0].get("value", "")
            a = convs[1].get("value", "")
            if not (isinstance(u, str) and isinstance(a, str) and 40 < len(u) < 4000 and len(a) > 100):
                continue
            # Strip <|begin_of_thought|> markers into clean reasoning if present, or train non-thinking half the time
            use_think = (got % 2 == 0)
            a_clean = a.replace("<|begin_of_thought|>", "").replace("<|end_of_thought|>", "\n\n").replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "")
            if not use_think and "<|end_of_solution|>" in a:
                a_clean = a.split("<|begin_of_solution|>")[-1].replace("<|end_of_solution|>", "").strip()
            a_clean = a_clean[:8000].strip()
            msgs = [{"role": "user", "content": u.strip()}, {"role": "assistant", "content": a_clean}]
            ids, wts = _render_chat_with_weights(
                tokenizer, msgs, seq_len=seq_len, enable_thinking=use_think, window_size=window_size, assistant_weight=3.5
            )
            if sum(1 for v in wts if v >= 3.0) >= 20:
                items.append((ids, wts))
                got += 1
        print(f"  loaded OpenThoughts: {got}/{n_reason}")
    except Exception as e:
        print(f"  [warn] OpenThoughts failed: {e}")

    # 3. Varied chat-templated long-range retrieval (1–3 needles, strictly > W=2048!)
    for _ in range(n_ret):
        items.append(_make_long_retrieval_item(tokenizer, seq_len, rng, window_size=window_size))
    print(f"  built retrieval: {n_ret}/{n_ret}")

    # 4. Real WikiText train + Python code (strictly excluding eval files!)
    lm_needed = max(0, n_seqs - len(items))
    prose_ids: List[int] = []
    try:
        ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        rows = [r["text"].strip() for r in ds_wt if r["text"] and r["text"].strip()]
        rng.shuffle(rows)
        for txt in rows:
            prose_ids.extend(tokenizer.encode(txt + "\n\n", add_special_tokens=False))
            if len(prose_ids) >= (lm_needed + 2) * seq_len:
                break
    except Exception as e:
        print(f"  [warn] wikitext failed: {e}")

    code_ids: List[int] = []
    pkg_root = Path(torch.__file__).parent
    py_files = [p for p in pkg_root.rglob("*.py") if p.name not in EXCLUDED_PY and 2000 <= p.stat().st_size <= 60000]
    rng.shuffle(py_files)
    for p in py_files[:200]:
        try:
            code_ids.extend(tokenizer.encode(f"\n# {p.name}\n" + p.read_text(encoding="utf-8", errors="ignore") + "\n", add_special_tokens=False))
        except Exception:
            continue
        if len(code_ids) >= (lm_needed + 2) * seq_len:
            break

    n_lm_prose = lm_needed // 2
    for i in range(lm_needed):
        buf = prose_ids if i < n_lm_prose else code_ids
        if len(buf) < seq_len:
            items.append(_make_long_retrieval_item(tokenizer, seq_len, rng, window_size=window_size))
            continue
        s = (i * seq_len) % max(1, len(buf) - seq_len)
        ids = buf[s : s + seq_len]
        wts = [1.0 if t_pos >= window_size else 0.5 for t_pos in range(1, seq_len)]
        items.append((ids, wts))

    rng.shuffle(items)
    seqs_t = torch.tensor([it[0] for it in items[:n_seqs]], dtype=torch.long)
    wts_t = torch.tensor([it[1] for it in items[:n_seqs]], dtype=torch.float16)
    torch.save(seqs_t, seqs_path)
    torch.save(wts_t, wts_path)
    print(f"Saved chat corpus: {seqs_path} ({seqs_t.shape})")
    return seqs_t, wts_t


# ---------------------------------------------------------------------------
# Offline Teacher Top-K Logprob Cache
# ---------------------------------------------------------------------------

@torch.inference_mode()
def build_teacher_cache(
    train_seqs: torch.Tensor,
    cache_path: Path,
    topk: int = 32,
    lm_chunk: int = 256,
) -> None:
    n_seqs, seq_len = train_seqs.shape
    n_pos = seq_len - 1
    meta_path = cache_path.with_suffix(".json")
    if cache_path.exists() and meta_path.exists():
        m = json.loads(meta_path.read_text())
        if m.get("n_seqs") == n_seqs and m.get("seq_len") == seq_len and m.get("topk") == topk:
            print(f"Reusing existing teacher cache: {cache_path}")
            return

    print(f"\n--- Caching full-KV teacher top-{topk} logprobs: {n_seqs} x {seq_len} ---")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
        attn_implementation="sdpa",
    ).eval()
    patch_nanbeige_hybrid_kv(model, HybridKVConfig.all_global())

    all_idx = torch.empty((n_seqs, n_pos, topk), dtype=torch.int32)
    all_logp = torch.empty((n_seqs, n_pos, topk), dtype=torch.float16)
    all_rest = torch.empty((n_seqs, n_pos), dtype=torch.float16)

    t0 = time.perf_counter()
    for i in range(n_seqs):
        x = train_seqs[i : i + 1].cuda()
        h = model.model(input_ids=x, use_cache=False).last_hidden_state
        for s in range(0, n_pos, lm_chunk):
            e = min(n_pos, s + lm_chunk)
            logits = model.lm_head(h[:, s:e, :]).squeeze(0).float()
            logp = F.log_softmax(logits, dim=-1)
            tv, ti = torch.topk(logp, k=topk, dim=-1)
            prob_sum = tv.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
            rest_lp = torch.log((1.0 - prob_sum).clamp(min=1e-7))
            all_idx[i, s:e] = ti.to(torch.int32).cpu()
            all_logp[i, s:e] = tv.to(torch.float16).cpu()
            all_rest[i, s:e] = rest_lp.to(torch.float16).cpu()
        del h
        if (i + 1) % 25 == 0 or (i + 1) == n_seqs:
            dt = time.perf_counter() - t0
            print(f"  teacher cached {i+1:4d}/{n_seqs} ({dt:.1f}s, {(i+1)/dt:.2f} seq/s)")

    torch.save({"idx": all_idx, "logp": all_logp, "rest_logp": all_rest}, cache_path)
    meta_path.write_text(json.dumps({"n_seqs": n_seqs, "seq_len": seq_len, "topk": topk}))
    print(f"Saved teacher cache: {cache_path} ({cache_path.stat().st_size / 1024**2:.1f} MiB)")
    del model, all_idx, all_logp, all_rest
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Differentiable Student Forward (MLP-checkpointed loop sources, <13.7 GiB!)
# ---------------------------------------------------------------------------

def student_forward_hidden(model: nn.Module, input_ids: torch.Tensor, kv_cfg: HybridKVConfig) -> torch.Tensor:
    inner = model.model
    x = inner.embed_tokens(input_ids)
    q_len = x.shape[1]
    pos = torch.arange(q_len, device=x.device)
    position_ids = pos.unsqueeze(0)

    mask_cache: Dict[Optional[int], Optional[torch.Tensor]] = {None: None}
    qp_col = pos.unsqueeze(1)
    kp_row = pos.unsqueeze(0)
    causal = kp_row <= qp_col
    use_flex = inner._hybrid_kv_state.get("flex_attn") is not None and inner._hybrid_kv_state.get("flex_q_len") == q_len
    for w in set(kv_cfg.window_sizes):
        if w is None or w >= q_len:
            mask_cache[w] = None
        elif use_flex:
            # Compiled block-sparse flex_attention handles the sliding+sink mask.
            mask_cache[w] = None
        else:
            recent_len = w - kv_cfg.sink_tokens
            in_win = kp_row > (qp_col - recent_len)
            if kv_cfg.sink_tokens > 0:
                in_win = in_win | (kp_row < kv_cfg.sink_tokens)
            mask_cache[w] = (causal & in_win).unsqueeze(0).unsqueeze(0)

    num_phys = len(inner.layers)
    num_loops = getattr(inner.config, "num_loops", 2)
    skip_norm = getattr(inner.config, "skip_loop_final_norm", False)
    st = inner._hybrid_kv_state
    st["_transient_shared"] = {}

    for loop_idx in range(num_loops):
        for layer_idx, decoder_layer in enumerate(inner.layers):
            slot = loop_idx * num_phys + layer_idx
            w = kv_cfg.window_sizes[slot]
            s_src = kv_cfg.shared_kv_from[slot]
            is_src = slot in st["sources"]

            if is_src:
                # Checkpoint the whole source layer (attention used to stay
                # outside checkpointing and retained ~5 GB at 8K). Return only
                # the small K/V tensors needed by loop-KV readers.
                def make_src_layer_fn(dl, sl, msk):
                    def _sfn(h_in):
                        h_norm = dl.input_layernorm(h_in)
                        h_attn, _, _ = dl.self_attn(
                            hidden_states=h_norm,
                            attention_mask=msk,
                            position_ids=position_ids,
                            past_key_value=None,
                            output_attentions=False,
                            use_cache=False,
                            cache_position=pos,
                            cache_layer_idx=sl,
                        )
                        k_s, v_s, p_s = st["_transient_shared"][sl]
                        h_mid = h_in + h_attn
                        h_out = h_mid + dl.mlp(dl.post_attention_layernorm(h_mid))
                        return h_out, k_s, v_s, p_s
                    return _sfn

                x, k_s, v_s, p_s = ckpt_fn(
                    make_src_layer_fn(decoder_layer, slot, mask_cache[w]), x, use_reentrant=False
                )
                st["_transient_shared"][slot] = (k_s, v_s, p_s)
            elif s_src is not None:
                k_s, v_s, p_s = st["_transient_shared"][s_src]
                def make_cons_fn(dl, sl, msk, src_slot):
                    def _cfn(h_in, ks, vs, ps):
                        st["_transient_shared"][src_slot] = (ks, vs, ps)
                        return dl(
                            h_in,
                            attention_mask=msk,
                            position_ids=position_ids,
                            past_key_value=None,
                            output_attentions=False,
                            use_cache=False,
                            cache_position=pos,
                            cache_layer_idx=sl,
                        )[0]
                    return _cfn
                x = ckpt_fn(make_cons_fn(decoder_layer, slot, mask_cache[w], s_src), x, k_s, v_s, p_s, use_reentrant=False)
            else:
                def make_fn(dl, sl, msk):
                    def _fn(h_in):
                        return dl(
                            h_in,
                            attention_mask=msk,
                            position_ids=position_ids,
                            past_key_value=None,
                            output_attentions=False,
                            use_cache=False,
                            cache_position=pos,
                            cache_layer_idx=sl,
                        )[0]
                    return _fn
                x = ckpt_fn(make_fn(decoder_layer, slot, mask_cache[w]), x, use_reentrant=False)

        if not skip_norm:
            x = inner.norm(x)
    if skip_norm:
        x = inner.norm(x)
    st["_transient_shared"] = {}
    return x


def chunked_weighted_kl_ce_backward(
    lm_head: nn.Module,
    h_student: torch.Tensor,
    targets: torch.Tensor,
    pos_weights_cpu: torch.Tensor,  # [L-1] float16 on CPU (0.0 for pad tokens!)
    t_idx: torch.Tensor,
    t_logp: torch.Tensor,
    t_rest: torch.Tensor,
    ce_weight: float = 0.08,
    lm_chunk: int = 256,
    grad_scale: float = 1.0,
) -> Tuple[float, float]:
    n_pos = targets.shape[0]
    device = h_student.device
    w_pos = pos_weights_cpu.to(device=device, dtype=torch.float32)
    w_sum = max(1e-6, w_pos.sum().item())

    h_det = h_student.detach()
    grad_h = torch.zeros_like(h_det)
    total_kl = 0.0
    total_ce = 0.0

    for s in range(0, n_pos, lm_chunk):
        e = min(n_pos, s + lm_chunk)
        wp = w_pos[s:e]
        if wp.sum().item() <= 0.0:
            continue
        hc = h_det[:, s:e, :].clone().requires_grad_(True)
        logits = lm_head(hc).squeeze(0).float()
        logp_s = F.log_softmax(logits, dim=-1)

        ti = t_idx[s:e].to(device=device, dtype=torch.long)
        tl = t_logp[s:e].to(device=device, dtype=torch.float32)
        tr = t_rest[s:e].to(device=device, dtype=torch.float32)

        pt = tl.exp()
        ls_top = logp_s.gather(dim=-1, index=ti)
        kl_top = (pt * (tl - ls_top)).sum(dim=-1)
        ps_top_sum = ls_top.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
        ls_rest = torch.log((1.0 - ps_top_sum).clamp(min=1e-7))
        kl_vec = kl_top + tr.exp() * (tr - ls_rest)

        tgt = targets[s:e]
        ce_vec = -logp_s.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)

        loss_c = ((kl_vec + ce_weight * ce_vec) * wp).sum() / w_sum
        (loss_c * grad_scale).backward()
        grad_h[:, s:e, :] = hc.grad

        total_kl += (kl_vec * wp).sum().item()
        total_ce += (ce_vec * wp).sum().item()
        del hc, logits, logp_s, kl_vec, ce_vec, loss_c

    h_student.backward(grad_h)
    return total_kl / w_sum, total_ce / w_sum


# ---------------------------------------------------------------------------
# Held-out Evaluation
# ---------------------------------------------------------------------------

def eval_checkpoint_suite(model, tokenizer, kv_cfg: HybridKVConfig, tag: str) -> dict:
    from profile_kv import build_eval_tokens, eval_nll_and_kl, eval_niah
    model.eval()
    model.set_hybrid_kv_config(kv_cfg)
    tokens_16k = build_eval_tokens(tokenizer, 16384)
    m16 = eval_nll_and_kl(model, tokens_16k, teacher_logprobs_cpu=None, chunk_size=2048, eval_tail_only=1024, kv_config=kv_cfg)
    if isinstance(m16, tuple):
        m16 = m16[0]
    depths_5 = [0.05, 0.20, 0.40, 0.55, 0.70]
    n8 = eval_niah(model, tokenizer, 8192, depths_5)
    n16 = eval_niah(model, tokenizer, 16384, depths_5)
    n32 = eval_niah(model, tokenizer, 32768, [0.10, 0.30, 0.50, 0.70])
    print(f"  [EVAL {tag}] 16K PPL={m16['ppl']:.3f} NLL={m16['nll']:.4f} | "
          f"NIAH 8K={n8['hits']}/{n8['total']} 16K={n16['hits']}/{n16['total']} 32K={n32['hits']}/{n32['total']}")
    return {"eval_16k_tail1k": m16, "niah_8k": n8, "niah_16k": n16, "niah_32k": n32}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--init-checkpoint", default="", help="Warm-start checkpoint directory (optional)")
    ap.add_argument("--global-slots", default="1,2,6,8,9,10,11,15,30,38,39")
    ap.add_argument("--shared-kv", default="24:2,26:4,27:5,28:6,29:7,30:8,31:9,32:10,33:11,34:12,35:13")
    ap.add_argument("--window-size", type=int, default=2048)
    ap.add_argument("--sink-tokens", type=int, default=16)
    ap.add_argument("--gqa-kv", type=int, default=8, choices=[2, 4, 8])
    ap.add_argument("--n-train-seqs", type=int, default=200)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--train-kv-full", action="store_true")
    ap.add_argument("--ce-weight", type=float, default=0.10)
    ap.add_argument("--cache-only", action="store_true")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False, trust_remote_code=True)
    train_seqs, train_wts = build_chat_corpus(tokenizer, n_seqs=args.n_train_seqs, seq_len=args.seq_len, window_size=args.window_size)
    tcache_path = RESULTS_DIR / f"chat_teacher_n{args.n_train_seqs}_L{args.seq_len}_k{args.topk}.pt"
    build_teacher_cache(train_seqs, tcache_path, topk=args.topk)
    if args.cache_only:
        print("Cache-only mode complete.")
        return

    gslots = [int(x) for x in args.global_slots.split(",") if x.strip() != ""]
    shared_kv: List[Optional[int]] = [None] * 44
    if args.shared_kv.strip():
        for pair in args.shared_kv.split(","):
            dst_s, src_s = pair.strip().split(":")
            shared_kv[int(dst_s)] = int(src_s)
    kv_cfg = HybridKVConfig.from_global_slots(
        gslots, window_size=args.window_size, sink_tokens=args.sink_tokens, shared_kv_from=shared_kv
    )

    stats = kv_cfg.summary_stats(num_kv_heads=args.gqa_kv, head_dim=128)
    print(f"=== Chat-Weighted Distillation: {args.name} ===")
    print(f"  init={args.init_checkpoint or MODEL_ID} | KV@512K q4_0={stats['q4_0_gib_512k']:.2f} GiB | GQA={args.gqa_kv}")

    if args.init_checkpoint:
        ckpt_path = Path(args.init_checkpoint)
        cfg = AutoConfig.from_pretrained(ckpt_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
        sd = st_load_file(str(ckpt_path / "model.safetensors"))
        missing, unexpected = model.load_state_dict(sd, strict=True)
        assert not missing and not unexpected, f"Mismatch loading {ckpt_path}: missing={missing}, unexpected={unexpected}"
        del sd
        model = model.to(device="cuda", dtype=torch.bfloat16)
        print(f"  Warm-started from {ckpt_path} (strict=True OK, kv_heads={cfg.num_key_value_heads})")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, attn_implementation="sdpa"
        )
    patch_nanbeige_hybrid_kv(model, kv_cfg)

    tcache = torch.load(tcache_path, weights_only=True)
    t_idx_all, t_logp_all, t_rest_all = tcache["idx"], tcache["logp"], tcache["rest_logp"]

    trainable = apply_trainable_modules(model, lora_r=args.lora_r, train_kv_full=args.train_kv_full, lora_mlp=True)
    n_train_params = sum(p.numel() for p in trainable)
    print(f"  Trainable params: {n_train_params/1e6:.2f}M (train_kv_full={args.train_kv_full}, lora_r={args.lora_r})")

    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    total_opt_steps = max(1, (args.epochs * args.n_train_seqs) // args.grad_accum)
    warmup_steps = max(4, int(0.08 * total_opt_steps))

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    print(f"--- Training: {args.epochs} epoch(s), {args.n_train_seqs} seqs, grad_accum={args.grad_accum}, total_steps={total_opt_steps} ---")
    model.train()
    history = []
    rng = random.Random(2026)
    opt_step = 0
    t_start = time.perf_counter()
    accum_kl, accum_ce, accum_cnt = 0.0, 0.0, 0
    optimizer.zero_grad(set_to_none=True)

    for _ep in range(args.epochs):
        order = list(range(args.n_train_seqs))
        rng.shuffle(order)
        for micro_idx, seq_i in enumerate(order):
            x = train_seqs[seq_i : seq_i + 1].cuda()
            targets = x[0, 1:].contiguous()
            h = student_forward_hidden(model, x, kv_cfg)
            kl_v, ce_v = chunked_weighted_kl_ce_backward(
                model.lm_head, h, targets, train_wts[seq_i],
                t_idx_all[seq_i], t_logp_all[seq_i], t_rest_all[seq_i],
                ce_weight=args.ce_weight, lm_chunk=256, grad_scale=1.0 / args.grad_accum,
            )
            accum_kl += kl_v
            accum_ce += ce_v
            accum_cnt += 1
            del h

            if (micro_idx + 1) % args.grad_accum == 0 or (micro_idx + 1) == len(order):
                cur_lr = get_lr(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                mean_kl = accum_kl / accum_cnt
                mean_ce = accum_ce / accum_cnt
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                elapsed = time.perf_counter() - t_start
                history.append({"step": opt_step, "kl": round(mean_kl, 5), "ce": round(mean_ce, 5), "lr": cur_lr})
                if opt_step % 5 == 0 or opt_step == 1 or opt_step == total_opt_steps:
                    print(f"  step {opt_step:3d}/{total_opt_steps} | KL={mean_kl:.4f} CE={mean_ce:.4f} "
                          f"lr={cur_lr:.2e} | peak={peak_gb:.2f}G | {elapsed:.0f}s")
                accum_kl, accum_ce, accum_cnt = 0.0, 0.0, 0

    print("\n--- Merging LoRA & running held-out eval ---")
    del optimizer
    torch.cuda.empty_cache()
    merge_all_lora(model)
    after_eval = eval_checkpoint_suite(model, tokenizer, kv_cfg, tag=args.name)

    out_json = RESULTS_DIR / f"{args.name}.json"
    out_json.write_text(json.dumps({
        "args": vars(args),
        "global_slots": gslots,
        "shared_kv_from": shared_kv,
        "kv_stats": stats,
        "trainable_params": n_train_params,
        "after_eval": after_eval,
        "history": history,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }, indent=2))
    print(f"Saved report: {out_json}")

    # Export clean standalone HF checkpoint
    ckpt_dir = ROOT / "checkpoints" / args.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.config.sliding_window = args.window_size
    model.config.sliding_window_sink_tokens = args.sink_tokens
    model.config.sliding_window_pattern = [w is not None for w in kv_cfg.window_sizes]
    model.config.shared_kv_from = shared_kv
    model.config.hybrid_layer_types = [
        "sliding_attention" if (w is not None and shared_kv[i] is None)
        else ("shared_kv" if shared_kv[i] is not None else "full_attention")
        for i, w in enumerate(kv_cfg.window_sizes)
    ]
    model.model.forward = model.model._orig_forward
    for l in model.model.layers:
        l.self_attn.forward = l.self_attn._orig_forward
    model.config.save_pretrained(ckpt_dir)
    model.generation_config.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    if args.init_checkpoint:
        for fn in ("modeling_nanbeige.py", "configuration_nanbeige.py"):
            src = Path(args.init_checkpoint) / fn
            if src.exists():
                shutil.copy2(src, ckpt_dir / fn)
    sd = {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in model.state_dict().items()}
    st_save_file(sd, str(ckpt_dir / "model.safetensors"), metadata={"format": "pt"})
    del sd
    (ckpt_dir / "model.safetensors").chmod(0o644)
    sz_gib = (ckpt_dir / "model.safetensors").stat().st_size / (1024 ** 3)
    print(f"Exported checkpoint: {ckpt_dir} ({sz_gib:.2f} GiB model.safetensors)")


if __name__ == "__main__":
    main()
