#!/usr/bin/env python3
"""Stage 3B — gated LoRA-GRPO (5-8M rollout tokens) for 10G_loopshare_8KV.

Implements STAGE3_PLAN.md section 4:
  * Init from the 3A OPD model; LoRA r=32, alpha=64 on all attention + MLP projections.
  * Prompts: OpenR1-Math-220k train prompts with parseable verified answers +
    non-GPQA MMLU train-subset MC items (choices shuffled per rollout).
  * Sampling: group size G=8, temp 0.8, top_p 0.95, top_k 20, max_new=12K.
  * Reward from src/reward.py: +1 exact match, +0.1 valid </think+\\boxed> format,
    0 wrong, length shaping (-0.1/1K over 8K, -0.2 at 12K without EOS).
  * Group-normalized advantages, PPO clip 0.2, KL to 3A reference (LoRA disabled)
    with beta 0.02-0.05, AdamW-8bit, lr 3e-5, source-layer grad checkpointing.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from distill_a100 import _to_cpu, build_kv_config, load_model, preflight_flex, student_forward_fast
from distill_research_v2 import find_ref_modeling_dir
from eval_aime_local import SingleAllocGraphEngine, sample_batch
from hybrid_kv import HybridKVConfig, patch_nanbeige_hybrid_kv, enable_flex_training_attention
from reward import RewardConfig, compute_reward, normalize_math_answer, select_final_boxed
from stage2_v2 import _preflight_hf_auth, _save_model_dir_lowmem
from stage3_data import (
    Stage3PromptSource as _BasePromptSource,
    load_mmlu_mc_rows,
    synthetic_mc_item,
)
from stage3_opd import _apply_cfg_metadata, _detect_rep_loop, _resolve_special_ids, _to_ids
from transformers import AutoTokenizer


# ---------------------------------------------------------------------------
# LoRA wrapper (BF16 base, FP32 adapter, exact merge)
# ---------------------------------------------------------------------------

class GRPOLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0, enabled: bool = True):
        super().__init__()
        self.base = base
        try:
            self.base.weight.requires_grad_(False)
            if getattr(self.base, "bias", None) is not None:
                self.base.bias.requires_grad_(False)
        except Exception:
            pass
        self.r = int(r)
        self.scaling = float(alpha) / max(1, int(r))
        self.enabled = bool(enabled)
        in_f = int(base.in_features)
        out_f = int(base.out_features)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, in_f), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, self.r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(
            F.linear(x, self.lora_A.to(x.dtype)),
            self.lora_B.to(x.dtype),
        ) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        w = self.base.weight
        if hasattr(w, "quant_state"):
            raise RuntimeError("cannot merge LoRA into a quantized 4-bit base; save adapter instead")
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        w.data.add_(delta.to(w.dtype))
        try:
            w.requires_grad_(False)
        except Exception:
            pass
        return self.base


def apply_grpo_lora(student: nn.Module, r: int = 32, alpha: float = 64.0) -> List[nn.Parameter]:
    for p in student.parameters():
        p.requires_grad_(False)
    for layer in student.model.layers:
        for parent, names in (
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for name in names:
                mod = getattr(parent, name)
                if isinstance(mod, GRPOLoRALinear):
                    continue
                wrapped = GRPOLoRALinear(mod, r=r, alpha=alpha)
                setattr(parent, name, wrapped)
    params = [p for n, p in student.named_parameters() if "lora_A" in n or "lora_B" in n]
    for p in params:
        p.requires_grad_(True)
    return params


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, GRPOLoRALinear):
            m.enabled = bool(enabled)


def merge_all_lora_grpo(model: nn.Module) -> bool:
    try:
        for layer in model.model.layers:
            for parent, names in (
                (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
            ):
                for name in names:
                    mod = getattr(parent, name)
                    if isinstance(mod, GRPOLoRALinear):
                        setattr(parent, name, mod.merge_to_linear())
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[s3b] WARNING: LoRA merge failed: {e}", flush=True)
        return False


def lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().clone()
        for k, v in model.named_parameters()
        if "lora_A" in k or "lora_B" in k
    }


def load_lora_state_dict(model: nn.Module, state: Dict[str, torch.Tensor]) -> int:
    cur = dict(model.named_parameters())
    n = 0
    for k, v in state.items():
        if k in cur:
            cur[k].data.copy_(v.to(device=cur[k].device, dtype=cur[k].dtype))
            n += 1
    return n


# ---------------------------------------------------------------------------
# Analytic GRPO + reverse-KL gradient (full vocab, chunked)
# ---------------------------------------------------------------------------

def online_grpo_analytic_backward(
    student_lm_head,
    ref_lm_head,
    h_ref: torch.Tensor,             # [1, L, H] detached
    h_student: torch.Tensor,         # [1, L, H] requires_grad
    targets: torch.Tensor,           # [L-1]
    pos_weights: torch.Tensor,       # [L-1], 0/1 response mask
    old_logp_targets: torch.Tensor,  # [L-1], rollout-time logp of target token
    advantage: float,
    beta: float = 0.03,
    clip_eps: float = 0.2,
    lm_chunk: int = 512,
    grad_scale: float = 1.0,
) -> Dict[str, float]:
    """Exact analytic dL/d(student hidden) for clipped GRPO + beta * reverse KL.

    Loss per token: -min(r*A, clip(r,1-e,1+e)*A) + beta * KL(student || ref).
    Gradient of reverse KL follows ``src/kl.py`` (includes the -KL scalar term).
    """
    n_pos = int(pos_weights.shape[0])
    w_sum = pos_weights.sum().clamp(min=1e-6)
    h_det = h_student.detach()
    grad_h = torch.zeros_like(h_det)
    w_mat = student_lm_head.weight
    total_kl = 0.0
    total_pol = 0.0
    total_ratio = 0.0
    total_clip = 0.0

    for s in range(0, n_pos, lm_chunk):
        e = min(n_pos, s + lm_chunk)
        wp = pos_weights[s:e]
        if wp.sum().item() <= 0:
            continue
        tgt = targets[s:e]
        old = old_logp_targets[s:e]
        with torch.no_grad():
            s_logits = student_lm_head(h_det[:, s:e, :].squeeze(0)).float()
            s_logp = F.log_softmax(s_logits, dim=-1)
            s_prob = s_logp.exp()
            r_logits = ref_lm_head(h_ref[:, s:e, :].squeeze(0)).float()
            r_logp = F.log_softmax(r_logits, dim=-1)

            cur_tok = s_logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            active_pos = wp > 0
            log_ratio = torch.where(active_pos, (cur_tok - old).clamp(-20.0, 20.0), torch.zeros_like(cur_tok))
            ratio = log_ratio.exp()
            clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
            obj_r = ratio * float(advantage)
            obj_c = clipped * float(advantage)
            min_obj = torch.minimum(obj_r, obj_c)
            use_ratio = obj_r <= obj_c  # ratio branch is active; clip branch has zero gradient
            onehot = torch.zeros_like(s_prob)
            onehot.scatter_(-1, tgt.unsqueeze(-1), 1.0)
            pol_grad = (
                (-float(advantage)) * (ratio * use_ratio.float()).unsqueeze(-1) * (onehot - s_prob)
            )

            kl_vec = (s_prob * (s_logp - r_logp)).sum(dim=-1)
            kl_grad = s_prob * (s_logp - r_logp - kl_vec.unsqueeze(-1))
            d_sl = pol_grad + float(beta) * kl_grad
            d_sl = d_sl * (wp / w_sum * grad_scale).unsqueeze(-1)
            gh = d_sl.to(w_mat.dtype) @ w_mat

            total_kl += (kl_vec * wp).sum().item()
            total_pol += (-min_obj * wp).sum().item()
            total_ratio += (ratio * wp).sum().item()
            outside = (ratio < (1.0 - clip_eps)) | (ratio > (1.0 + clip_eps))
            total_clip += (outside.float() * wp).sum().item()

        grad_h[:, s:e, :] = gh.to(grad_h.dtype)

    h_student.backward(grad_h)
    w_s = w_sum.item()
    return {
        "kl": total_kl / w_s,
        "policy_loss": total_pol / w_s,
        "mean_ratio": total_ratio / w_s,
        "clip_frac": total_clip / w_s,
    }


# ---------------------------------------------------------------------------
# GRPO prompt source (OpenR1 train math + MMLU train MC, bounded scans)
# ---------------------------------------------------------------------------

class Stage3GRPOPromptSource:
    def __init__(
        self,
        tok,
        seed: int = 2026,
        max_scanned: int = 2000,
        synthetic_only: bool = False,
        math_ratio: float = 0.70,
        mmlu_rows: int = 300,
        max_ref_sol_chars: int = 0,
    ):
        self.tok = tok
        self.rng = random.Random(seed + 5151)
        self.max_scanned = int(max_scanned)
        self.synthetic_only = bool(synthetic_only)
        self.math_ratio = float(math_ratio)
        self.mmlu_rows_target = int(mmlu_rows)
        self.max_ref_sol_chars = int(max_ref_sol_chars)
        self._openr1 = None
        self._openr1_failed = False
        self.scanned_openr1 = 0
        self.mmlu: Optional[List[Dict[str, Any]]] = None
        self.mmlu_pos = 0
        self.syn_idx = 0
        self.counts: Dict[str, int] = {}

    def _load_openr1(self):
        if self._openr1_failed:
            return None
        if self._openr1 is None:
            from datasets import load_dataset
            specs = [
                (("open-r1/OpenR1-Math-220k",), {"config_name": "default", "split": "train"}),
                (("open-r1/OpenR1-Math-220k",), {"split": "train"}),
            ]
            ok = False
            for args, kw in specs:
                try:
                    kw = dict(kw)
                    cfg = kw.pop("config_name", None)
                    ds = load_dataset(args[0], cfg, streaming=True, **kw) if cfg else load_dataset(args[0], streaming=True, **kw)
                    it = iter(ds)
                    first = next(it)
                    self._openr1 = _PrefixedIter(first, it)
                    ok = True
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"[s3b] OpenR1 load failed for {args}/{kw}: {e}", flush=True)
            if not ok:
                self._openr1_failed = True
                print("[s3b] WARNING: OpenR1 unavailable; synthetic math backfill active", flush=True)
                return None
        return self._openr1

    def _synthetic_math(self) -> Dict[str, Any]:
        self.syn_idx += 1
        a = self.rng.randint(3, 19)
        b = self.rng.randint(3, 19)
        c = self.rng.randint(2, 60)
        q = f"Compute {a} * {b} + {c}. Show your work and put the final integer in \\boxed{{}}."
        return {"kind": "math", "problem": q, "gold": str(a * b + c), "id": f"syn_math_{self.syn_idx}", "source": "synthetic_math"}

    def _next_math(self) -> Optional[Dict[str, Any]]:
        if self.synthetic_only:
            return self._synthetic_math()
        it = self._load_openr1()
        if it is None:
            return self._synthetic_math()
        for _ in range(120):
            if self.max_scanned > 0 and self.scanned_openr1 >= self.max_scanned:
                break
            try:
                row = next(it)
            except StopIteration:
                self._openr1_failed = True
                break
            except Exception as e:  # noqa: BLE001
                print(f"[s3b] warning: OpenR1 stream error ({e}); disabling", flush=True)
                self._openr1_failed = True
                break
            self.scanned_openr1 += 1
            problem = row.get("problem", "")
            if not isinstance(problem, str) or not problem.strip():
                continue
            gold = row.get("answer")
            if not gold:
                sol = row.get("solution", "")
                if isinstance(sol, str):
                    gold = select_final_boxed(sol)
            if gold is None:
                continue
            gold_s = str(gold).strip()
            if normalize_math_answer(gold_s) is None:
                continue
            corr = row.get("correctness_math_verify")
            if isinstance(corr, list) and corr and not any(bool(x) for x in corr):
                continue
            if corr is None and row.get("correctness_count") is not None:
                try:
                    if int(row.get("correctness_count")) < 1:
                        continue
                except Exception:
                    pass
            if self.max_ref_sol_chars > 0:
                sol = row.get("solution", "")
                if isinstance(sol, str) and len(sol) > self.max_ref_sol_chars:
                    continue
                gens = row.get("generations")
                if isinstance(gens, list) and gens:
                    shortest = min((len(str(g)) for g in gens), default=0)
                    if shortest > self.max_ref_sol_chars:
                        continue
            return {
                "kind": "math", "problem": problem.strip(), "gold": gold_s,
                "id": str(row.get("uuid", f"openr1_{self.scanned_openr1}")),
                "source": "openr1_math",
            }
        return self._synthetic_math()

    def _next_mc(self) -> Dict[str, Any]:
        if self.synthetic_only:
            item = synthetic_mc_item(self.syn_idx, self.rng)
            self.syn_idx += 1
            return {"kind": "mc", **item, "source": "synthetic_mc"}
        if self.mmlu is None:
            self.mmlu = load_mmlu_mc_rows(
                max_rows=self.mmlu_rows_target,
                max_scanned=max(50, self.max_scanned // 5),
                seed=2026,
            )
        if self.mmlu_pos < len(self.mmlu):
            item = self.mmlu[self.mmlu_pos]
            self.mmlu_pos += 1
            return {"kind": "mc", **item, "source": "mmlu"}
        item = synthetic_mc_item(self.syn_idx, self.rng)
        self.syn_idx += 1
        return {"kind": "mc", **item, "source": "synthetic_mc"}

    def next_item(self) -> Dict[str, Any]:
        if self.synthetic_only:
            if self.rng.random() < self.math_ratio:
                out = self._next_math()
            else:
                out = self._next_mc()
        else:
            if self.rng.random() < self.math_ratio:
                out = self._next_math()
            else:
                out = self._next_mc()
        self.counts[out["source"]] = self.counts.get(out["source"], 0) + 1
        return out


class _PrefixedIter:
    def __init__(self, first, rest):
        self.first = first
        self.rest = rest
        self.done = False

    def __iter__(self):
        return self

    def __next__(self):
        if not self.done:
            self.done = True
            return self.first
        return next(self.rest)


def _chat_ids(tok, text: str) -> List[int]:
    return _to_ids(tok.apply_chat_template(
        [{"role": "user", "content": text}],
        add_generation_prompt=True, enable_thinking=True, tokenize=True,
    ))


def render_prompt_variant(tok, item: Dict[str, Any], rng: random.Random, prompt_max: int):
    """Return (ids, gold, prompt_text). MC choices are shuffled per rollout."""
    if item["kind"] == "math":
        text = item["problem"] + "\n\nSolve carefully and put your final answer inside \\boxed{}."
        ids = _chat_ids(tok, text)
        if len(ids) > prompt_max:
            # Keep the end of the problem/instructions; trim front if huge.
            ids = ids[-prompt_max:]
        return ids, str(item["gold"]), text

    choices = list(item["choices"])
    correct_idx = next((i for i, c in enumerate(choices) if c.get("correct")), None)
    if correct_idx is None:
        choices = [{"text": "0", "correct": True}, {"text": "1", "correct": False}]
        correct_idx = 0
    order = list(range(len(choices)))
    rng.shuffle(order)
    letters = "ABCDEFGHIJ"
    shuffled = [choices[i] for i in order]
    gold_letter = letters[order.index(correct_idx)]
    q = str(item["question"]).strip()
    opts = "\n".join(f"{letters[i]}. {shuffled[i]['text']}" for i in range(len(shuffled)))
    text = f"{q}\n\n{opts}\n\nSolve carefully and put your final choice letter ({', '.join(letters[:len(shuffled)])}) inside \\boxed{{}}."
    ids = _chat_ids(tok, text)
    if len(ids) > prompt_max:
        # Preserve final options/instructions where possible.
        keep_tail = prompt_max
        ids = ids[-keep_tail:]
    return ids, gold_letter, text


# ---------------------------------------------------------------------------
# Rollout generation with per-token sampling logprobs
# ---------------------------------------------------------------------------

@torch.inference_mode()
def generate_rollout_batch_logp(
    engine: SingleAllocGraphEngine,
    prompt_ids_list: List[List[int]],
    limits: List[int],
    eos_id: Optional[int],
    temperature: float,
    top_p: float,
    top_k: int,
    pad_id: int = 0,
) -> Tuple[List[List[int]], List[bool], List[List[float]]]:
    """Batched rollout generation with exact per-token sampling logprobs."""
    B = len(prompt_ids_list)
    if B == 0:
        return [], [], []
    assert B <= engine.B_alloc, f"batch {B} > engine B_alloc {engine.B_alloc}"
    lens = [len(x) for x in prompt_ids_list]
    max_len = max(lens)
    pad_lens = [max_len - L for L in lens]
    inp = torch.full((B, max_len), int(pad_id), dtype=torch.long, device="cuda")
    pos = torch.zeros((B, max_len), dtype=torch.long, device="cuda")
    for b, ids in enumerate(prompt_ids_list):
        pl = pad_lens[b]
        inp[b, pl:] = torch.tensor(ids, dtype=torch.long, device="cuda")
        pos[b, pl:] = torch.arange(len(ids), dtype=torch.long, device="cuda")
    logits = engine.reset_and_prefill(inp, pos, pad_lens)
    if not bool(torch.isfinite(logits).all().item()):
        raise RuntimeError("non-finite logits after GRPO rollout prefill")
    next_pos = torch.tensor([[int(L)] for L in lens], dtype=torch.long, device="cuda")
    gens: List[List[int]] = [[] for _ in range(B)]
    logps: List[List[float]] = [[] for _ in range(B)]
    hit_eos = [False] * B
    done = [int(limits[b]) <= 0 for b in range(B)]
    max_limit = max([int(x) for x in limits] + [0])
    for step in range(max_limit):
        if all(done):
            break
        nxt = sample_batch(logits, temperature, top_p, top_k)
        # Single vectorized log_softmax + gather per decode step (1 small sync for all B).
        idx = nxt.view(B, 1)
        lp_all = F.log_softmax(logits.float(), dim=-1)
        lp_tok = lp_all.gather(dim=-1, index=idx).squeeze(-1)
        nl = idx.squeeze(-1).tolist()
        lpl = lp_tok.tolist()
        for b in range(B):
            if done[b]:
                continue
            tid = int(nl[b])
            gens[b].append(tid)
            logps[b].append(float(lpl[b]))
            if eos_id is not None and tid == int(eos_id):
                hit_eos[b] = True
                done[b] = True
            elif len(gens[b]) >= int(limits[b]):
                done[b] = True
        if all(done):
            break
        if step + 1 < max_limit:
            logits = engine.decode_step(nxt, next_pos)
            next_pos = next_pos + 1
    return gens, hit_eos, logps


@torch.inference_mode()
def generate_rollout_logp(
    engine: SingleAllocGraphEngine,
    prompt_ids: List[int],
    max_new: int,
    eos_id: Optional[int],
    temperature: float,
    top_p: float,
    top_k: int,
) -> Tuple[List[int], bool, List[float]]:
    L = len(prompt_ids)
    limit = min(int(max_new), int(engine.max_global_cap - L - 1))
    if limit <= 0:
        return [], False, []
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
    pos_ids = torch.arange(L, dtype=torch.long, device="cuda").unsqueeze(0)
    logits = engine.reset_and_prefill(input_ids, pos_ids, [0])
    next_pos = torch.tensor([[L]], dtype=torch.long, device="cuda")
    gen: List[int] = []
    logps: List[float] = []
    hit_eos = False
    for step in range(limit):
        nxt = sample_batch(logits, temperature, top_p, top_k)
        tid = int(nxt.item())
        lp = float(F.log_softmax(logits.float(), dim=-1)[0, tid].item())
        gen.append(tid)
        logps.append(lp)
        if eos_id is not None and tid == eos_id:
            hit_eos = True
            break
        if step + 1 < limit:
            logits = engine.decode_step(nxt, next_pos)
            next_pos = next_pos + 1
    return gen, hit_eos, logps


def build_grpo_sample(
    tok,
    prompt_ids: List[int],
    gen_ids: List[int],
    gen_logps: List[float],
    seq_len: int,
) -> Optional[Dict[str, Any]]:
    prompt_len = min(len(prompt_ids), seq_len - 1)
    full = list(prompt_ids[:prompt_len]) + list(gen_ids)
    if len(full) > seq_len:
        full = full[:seq_len]
    real_len = len(full)
    if real_len <= prompt_len:
        return None
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    padded = full + [pad_id] * (seq_len - real_len)
    wts = [0.0] * (seq_len - 1)
    old_logp = [0.0] * (seq_len - 1)
    n_gen = min(real_len - prompt_len, len(gen_logps))
    for i in range(n_gen):
        j = prompt_len - 1 + i
        if 0 <= j < seq_len - 1:
            wts[j] = 1.0
            old_logp[j] = float(gen_logps[i])
    return {
        "ids": torch.tensor(padded, dtype=torch.long),
        "wts": torch.tensor(wts, dtype=torch.float32),
        "old_logp": torch.tensor(old_logp, dtype=torch.float32),
        "meta": {
            "prompt_len": prompt_len,
            "real_len": real_len,
            "response_tokens": max(0, real_len - prompt_len),
        },
    }


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def _save_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


def _latest_grpo_ckpt(out_dir: Path) -> Optional[Path]:
    root = out_dir / "checkpoints"
    if not root.exists():
        return None
    ds = [
        d for d in root.iterdir()
        if d.is_dir() and d.name.startswith("step_") and (d / "trainer_state.json").exists()
    ]
    if not ds:
        return None
    ds.sort(key=lambda d: int(d.name.split("_")[1]))
    return ds[-1]


def _save_grpo_ckpt(out_dir: Path, step: int, model, optimizer, state: dict, max_to_keep: int) -> Path:
    root = out_dir / "checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    final = root / f"step_{step:07d}"
    tmp = root / f".tmp_step_{step:07d}"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    torch.save(lora_state_dict(model), tmp / "adapter.pt")
    torch.save(_to_cpu(optimizer.state_dict()), tmp / "optimizer.pt")
    _save_json_atomic(tmp / "trainer_state.json", state)
    if final.exists():
        shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    if max_to_keep > 0:
        ds = sorted(
            [d for d in root.iterdir() if d.is_dir() and d.name.startswith("step_")],
            key=lambda d: int(d.name.split("_")[1]),
        )
        for old in ds[:-max_to_keep]:
            shutil.rmtree(old, ignore_errors=True)
    print(f"  [s3b-ckpt] saved {final}", flush=True)
    return final


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="Nanbeige/Nanbeige4.3-3B")
    ap.add_argument("--init-model", default="", help="3A final_model directory")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--results-dir", default="")
    ap.add_argument("--kv-preset", default="10G_loopshare_8KV")
    ap.add_argument("--window-size", type=int, default=4096)
    ap.add_argument("--sink-tokens", type=int, default=256)
    ap.add_argument("--prompt-max", type=int, default=1024)
    ap.add_argument("--train-seq-len", type=int, default=13312)
    ap.add_argument("--max-new-tokens", type=int, default=12000)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--rollout-batch-size", type=int, default=0, help="Sub-batch size for rollout decode (0 = group_size)")
    ap.add_argument("--free-engine-before-backward", action="store_true", help="Free rollout KV pool during backward to save ~3-4 GiB VRAM")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--beta", type=float, default=0.03)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--inner-epochs", type=int, default=1)
    ap.add_argument("--ckpt-every", type=int, default=1, help="source-layer checkpoint stride (1=all)")
    ap.add_argument("--lm-chunk", type=int, default=512)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--target-rollout-tokens", type=int, default=6_000_000)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--warmup-steps", type=int, default=5)
    ap.add_argument("--max-minutes", type=float, default=420.0)
    ap.add_argument("--save-every-steps", type=int, default=20)
    ap.add_argument("--max-to-keep", type=int, default=2)
    ap.add_argument("--max-scanned", type=int, default=2000)
    ap.add_argument("--max-ref-sol-chars", type=int, default=0, help="Skip OpenR1 math rows whose reference solution exceeds this char length (0 = no limit)")
    ap.add_argument("--mmlu-rows", type=int, default=300)
    ap.add_argument("--math-ratio", type=float, default=0.70)
    ap.add_argument("--synthetic-only", action="store_true")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--allow-dense-fallback", action="store_true")
    ap.add_argument("--merge-final", action="store_true", default=True)
    ap.add_argument("--no-merge-final", dest="merge_final", action="store_false")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--hf-repo", default="alfiwillianz/KVLoop")
    ap.add_argument("--hf-path-prefix", default="10G_loopshare_8KV_S3_GRPO")
    ap.add_argument("--hf-token-file", default="/root/.hf_token")
    ap.add_argument("--no-hf-upload", action="store_true")
    ap.add_argument("--dry-data", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir) if args.results_dir else (out_dir / "results" / "stage3")
    results_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"

    tok_path = args.reference
    if not Path(tok_path).exists():
        tok_path = "Nanbeige/Nanbeige4.3-3B"
    tok = AutoTokenizer.from_pretrained(tok_path, use_fast=False, trust_remote_code=True)

    prompt_src = Stage3GRPOPromptSource(
        tok, seed=args.seed, max_scanned=args.max_scanned,
        synthetic_only=args.synthetic_only, math_ratio=args.math_ratio,
        mmlu_rows=args.mmlu_rows, max_ref_sol_chars=args.max_ref_sol_chars,
    )

    if args.dry_data:
        for i in range(8):
            item = prompt_src.next_item()
            rng = random.Random(args.seed + i)
            ids, gold, text = render_prompt_variant(tok, item, rng, args.prompt_max)
            print(
                f"  {i} kind={item['kind']} source={item['source']} gold={gold!r} "
                f"prompt_tok={len(ids)} question={text[:160]!r}",
                flush=True,
            )
        print(f"[s3b-dry-data] OK counts={prompt_src.counts} openr1_scanned={prompt_src.scanned_openr1}", flush=True)
        return 0

    if args.load_in_4bit:
        args.merge_final = False
        print("[s3b] 4-bit base detected; disabling final LoRA merge (adapter-only output)", flush=True)

    if not args.init_model:
        raise RuntimeError("--init-model (3A final_model directory) is required")
    eff_repo = "" if args.no_hf_upload else args.hf_repo.strip()
    htok = _preflight_hf_auth(eff_repo, args.hf_token_file)
    torch.manual_seed(args.seed)

    effective_seq_len = max(args.train_seq_len, args.prompt_max + args.max_new_tokens + 16)
    if effective_seq_len != args.train_seq_len:
        print(
            f"[s3b] note: train_seq_len raised {args.train_seq_len} -> {effective_seq_len} "
            f"to fit prompt_max+max_new",
            flush=True,
        )
    args.train_seq_len = effective_seq_len

    print(
        f"=== STAGE 3B GRPO | init={args.init_model} | seq={args.train_seq_len} G={args.group_size} "
        f"lora r={args.lora_rank} alpha={args.lora_alpha} lr={args.lr} beta={args.beta} "
        f"max_new={args.max_new_tokens} target_rollout_tokens={args.target_rollout_tokens} ===",
        flush=True,
    )

    if Path(args.init_model).is_dir():
        ref_modeling_dir = Path(args.init_model)
    else:
        ref_modeling_dir = find_ref_modeling_dir()
    if args.load_in_4bit:
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["lm_head"],
        )
        student = AutoModelForCausalLM.from_pretrained(
            args.init_model, quantization_config=bnb, device_map={"": 0},
            trust_remote_code=True, attn_implementation="sdpa",
        )
    else:
        student = load_model(args.init_model)
    class _C:
        pass
    c = _C()
    c.num_hidden_layers = int(student.config.num_hidden_layers)
    c.num_loops = int(getattr(student.config, "num_loops", 2))
    kv_cfg = build_kv_config(args.kv_preset, c, args.window_size, args.sink_tokens)
    patch_nanbeige_hybrid_kv(student, kv_cfg)
    _apply_cfg_metadata(student, kv_cfg, args.window_size, args.sink_tokens)

    lora_params = apply_grpo_lora(student, r=args.lora_rank, alpha=args.lora_alpha)
    print(f"[s3b] LoRA trainable params={sum(p.numel() for p in lora_params):,} ({len(lora_params)} tensors)", flush=True)

    # Optimizer: AdamW 8-bit (plan) with fused AdamW fallback.
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(lora_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
        opt_name = "AdamW8bit"
    except Exception as e:  # noqa: BLE001
        print(f"[s3b] AdamW8bit unavailable ({e}); using torch AdamW fused", flush=True)
        optimizer = torch.optim.AdamW(lora_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay, fused=True)
        opt_name = "AdamW-fused"
    print(f"[s3b] optimizer={opt_name}", flush=True)

    enable_flex_training_attention(student, args.train_seq_len)
    flex_ok = preflight_flex(student, args.train_seq_len)
    if not flex_ok:
        if not args.allow_dense_fallback:
            raise RuntimeError("flex preflight failed for GRPO train_seq_len")
        from distill_a100 import disable_flex
        disable_flex(student)
        print("[s3b] WARNING: using dense attention fallback", flush=True)

    special = _resolve_special_ids(tok)
    eos_id = int(special.get("eos", special.get("im_end", -1)))
    eos_text = tok.decode([eos_id], skip_special_tokens=False) if eos_id >= 0 else ""
    reward_cfg = RewardConfig(max_new_tokens=args.max_new_tokens)

    # ---------------- resume ----------------
    latest = _latest_grpo_ckpt(out_dir) if args.resume else None
    state: Dict[str, Any] = {
        "stage": "3B", "step": 0, "rollout_tokens": 0,
        "history": [], "prompt_counts": {}, "seed": args.seed,
        "train_seq_len": args.train_seq_len, "group_size": args.group_size,
        "beta": args.beta, "clip_eps": args.clip_eps,
    }
    if args.resume and latest is not None:
        if (latest / "adapter.pt").exists():
            n = load_lora_state_dict(student, torch.load(latest / "adapter.pt", map_location="cpu", weights_only=False))
            print(f"[s3b] loaded LoRA adapter ({n} tensors) from {latest}", flush=True)
        if (latest / "optimizer.pt").exists():
            try:
                sd = torch.load(latest / "optimizer.pt", map_location="cuda", weights_only=False)
                optimizer.load_state_dict(sd)
                print(f"[s3b] loaded optimizer state from {latest}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[s3b] WARNING: optimizer resume failed: {e}", flush=True)
        if state_path.exists():
            try:
                loaded = json.loads(state_path.read_text())
                for k in ("step", "rollout_tokens", "history", "prompt_counts"):
                    if k in loaded:
                        state[k] = loaded[k]
            except Exception:
                pass
        else:
            try:
                loaded = json.loads((latest / "trainer_state.json").read_text())
                for k in ("step", "rollout_tokens", "history", "prompt_counts"):
                    if k in loaded:
                        state[k] = loaded[k]
            except Exception:
                pass
        print(
            f"[s3b] resumed step={state['step']} rollout_tokens={state['rollout_tokens']:,}",
            flush=True,
        )

    # Persistent batched rollout engine (sub-batched by rollout_batch_size for smaller GPUs).
    student.eval()
    set_lora_enabled(student, True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    gen_batch_size = max(1, min(int(args.group_size), int(args.rollout_batch_size) if args.rollout_batch_size > 0 else int(args.group_size)))
    engine = SingleAllocGraphEngine(
        student, student.config, batch_size=gen_batch_size,
        max_global_cap=args.train_seq_len, max_pad=args.prompt_max,
        glob_bucket_step=2048, device="cuda",
    )
    print(
        f"[s3b] rollout engine B={gen_batch_size} KV={engine.kv_allocated_bytes()/2**30:.2f}GiB "
        f"max_global_cap={engine.max_global_cap} slide_cap={engine.slide_cap}",
        flush=True,
    )

    step = int(state["step"])
    rollout_tokens = int(state["rollout_tokens"])
    history: List[dict] = list(state.get("history", []))
    prompt_counts: Dict[str, int] = dict(state.get("prompt_counts", {}))
    t_wall0 = time.perf_counter()
    t_log = time.perf_counter()
    last_ckpt_step = -1
    aborted = False

    def get_lr() -> float:
        if args.max_steps > 0:
            total = max(1, args.max_steps)
            prog = min(1.0, step / total)
        else:
            prog = min(1.0, rollout_tokens / max(1, args.target_rollout_tokens))
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(1, args.warmup_steps)
        cprog = min(1.0, max(0.0, (prog - 0.05) / 0.95))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * cprog)))

    def write_state() -> None:
        state.update({
            "step": step, "rollout_tokens": rollout_tokens,
            "history": history, "prompt_counts": prompt_counts,
            "wall_min": round((time.perf_counter() - t_wall0) / 60.0, 2),
        })
        _save_json_atomic(state_path, state)
        try:
            dst = results_dir / "state.json"
            if dst.resolve() != state_path.resolve():
                shutil.copy2(state_path, dst)
        except Exception:
            pass

    try:
        while True:
            if args.max_steps > 0 and step >= args.max_steps:
                break
            if args.target_rollout_tokens > 0 and args.max_steps == 0 and rollout_tokens >= args.target_rollout_tokens:
                break
            if args.max_minutes > 0 and (time.perf_counter() - t_wall0) / 60.0 >= args.max_minutes:
                print(f"[s3b] HARD TIME CAP ({args.max_minutes}m) reached at step {step}", flush=True)
                break

            item = prompt_src.next_item()
            prompt_counts[item["source"]] = prompt_counts.get(item["source"], 0) + 1
            group_rng = random.Random(args.seed * 1000003 + step * 9973)
            prompts = []
            for g in range(args.group_size):
                ids, gold, text = render_prompt_variant(tok, item, group_rng, args.prompt_max)
                prompts.append({"ids": ids, "gold": gold, "text": text})

            student.eval()
            set_lora_enabled(student, True)
            if engine is None:
                engine = SingleAllocGraphEngine(
                    student, student.config, batch_size=gen_batch_size,
                    max_global_cap=args.train_seq_len, max_pad=args.prompt_max,
                    glob_bucket_step=2048, device="cuda",
                )
            group_samples: List[Dict[str, Any]] = []
            group_rewards: List[float] = []
            traces: List[Dict[str, Any]] = []
            step_gen_tokens = 0
            t_gen0 = time.perf_counter()
            with torch.inference_mode():
                gens: List[List[int]] = []
                hits: List[bool] = []
                logps_list: List[List[float]] = []
                for bi in range(0, len(prompts), gen_batch_size):
                    sub = prompts[bi:bi + gen_batch_size]
                    rng_seed = int(args.seed) + step * 100003 + bi * 97
                    torch.manual_seed(rng_seed)
                    torch.cuda.manual_seed_all(rng_seed)
                    p_ids_list = [pr["ids"] for pr in sub]
                    p_limits = [min(int(args.max_new_tokens), int(engine.max_global_cap - len(ids) - 1)) for ids in p_ids_list]
                    g_sub, h_sub, l_sub = generate_rollout_batch_logp(
                        engine, p_ids_list, p_limits, eos_id,
                        args.temperature, args.top_p, args.top_k, pad_id=pad_id,
                    )
                    gens.extend(g_sub)
                    hits.extend(h_sub)
                    logps_list.extend(l_sub)
                for g, pr in enumerate(prompts):
                    gen_ids = gens[g]
                    hit_eos = hits[g]
                    gen_logps = logps_list[g]
                    raw_text = tok.decode(gen_ids, skip_special_tokens=False)
                    reward_text = raw_text.replace(eos_text, "") if eos_text else raw_text
                    rb = compute_reward(
                        reward_text, pr["gold"], kind=item["kind"],
                        token_count=len(gen_ids), hit_eos=hit_eos, cfg=reward_cfg,
                    )
                    group_rewards.append(float(rb.total))
                    step_gen_tokens += len(gen_ids)
                    sample = build_grpo_sample(tok, pr["ids"], gen_ids, gen_logps, args.train_seq_len)
                    if sample is not None:
                        sample["meta"].update({
                            "kind": item["kind"], "source": item["source"],
                            "gold": pr["gold"], "reward": rb.total,
                            "correct": rb.matched, "format": rb.format_valid,
                            "g_index": g,
                        })
                        group_samples.append(sample)
                    traces.append({
                        "step": step, "g": g, "kind": item["kind"], "source": item["source"],
                        "gold": pr["gold"], "prompt_tokens": len(pr["ids"]),
                        "response_tokens": len(gen_ids), "hit_eos": bool(hit_eos),
                        "truncated": not bool(hit_eos),
                        "reward": rb.total, "correct": rb.matched, "format": rb.format_valid,
                        "length_penalty": rb.length, "boxed": rb.boxed,
                        "rep_loop": _detect_rep_loop(raw_text),
                        "prompt_preview": pr["text"][:200],
                        "text_tail": raw_text[-500:],
                    })

            gen_s = time.perf_counter() - t_gen0
            if getattr(args, "free_engine_before_backward", False) and engine is not None:
                del engine
                engine = None
                gc.collect()
                torch.cuda.empty_cache()
            rollout_tokens += step_gen_tokens
            n = len(group_rewards)
            mean_r = sum(group_rewards) / max(1, n)
            if n > 1:
                var = sum((r - mean_r) ** 2 for r in group_rewards) / n
                std = math.sqrt(max(0.0, var))
            else:
                std = 0.0
            denom = std if std > 1e-6 else 1.0
            advantages = [(r - mean_r) / denom for r in group_rewards]
            adv_mean = sum(advantages) / max(1, len(advantages))
            correct_rate = sum(1 for t in traces if t["correct"]) / max(1, len(traces))
            format_rate = sum(1 for t in traces if t["format"]) / max(1, len(traces))

            # Save rollout traces.
            try:
                tdir = out_dir / "rollout_traces"
                tdir.mkdir(parents=True, exist_ok=True)
                with (tdir / f"step_{step:05d}.jsonl").open("w") as f:
                    for tr in traces:
                        f.write(json.dumps(tr) + "\n")
            except Exception as e:  # noqa: BLE001
                print(f"[s3b] WARNING: trace save failed: {e}", flush=True)

            # GRPO update over the group.
            student.train()
            epoch_stats = []
            cur_lr = get_lr()
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            for epoch in range(max(1, args.inner_epochs)):
                optimizer.zero_grad(set_to_none=True)
                for p in lora_params:
                    p.grad = None
                kl_sum = pol_sum = ratio_sum = clip_sum = 0.0
                n_valid = 0
                for i, sample in enumerate(group_samples):
                    # Keep the rollout's original group index so skipped/empty rollouts
                    # never shift the advantage alignment.
                    g_idx = int(sample["meta"].get("g_index", i))
                    adv_i = advantages[g_idx] if g_idx < len(advantages) else 0.0
                    x = sample["ids"].unsqueeze(0).cuda()
                    targets = x[0, 1:].contiguous()
                    w = sample["wts"].cuda()
                    old = sample["old_logp"].cuda()
                    set_lora_enabled(student, False)
                    with torch.no_grad():
                        h_ref = student_forward_fast(
                            student, x, kv_cfg, ckpt_every=args.ckpt_every, compiled_mods=None,
                        )
                    set_lora_enabled(student, True)
                    h_s = student_forward_fast(
                        student, x, kv_cfg, ckpt_every=args.ckpt_every, compiled_mods=None,
                    )
                    st = online_grpo_analytic_backward(
                        student.lm_head, student.lm_head, h_ref, h_s, targets, w, old,
                        advantage=float(adv_i), beta=args.beta, clip_eps=args.clip_eps,
                        lm_chunk=args.lm_chunk, grad_scale=1.0 / max(1, len(group_samples)),
                    )
                    kl_sum += st["kl"]; pol_sum += st["policy_loss"]
                    ratio_sum += st["mean_ratio"]; clip_sum += st["clip_frac"]
                    n_valid += 1
                    del h_ref, h_s, x, targets, w, old
                set_lora_enabled(student, True)
                if n_valid > 0:
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(lora_params, args.grad_clip)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                for p in lora_params:
                    p.grad = None
                epoch_stats.append({
                    "epoch": epoch,
                    "kl": round(kl_sum / max(1, n_valid), 5),
                    "policy_loss": round(pol_sum / max(1, n_valid), 5),
                    "mean_ratio": round(ratio_sum / max(1, n_valid), 5),
                    "clip_frac": round(clip_sum / max(1, n_valid), 5),
                })

            step += 1
            now = time.perf_counter()
            tps = step_gen_tokens / max(gen_s, 1e-6)
            peak = torch.cuda.max_memory_allocated() / 2**30
            es = epoch_stats[-1]
            hist_entry = {
                "step": step, "rollout_tokens": rollout_tokens,
                "step_rollout_tokens": step_gen_tokens,
                "avg_reward": round(mean_r, 4), "reward_std": round(std, 4),
                "correct_rate": round(correct_rate, 4), "format_rate": round(format_rate, 4),
                "advantage_abs_mean": round(sum(abs(a) for a in advantages) / max(1, len(advantages)), 4),
                "kind": item["kind"], "source": item["source"],
                "lr": cur_lr, "kl": es["kl"], "policy_loss": es["policy_loss"],
                "mean_ratio": es["mean_ratio"], "clip_frac": es["clip_frac"],
                "gen_tok_s": round(tps, 1), "peak_gib": round(peak, 2),
                "wall_min": round((now - t_wall0) / 60.0, 2),
            }
            history.append(hist_entry)
            write_state()
            print(
                f"  [s3b] step {step} | tok={rollout_tokens/1e6:5.2f}M (+{step_gen_tokens}) "
                f"kind={item['kind']:4s} reward={mean_r:+.2f}±{std:.2f} "
                f"corr={100*correct_rate:.0f}% fmt={100*format_rate:.0f}% "
                f"KL={es['kl']:.4f} pol={es['policy_loss']:+.4f} clip={100*es['clip_frac']:.1f}% "
                f"lr={cur_lr:.1e} {tps:.0f} tok/s peak={peak:.1f}GiB wall={(now-t_wall0)/60:.1f}m",
                flush=True,
            )

            if args.save_every_steps > 0 and step % args.save_every_steps == 0 and step != last_ckpt_step:
                _save_grpo_ckpt(out_dir, step, student, optimizer, state, args.max_to_keep)
                last_ckpt_step = step

        # final checkpoint + merged model
        write_state()
        if step > 0 and step != last_ckpt_step:
            _save_grpo_ckpt(out_dir, step, student, optimizer, state, args.max_to_keep)
        write_state()
        torch.save(lora_state_dict(student), out_dir / "lora_adapter.pt")
        final_dir = out_dir / "final_model"
        merged = False
        if args.merge_final and not args.load_in_4bit:
            set_lora_enabled(student, True)
            merged = merge_all_lora_grpo(student)
        if merged:
            _save_model_dir_lowmem(
                student, tok, kv_cfg, final_dir, ref_modeling_dir,
                args.window_size, args.sink_tokens, step=step,
                tokens_seen=rollout_tokens, history=history, seq_len=args.train_seq_len,
            )
            print(f"[s3b] merged final_model saved to {final_dir}", flush=True)
        else:
            print("[s3b] final model left as base + lora_adapter.pt (no merge)", flush=True)
        if eff_repo:
            try:
                from huggingface_hub import HfApi
                api = HfApi(token=htok)
                if merged and final_dir.exists():
                    api.upload_folder(
                        repo_id=eff_repo, repo_type="model", folder_path=str(final_dir),
                        path_in_repo=f"{args.hf_path_prefix}/final_model",
                        commit_message="Upload Stage 3B GRPO final_model",
                    )
                api.upload_file(
                    repo_id=eff_repo, repo_type="model", path_or_fileobj=str(out_dir / "state.json"),
                    path_in_repo=f"{args.hf_path_prefix}/state.json",
                    commit_message="Upload Stage 3B state.json",
                )
                api.upload_file(
                    repo_id=eff_repo, repo_type="model", path_or_fileobj=str(out_dir / "lora_adapter.pt"),
                    path_in_repo=f"{args.hf_path_prefix}/lora_adapter.pt",
                    commit_message="Upload Stage 3B lora_adapter.pt",
                )
                print("[s3b] HF upload DONE", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[s3b] WARNING: HF upload failed: {e}", flush=True)
        print(
            f"=== S3B DONE: step={step} rollout_tokens={rollout_tokens:,} "
            f"wall={(time.perf_counter()-t_wall0)/60:.1f}m ===",
            flush=True,
        )
        return 0
    finally:
        try:
            del engine
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(main())
