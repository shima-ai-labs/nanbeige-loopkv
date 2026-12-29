#!/usr/bin/env python3
"""Stage 3A — on-policy distillation (reverse KL on student rollouts) for 10G_loopshare_8KV.

Implements STAGE3_PLAN.md section 3:
  * student = S2 v2 final (10G_loopshare_8KV, W=4096, sink=256)
  * teacher = stock Nanbeige4.3-3B (all-global), frozen
  * per cycle: generate 32 rollouts (16 prompts x 2 samples, temp 0.8/top_p 0.95/top_k 20)
  * on-policy batch: per-token reverse KL(student || teacher), response w=1,
    final-answer w=2, prompt/pad w=0, truncated rollouts kept at w=0.25
  * replay batch (20%): forward KL + CE 0.1, answer w=2, thinking w=1, no post-window boost
  * full-param trunk; embeddings/lm_head frozen; FP32 master weights; Muon + AdamW, lr 2e-6
  * rolling checkpoints with optimizer.pt + async HF backup; resumable state.json
  * internal gates: rollout truncation > 70% alert, reverse KL improvement check

Chunked execution is supported for the STAGE3_PLAN 2M-token gate:
  first run  --stop-at-onpolicy-tokens 2000000  (same --target-onpolicy-tokens 12000000)
  eject/run GPQA-32 eval in scripts/run_stage3.sh, then re-run with --resume.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import sys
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
    _to_cpu,
    build_kv_config,
    disable_flex,
    find_latest_checkpoint,
    load_model,
    preflight_flex,
    student_forward_fast,
)
from distill_research_v2 import find_ref_modeling_dir
from eval_aime_local import SingleAllocGraphEngine, sample_batch
from kl import online_full_vocab_kl_analytic_backward, online_reverse_kl_analytic_backward
from stage2_v2 import _preflight_hf_auth, _save_model_dir_lowmem
from stage3_data import Stage3PromptSource, Stage3ReplaySource
from transformers import AutoTokenizer


_ZW_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff]")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _to_ids(x) -> List[int]:
    """Normalize tokenizer output (list / Encoding / BatchEncoding) to List[int]."""
    if hasattr(x, "ids"):
        x = x.ids
    elif isinstance(x, dict):
        x = x["input_ids"]
    elif hasattr(x, "input_ids"):
        x = x.input_ids
    if isinstance(x, list) and x and hasattr(x[0], "ids"):
        x = x[0].ids
    if isinstance(x, list) and x and isinstance(x[0], list):
        x = x[0]
    return [int(t) for t in x]


def _resolve_special_ids(tok) -> Dict[str, int]:
    """Find the zero-width-space-added special tokens by stripped name."""
    vocab = tok.get_vocab()
    found: Dict[str, int] = {}
    for k, v in vocab.items():
        kk = _ZW_RE.sub("", k)
        if "think" in kk and kk.startswith("<"):
            if kk.startswith("</"):
                found.setdefault("think_end", int(v))
            else:
                found.setdefault("think_start", int(v))
        elif "im_end" in kk:
            found.setdefault("im_end", int(v))
        elif "im_start" in kk:
            found.setdefault("im_start", int(v))
    if tok.eos_token_id is not None:
        found["eos"] = int(tok.eos_token_id)
    if "think_end" not in found:
        raise ValueError(f"could not resolve </think\u200b> token from tokenizer: {found}")
    return found


def _find_last_subsequence(ids: List[int], pattern: List[int], start: int = 0) -> int:
    if not pattern or len(pattern) > len(ids):
        return -1
    n, m = len(ids), len(pattern)
    for i in range(n - m, start - 1, -1):
        if ids[i:i + m] == pattern:
            return i
    return -1


def _apply_cfg_metadata(model, kv_cfg: HybridKVConfig, window_size: int, sink_tokens: int) -> None:
    model.config.sliding_window = int(window_size)
    model.config.sliding_window_sink_tokens = int(sink_tokens)
    model.config.sliding_window_pattern = [w is not None for w in kv_cfg.window_sizes]
    model.config.shared_kv_from = kv_cfg.shared_kv_from
    model.config.hybrid_layer_types = [
        "sliding_attention" if (w is not None and kv_cfg.shared_kv_from[i] is None)
        else ("shared_kv" if kv_cfg.shared_kv_from[i] is not None else "full_attention")
        for i, w in enumerate(kv_cfg.window_sizes)
    ]


def _detect_rep_loop(text: str) -> bool:
    if len(text) < 600:
        return False
    tail = text[-600:]
    for unit in (20, 40, 80):
        chunk = tail[-unit:]
        if chunk.strip() and tail.count(chunk) >= 4:
            return True
    return False


def _find_rep_tail_cutoff(ids: List[int], start: int = 0, units: Tuple[int, ...] = (16, 32, 64), min_reps: int = 3) -> Optional[int]:
    """Return the first index where a repeating token n-gram loop begins.

    Scans ``ids[start:]`` for ``min_reps`` consecutive identical blocks of length
    ``u`` in ``units``. Returns the start of the *second* repetition (keeping the
    first occurrence so the model sees the statement once, while masking the
    looping tail), or ``None`` if no consecutive repetition is found.
    """
    n = len(ids)
    earliest: Optional[int] = None
    for u in units:
        need = u * min_reps
        if n - start < need:
            continue
        i = start
        limit = n - need
        while i <= limit:
            block = ids[i:i + u]
            if all(ids[i + r * u:i + (r + 1) * u] == block for r in range(1, min_reps)):
                cut = i + u
                if earliest is None or cut < earliest:
                    earliest = cut
                break
            i += 1
    return earliest


def _sync_results_file(src: Path, results_dir: Optional[Path]) -> None:
    if results_dir is None:
        return
    try:
        results_dir.mkdir(parents=True, exist_ok=True)
        dst = results_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Rollout generation (B=1, zero-copy ring KV + CUDAGraph engine from eval)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def generate_rollout_batch(
    engine: SingleAllocGraphEngine,
    prompt_ids_list: List[List[int]],
    limits: List[int],
    eos_id: Optional[int],
    temperature: float,
    top_p: float,
    top_k: int,
    pad_id: int = 0,
) -> Tuple[List[List[int]], List[bool]]:
    """Batched rollout generation with left-padded prompts and per-sequence caps."""
    B = len(prompt_ids_list)
    if B == 0:
        return [], []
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
        raise RuntimeError("non-finite logits after rollout prefill; refusing to sample")
    next_pos = torch.tensor([[int(L)] for L in lens], dtype=torch.long, device="cuda")
    gens: List[List[int]] = [[] for _ in range(B)]
    hit_eos = [False] * B
    done = [int(limits[b]) <= 0 for b in range(B)]
    max_limit = max([int(x) for x in limits] + [0])
    for _step in range(max_limit):
        if all(done):
            break
        if (_step & 255) == 0 and not bool(torch.isfinite(logits).all().item()):
            raise RuntimeError("non-finite logits during rollout decode; refusing to sample")
        nxt = sample_batch(logits, temperature, top_p, top_k)
        nl = nxt.tolist()
        for b in range(B):
            if done[b]:
                continue
            tid = int(nl[b])
            gens[b].append(tid)
            if eos_id is not None and tid == int(eos_id):
                hit_eos[b] = True
                done[b] = True
            elif len(gens[b]) >= int(limits[b]):
                done[b] = True
        if all(done):
            break
        logits = engine.decode_step(nxt, next_pos)
        next_pos = next_pos + 1
    return gens, hit_eos


@torch.inference_mode()
def generate_rollout(
    engine: SingleAllocGraphEngine,
    prompt_ids: List[int],
    max_new: int,
    seq_len: int,
    eos_id: Optional[int],
    temperature: float,
    top_p: float,
    top_k: int,
) -> Tuple[List[int], bool]:
    L = len(prompt_ids)
    limit = min(int(max_new), int(seq_len - L))
    if limit <= 0:
        return [], False
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
    pos_ids = torch.arange(L, dtype=torch.long, device="cuda").unsqueeze(0)
    logits = engine.reset_and_prefill(input_ids, pos_ids, [0])
    next_pos = torch.tensor([[L]], dtype=torch.long, device="cuda")
    gen: List[int] = []
    hit_eos = False
    for _ in range(limit):
        nxt = sample_batch(logits, temperature, top_p, top_k)
        tid = int(nxt.item())
        gen.append(tid)
        if eos_id is not None and tid == eos_id:
            hit_eos = True
            break
        logits = engine.decode_step(nxt, next_pos)
        next_pos = next_pos + 1
    return gen, hit_eos


# ---------------------------------------------------------------------------
# Training-sample construction
# ---------------------------------------------------------------------------

def build_rollout_sample(
    tok,
    prompt_ids: List[int],
    gen_ids: List[int],
    hit_eos: bool,
    seq_len: int,
    think_end_id: int,
    boxed_prefix_ids: List[int],
    trunc_weight: float = 0.0,
    answer_weight: float = 2.0,
    unclosed_weight: float = 1.0,
    mask_term_ids: Optional[set] = None,
    mask_rep_tails: bool = False,
) -> Optional[Dict]:
    """Full-sequence rollout sample with Stage-3A token weights.

    Response tokens (prompt/pad weight 0) get 1.0; tokens from the final-answer
    section (after the last ``</think\u200b>``, or from the last ``\\boxed{`` when
    no close tag is present) get ``answer_weight``. Truncated rollouts (no EOS)
    have all response weights scaled by ``trunc_weight`` (default 0.0 to avoid
    reinforcing runaway tails). Optional ``unclosed_weight`` downweights EOS
    rollouts lacking a close tag or ``\\boxed{``. When ``mask_term_ids`` is
    provided, positions whose *target* token is a termination token are masked
    to 0 so reverse-KL cannot suppress ``</think>``/``<|im_end|>``/EOS. When
    ``mask_rep_tails`` is True, tokens inside consecutive repeating n-gram loops
    are masked to 0 starting from the second repetition.
    """
    full = list(prompt_ids) + list(gen_ids)
    if len(full) > seq_len:
        full = full[:seq_len]
    real_len = len(full)
    if real_len < 2:
        return None
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    padded = full + [pad_id] * (seq_len - real_len)
    wts = [0.0] * (seq_len - 1)
    prompt_len = min(len(prompt_ids), real_len)

    ans_idx = _find_last_subsequence(full, [think_end_id], start=prompt_len)
    answer_start = ans_idx + 1 if ans_idx >= 0 else None
    if answer_start is None and boxed_prefix_ids:
        bidx = _find_last_subsequence(full, boxed_prefix_ids, start=prompt_len)
        if bidx >= 0:
            answer_start = bidx

    closed = answer_start is not None
    scale = (1.0 if hit_eos else float(trunc_weight)) * (1.0 if closed else float(unclosed_weight))
    rep_cutoff = _find_rep_tail_cutoff(full, start=prompt_len) if mask_rep_tails else None
    rep_masked = 0
    term_masked = 0
    if scale > 0.0:
        for t in range(max(1, prompt_len), real_len):
            if rep_cutoff is not None and t >= rep_cutoff:
                rep_masked += 1
                continue
            if mask_term_ids and full[t] in mask_term_ids:
                term_masked += 1
                continue
            base = answer_weight if (answer_start is not None and t >= answer_start) else 1.0
            wts[t - 1] = base * scale
    return {
        "ids": torch.tensor(padded, dtype=torch.long),
        "wts": torch.tensor(wts, dtype=torch.float32),
        "meta": {
            "source": "rollout",
            "prompt_len": prompt_len,
            "real_len": real_len,
            "response_tokens": max(0, real_len - prompt_len),
            "answer_start": answer_start,
            "hit_eos": bool(hit_eos),
            "truncated": not bool(hit_eos),
            "closed": closed,
            "rep_cutoff": rep_cutoff,
            "rep_masked_tokens": rep_masked,
            "term_masked_tokens": term_masked,
            "weighted_tokens": sum(1 for v in wts if v > 0.0),
        },
    }


def remap_replay_weights(sample: Dict, window_size: int) -> Dict:
    """Convert S2 v2 replay weights to Stage-3A replay weights.

    S2: prompt 0.25, thinking 0.5, ramp 1.0, answer 4.0, post-window x1.5.
    S3A: prompt/context ~0.25, thinking 1.0, answer 2.0, no post-window multiplier.
    Synthetic retrieval/var-tracking keeps its low filler weight (<= 0.05).
    """
    w = sample["wts"].clone()
    real_len = int(sample["meta"]["real_len"])
    ans_start = int(sample["meta"]["ans_start"])
    new = torch.zeros_like(w)
    n = min(int(w.shape[0]), max(0, real_len - 1))
    for i in range(n):
        old = float(w[i])
        if old <= 0.0:
            continue
        t = i + 1
        if t >= ans_start:
            nv = 2.0
        elif old <= 0.05:
            nv = old
        elif old <= 0.4:
            nv = 0.25
        else:
            nv = 1.0
        new[i] = nv
    out = dict(sample)
    out["wts"] = new
    out["meta"] = dict(sample["meta"])
    out["meta"]["stage3_remapped"] = True
    return out


# ---------------------------------------------------------------------------
# Rolling HF uploader with Stage-3 labels + auto-squash
# ---------------------------------------------------------------------------

class _RollingHFUploaderS3:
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
        self._thread = None

    def submit(self, ckpt_dir: Path, step: int) -> bool:
        if not self.enabled:
            return False
        if self._thread is not None and self._thread.is_alive():
            print(f"  [s3-hf-rolling] prior upload active; skipping step {step}", flush=True)
            return False
        if self.stage_dir.exists():
            shutil.rmtree(self.stage_dir, ignore_errors=True)
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        for f in ckpt_dir.iterdir():
            if f.is_file() and f.name != "optimizer.pt":
                os.link(f, self.stage_dir / f.name)
        import threading
        self._thread = threading.Thread(target=self._run, args=(step,), daemon=True)
        self._thread.start()
        return True

    def _run(self, step: int) -> None:
        t0 = time.perf_counter()
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=self.htok)
            print(f"  [s3-hf-rolling] uploading step {step} -> {self.hf_repo}/{self.prefix}/rolling_ckpt ...", flush=True)
            api.upload_folder(
                repo_id=self.hf_repo, repo_type="model",
                folder_path=str(self.stage_dir),
                path_in_repo=f"{self.prefix}/rolling_ckpt",
                commit_message=f"Rolling backup Stage 3A step {step}",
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
                        commit_message=f"Squash Stage 3A rolling history (step {step})",
                    )
                    self.uploads_since_squash = 0
                    payload["uploads_since_squash"] = 0
                    payload["last_squashed_step"] = step
                    payload["last_squash_sec"] = round(time.perf_counter() - t_sq, 1)
                    print(f"  [s3-hf-rolling] squash DONE ({payload['last_squash_sec']}s)", flush=True)
                except Exception as se:  # noqa: BLE001
                    payload["last_squash_error"] = str(se)
                    print(f"  [s3-hf-rolling] WARNING: squash failed: {se}", flush=True)
            self.status_path.write_text(json.dumps(payload, indent=2))
            print(f"  [s3-hf-rolling] step {step} backup DONE ({payload['sec']}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            self.status_path.write_text(json.dumps({"ok": False, "step": step, "error": str(e)}, indent=2))
            print(f"  [s3-hf-rolling] WARNING: step {step} backup failed: {e}", flush=True)
        finally:
            shutil.rmtree(self.stage_dir, ignore_errors=True)

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)


def _upload_final_s3(out_dir: Path, final_dir: Path, hf_repo: str, prefix: str, htok: str, squash_every: int):
    if not hf_repo:
        return
    from huggingface_hub import HfApi
    prefix = prefix.strip("/")
    done_path = out_dir / "hf_upload_done.json"
    try:
        api = HfApi(token=htok)
        print(f"[s3-hf] uploading final_model -> {hf_repo}/{prefix}/final_model ...", flush=True)
        api.upload_folder(
            repo_id=hf_repo, repo_type="model",
            folder_path=str(final_dir), path_in_repo=f"{prefix}/final_model",
            commit_message="Upload Stage 3A final_model (10G_loopshare_8KV, on-policy OPD)",
        )
        for fn in ("state.json", "gates.json", "train.log"):
            fp = out_dir / fn
            if fp.exists():
                api.upload_file(
                    repo_id=hf_repo, repo_type="model", path_or_fileobj=str(fp),
                    path_in_repo=f"{prefix}/{fn}", commit_message=f"Upload Stage 3A {fn}",
                )
        done_path.write_text(json.dumps({"ok": True, "repo": hf_repo, "prefix": prefix}, indent=2))
        print("[s3-hf] upload DONE!", flush=True)
        if squash_every > 0:
            try:
                api.super_squash_history(repo_id=hf_repo, repo_type="model", commit_message=f"Final squash after Stage 3A ({prefix})")
                print("[s3-hf] final squash DONE!", flush=True)
            except Exception as se:  # noqa: BLE001
                print(f"[s3-hf] WARNING: final squash failed: {se}", flush=True)
    except Exception as e:  # noqa: BLE001
        done_path.write_text(json.dumps({"ok": False, "repo": hf_repo, "prefix": prefix, "error": str(e)}, indent=2))
        print(f"[s3-hf] WARNING: final upload failed: {e}", flush=True)
        return


# ---------------------------------------------------------------------------
# State, gates, checkpoint helpers
# ---------------------------------------------------------------------------

def _save_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


def _save_optimizer_torch(path: Path, opt_bundle: dict) -> None:
    osd = {
        "optimizer": opt_bundle["name"],
        "master_2d": _to_cpu(opt_bundle["master_2d"]),
        "master_other": _to_cpu(opt_bundle["master_other"]),
        "opt_main": _to_cpu(opt_bundle["opt_main"].state_dict()),
        "opt_other": _to_cpu(opt_bundle["opt_other"].state_dict()) if opt_bundle["opt_other"] is not None else None,
    }
    torch.save(osd, path)
    del osd
    gc.collect()


def _load_optimizer_torch(path: Path, opt_bundle: dict) -> bool:
    if not path.exists():
        return False
    try:
        osd = torch.load(path, map_location="cuda", weights_only=False)
    except TypeError:
        osd = torch.load(path, map_location="cuda")
    m2 = opt_bundle["master_2d"]
    mo = opt_bundle["master_other"]
    with torch.no_grad():
        for dst, src in zip(m2, osd["master_2d"]):
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        for dst, src in zip(mo, osd["master_other"]):
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
    opt_bundle["opt_main"].load_state_dict(osd["opt_main"])
    if opt_bundle["opt_other"] is not None and osd.get("opt_other") is not None:
        opt_bundle["opt_other"].load_state_dict(osd["opt_other"])
    del osd
    gc.collect()
    return True


def _save_s3_checkpoint(
    *,
    out_dir: Path,
    student,
    tok,
    kv_cfg: HybridKVConfig,
    ref_modeling_dir: Optional[Path],
    args,
    step: int,
    state: dict,
    opt_bundle: dict,
    history: list,
    save_optimizer: bool,
) -> Path:
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    final = ckpt_root / f"step_{step:07d}"
    tmp = ckpt_root / f".tmp_step_{step:07d}"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    t0 = time.perf_counter()
    _save_model_dir_lowmem(
        student, tok, kv_cfg, tmp, ref_modeling_dir,
        args.window_size, args.sink_tokens, step=step,
        tokens_seen=int(state.get("tokens_seen", 0)), history=history,
        seq_len=args.seq_len,
    )
    if save_optimizer:
        _save_optimizer_torch(tmp / "optimizer.pt", opt_bundle)
    # Full trainer state for resume (including counters/gates).
    _save_json_atomic(tmp / "trainer_state.json", state)
    if final.exists():
        shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    if args.max_to_keep > 0:
        step_dirs = sorted(
            [d for d in ckpt_root.iterdir() if d.is_dir() and re.fullmatch(r"step_\d+", d.name)],
            key=lambda d: int(d.name.split("_")[1]),
        )
        for old in step_dirs[:-args.max_to_keep]:
            shutil.rmtree(old, ignore_errors=True)
    print(f"  [s3-ckpt] saved {final} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return final


def _refresh_rollout_pool(
    *,
    student,
    tok,
    kv_cfg: HybridKVConfig,
    prompt_src: Stage3PromptSource,
    special: Dict[str, int],
    args,
    cycle_idx: int,
    out_dir: Path,
) -> Tuple[List[Dict], Dict[str, Any]]:
    """Generate one refresh cycle of rollouts, return training samples + stats."""
    _apply_cfg_metadata(student, kv_cfg, args.window_size, args.sink_tokens)
    student.eval()
    torch.cuda.empty_cache()
    gc.collect()
    boxed_prefix_ids = _to_ids(tok.encode("\\boxed{", add_special_tokens=False))
    think_end_id = int(special["think_end"])
    eos_id = int(special.get("eos", special.get("im_end", -1)))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    mask_term_ids = None
    if getattr(args, "mask_term_tokens", False):
        mask_term_ids = {
            int(special[k]) for k in ("think_end", "im_end", "eos") if k in special
        }

    n_prompts = args.prompts_per_cycle
    n_samples = args.samples_per_prompt
    rollouts_planned = n_prompts * n_samples
    pairs: List[Dict[str, Any]] = []
    for pi in range(n_prompts):
        if args.max_rollouts > 0 and len(pairs) >= args.max_rollouts:
            break
        p = prompt_src.next_prompt()
        prompt_ids = list(p["ids"])
        cap = min(args.prompt_max, args.seq_len - 64)
        if len(prompt_ids) > cap:
            prompt_ids = prompt_ids[:cap]
        limit = int(min(args.response_max, args.seq_len - len(prompt_ids)))
        for si in range(n_samples):
            if args.max_rollouts > 0 and len(pairs) >= args.max_rollouts:
                break
            pairs.append({
                "p": p, "prompt_ids": prompt_ids, "pi": pi, "si": si, "limit": limit,
            })
    if not pairs:
        return [], {
            "cycle": cycle_idx, "rollouts": 0, "rollouts_planned": rollouts_planned,
            "response_tokens": 0, "avg_response_tokens": 0.0, "truncated": 0,
            "trunc_rate": 0.0, "closed": 0, "closed_rate": 0.0, "boxed": 0,
            "boxed_rate": 0.0, "rep_loops": 0, "decode_tok_s": 0.0, "wall_s": 0.0,
            "samples_usable": 0, "rollout_batch_size": 0,
        }

    req_batch = int(getattr(args, "rollout_batch_size", 8) or 1)
    B_alloc = max(1, min(req_batch, len(pairs)))
    lens = [len(x["prompt_ids"]) for x in pairs]
    max_pad = max(0, max(lens) - min(lens))
    engine = SingleAllocGraphEngine(
        student, student.config,
        batch_size=B_alloc,
        max_global_cap=args.seq_len,
        max_pad=max_pad,
        glob_bucket_step=2048,
        device="cuda",
    )
    print(
        f"  [s3-rollout] cycle {cycle_idx}: engine KV={engine.kv_allocated_bytes()/2**30:.2f}GiB "
        f"B_alloc={B_alloc} max_pad={max_pad} max_global_cap={engine.max_global_cap} "
        f"slide_cap={engine.slide_cap} | vram={torch.cuda.memory_allocated()/2**30:.2f}GiB",
        flush=True,
    )
    samples: List[Dict] = []
    traces: List[Dict] = []
    t0 = time.perf_counter()
    total_resp_tokens = 0
    n_trunc = 0
    n_closed = 0
    n_boxed = 0
    n_rep = 0
    try:
        with torch.inference_mode():
            for bi in range(0, len(pairs), B_alloc):
                batch_pairs = pairs[bi:bi + B_alloc]
                seed = int(args.seed) + cycle_idx * 100003 + (bi // B_alloc) * 997
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                t_b = time.perf_counter()
                gens, hits = generate_rollout_batch(
                    engine,
                    [b["prompt_ids"] for b in batch_pairs],
                    [b["limit"] for b in batch_pairs],
                    eos_id, args.temperature, args.top_p, args.top_k,
                    pad_id=pad_id,
                )
                dt_b = time.perf_counter() - t_b
                batch_tokens = sum(len(g) for g in gens)
                batch_trunc = sum(1 for h in hits if not h)
                batch_closed = 0
                for j, b in enumerate(batch_pairs):
                    gen_ids = gens[j]
                    hit_eos = hits[j]
                    p = b["p"]
                    prompt_ids = b["prompt_ids"]
                    pi = b["pi"]
                    si = b["si"]
                    dt_r = dt_b * len(gen_ids) / max(1, batch_tokens) if batch_tokens > 0 else dt_b
                    sample = build_rollout_sample(
                        tok, prompt_ids, gen_ids, hit_eos, args.seq_len,
                        think_end_id, boxed_prefix_ids,
                        trunc_weight=args.trunc_weight,
                        answer_weight=args.answer_weight,
                        unclosed_weight=getattr(args, "unclosed_weight", 1.0),
                        mask_term_ids=mask_term_ids,
                        mask_rep_tails=bool(getattr(args, "mask_rep_tails", False)),
                    )
                    text = tok.decode(gen_ids, skip_special_tokens=False)
                    truncated = not hit_eos
                    n_trunc += int(truncated)
                    total_resp_tokens += len(gen_ids)
                    closed = bool(("</think" in text) or (sample is not None and sample["meta"].get("closed")))
                    boxed = "\\boxed" in text
                    rep = _detect_rep_loop(text)
                    n_closed += int(closed)
                    batch_closed += int(closed)
                    n_boxed += int(boxed)
                    n_rep += int(rep)
                    if sample is not None and sample["meta"].get("weighted_tokens", 0) > 0:
                        sample["meta"].update({
                            "cycle": cycle_idx, "prompt_idx": pi, "sample_idx": si,
                            "source": f"rollout_{p['source']}", "prompt_source": p["source"],
                            "prompt_tokens": len(prompt_ids), "gen_tokens": len(gen_ids),
                            "closed_text": closed, "boxed": boxed, "rep_loop": rep,
                            "decode_s": round(dt_r, 1),
                        })
                        samples.append(sample)
                    traces.append({
                        "cycle": cycle_idx, "prompt_idx": pi, "sample_idx": si,
                        "source": p["source"], "prompt_tokens": len(prompt_ids),
                        "response_tokens": len(gen_ids), "hit_eos": bool(hit_eos),
                        "truncated": bool(truncated), "closed": bool(closed),
                        "boxed": bool(boxed), "rep_loop": bool(rep),
                        "answer_start": None if sample is None else sample["meta"].get("answer_start"),
                        "decode_s": round(dt_r, 1),
                        "text": text,
                    })
                print(
                    f"    [s3-rollout] c{cycle_idx} batch {bi//B_alloc:02d} B={len(batch_pairs)} "
                    f"resp_tok={batch_tokens} trunc={batch_trunc}/{len(batch_pairs)} "
                    f"closed={batch_closed}/{len(batch_pairs)} "
                    f"tok/s={batch_tokens/max(dt_b,1e-6):.0f} dt={dt_b:.1f}s",
                    flush=True,
                )
    finally:
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        student.train()

    wall = time.perf_counter() - t0
    denom = max(1, len(traces))
    stats = {
        "cycle": cycle_idx,
        "rollouts": len(traces),
        "rollouts_planned": rollouts_planned,
        "response_tokens": total_resp_tokens,
        "avg_response_tokens": round(total_resp_tokens / denom, 1),
        "truncated": n_trunc,
        "trunc_rate": round(n_trunc / denom, 4),
        "closed": n_closed,
        "closed_rate": round(n_closed / denom, 4),
        "boxed": n_boxed,
        "boxed_rate": round(n_boxed / denom, 4),
        "rep_loops": n_rep,
        "decode_tok_s": round(total_resp_tokens / max(wall, 1e-6), 1),
        "wall_s": round(wall, 1),
        "samples_usable": len(samples),
        "rollout_batch_size": B_alloc,
        "max_pad": max_pad,
    }
    try:
        tdir = out_dir / "rollout_traces"
        tdir.mkdir(parents=True, exist_ok=True)
        with (tdir / f"cycle_{cycle_idx:05d}.jsonl").open("w") as f:
            for tr in traces:
                f.write(json.dumps(tr) + "\n")
    except Exception as e:  # noqa: BLE001
        print(f"  [s3-rollout] WARNING: failed to save traces: {e}", flush=True)
    print(
        f"  [s3-rollout] cycle {cycle_idx} done: {len(traces)} rollouts, "
        f"tokens={total_resp_tokens:,} avg={stats['avg_response_tokens']} "
        f"trunc={n_trunc}/{denom} ({100*stats['trunc_rate']:.1f}%) "
        f"closed={n_closed}/{denom} boxed={n_boxed}/{denom} rep={n_rep} "
        f"{stats['decode_tok_s']:.0f} tok/s B={B_alloc} usable={len(samples)}",
        flush=True,
    )
    return samples, stats


# ---------------------------------------------------------------------------
# Main trainer
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="Nanbeige/Nanbeige4.3-3B")
    ap.add_argument("--init-model", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--results-dir", default="", help="Optional extra dir for state/gates copies (default <out-dir>/results/stage3)")
    ap.add_argument("--kv-preset", default="10G_loopshare_8KV")
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--window-size", type=int, default=4096)
    ap.add_argument("--sink-tokens", type=int, default=256)
    ap.add_argument("--prompt-min", type=int, default=200)
    ap.add_argument("--prompt-max", type=int, default=512)
    ap.add_argument("--response-max", type=int, default=14272)
    ap.add_argument("--replay-min-tok", type=int, default=8192)
    ap.add_argument("--replay-max-tok", type=int, default=16000)
    ap.add_argument("--target-onpolicy-tokens", type=int, default=12_000_000)
    ap.add_argument("--stop-at-onpolicy-tokens", type=int, default=0)
    ap.add_argument("--replay-ratio", type=float, default=0.20)
    ap.add_argument("--prompts-per-cycle", type=int, default=16)
    ap.add_argument("--samples-per-prompt", type=int, default=2)
    ap.add_argument("--rollouts-per-cycle", type=int, default=32, help="Informational/validation; = prompts*samples")
    ap.add_argument("--rollout-batch-size", type=int, default=16, help="Batched rollout decode batch size (0/1 = sequential)")
    ap.add_argument("--steps-per-cycle", type=int, default=10)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--teacher-micro-batch", type=int, default=2)
    ap.add_argument("--ckpt-every", type=int, default=2)
    ap.add_argument("--lm-chunk", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--warmup-frac", type=float, default=0.10)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--ce-weight", type=float, default=0.10, help="Replay forward-KL CE weight")
    ap.add_argument("--hidden-cos-weight", type=float, default=0.0, help="Replay hidden cosine weight (S2 used 0.10; 3A default 0.0)")
    ap.add_argument("--answer-weight", type=float, default=2.0)
    ap.add_argument("--trunc-weight", type=float, default=0.0, help="Loss scale for truncated rollouts (0.0 drops them)")
    ap.add_argument("--unclosed-weight", type=float, default=1.0, help="Loss scale for EOS rollouts without </think> or \\boxed{")
    ap.add_argument("--mask-term-tokens", action="store_true", help="Zero out rKL weight on </think>, <|im_end|>, and EOS targets")
    ap.add_argument("--mask-rep-tails", action="store_true", help="Zero out loss inside consecutive repeating n-gram loops")
    ap.add_argument("--rkl-top-k", type=int, default=0, help="Teacher top-K support for LSM reverse KL (0 = full vocab)")
    ap.add_argument("--rkl-fkl-weight", type=float, default=0.0, help="Forward-KL blend weight on rollouts (0 = pure rKL)")
    ap.add_argument("--rollout-ce-weight", type=float, default=0.0, help="Optional CE weight on rollout tokens (0 = off)")
    ap.add_argument("--muon-momentum", type=float, default=0.95, help="Muon momentum (set 0.0 for stateless spot resumes)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-rollouts", type=int, default=0, help="Cap per cycle for local smoke (0 = all)")
    ap.add_argument("--max-scanned", type=int, default=2500)
    ap.add_argument("--synthetic-only", action="store_true")
    ap.add_argument("--save-every-steps", type=int, default=50)
    ap.add_argument("--max-to-keep", type=int, default=2)
    ap.add_argument("--no-save-optimizer", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=660.0)
    ap.add_argument("--allow-dense-fallback", action="store_true")
    ap.add_argument("--compile-teacher", action="store_true")
    ap.add_argument("--gate-onpolicy-tokens", type=int, default=2_000_000)
    ap.add_argument("--gate-kl-min-improvement", type=float, default=0.15)
    ap.add_argument("--gate-name", default="2m_onpolicy")
    ap.add_argument("--abort-high-trunc", dest="abort_high_trunc", action="store_true", default=True)
    ap.add_argument("--no-abort-high-trunc", dest="abort_high_trunc", action="store_false")
    ap.add_argument("--abort-on-kl-gate", dest="abort_on_kl_gate", action="store_true", default=True)
    ap.add_argument("--no-abort-on-kl-gate", dest="abort_on_kl_gate", action="store_false")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--hf-repo", default="alfiwillianz/KVLoop")
    ap.add_argument("--hf-path-prefix", default="10G_loopshare_8KV_S3")
    ap.add_argument("--hf-token-file", default="/root/.hf_token")
    ap.add_argument("--squash-every", type=int, default=3)
    ap.add_argument("--no-hf-upload", action="store_true")
    ap.add_argument("--dry-data", action="store_true")
    args = ap.parse_args()

    if args.rollouts_per_cycle != args.prompts_per_cycle * args.samples_per_prompt:
        print(
            f"[s3] note: rollouts_per_cycle={args.rollouts_per_cycle} but "
            f"prompts*samples={args.prompts_per_cycle*args.samples_per_prompt}; using prompts*samples",
            flush=True,
        )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir) if args.results_dir else (out_dir / "results" / "stage3")
    results_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    gates_path = out_dir / "gates.json"

    tok_path = args.reference
    if not Path(tok_path).exists():
        tok_path = "Nanbeige/Nanbeige4.3-3B"
    tok = AutoTokenizer.from_pretrained(tok_path, use_fast=False, trust_remote_code=True)

    if args.dry_data:
        ps = Stage3PromptSource(
            tok, args.prompt_max, args.prompt_min, seed=args.seed,
            max_scanned=args.max_scanned, synthetic_only=args.synthetic_only,
        )
        rs = Stage3ReplaySource(
            tok, args.seq_len, args.window_size, args.replay_min_tok, args.replay_max_tok,
            seed=args.seed, max_scanned=args.max_scanned, synthetic_only=args.synthetic_only,
            prefetch_seqs=2,
        )
        try:
            for i in range(args.prompts_per_cycle):
                p = ps.next_prompt()
                print(f"  prompt {i:2d} [{p['source']:16s}] tok={p['prompt_tokens']:4d} long={p['long_prompt']}")
            for i in range(4):
                s = remap_replay_weights(rs.next(), args.window_size)
                m = s["meta"]
                print(
                    f"  replay {i:2d} [{m['source']:20s}] real={m['real_len']:5d} "
                    f"ans_start={m['ans_start']:5d} ans_frac={m.get('ans_frac', 0):.3f} "
                    f"weighted_pos={(s['wts'] > 0).sum().item()}"
                )
            print(f"[s3-dry-data] OK prompts={ps.counts} replay={rs.counts} scanned={rs.scanned}", flush=True)
        finally:
            rs.close()
        return 0

    eff_repo = "" if args.no_hf_upload else args.hf_repo.strip()
    htok = _preflight_hf_auth(eff_repo, args.hf_token_file)
    torch.manual_seed(args.seed)

    # ---------------- load models ----------------
    latest_ckpt = find_latest_checkpoint(out_dir) if args.resume else None
    if args.resume and latest_ckpt is None and not Path(args.init_model).exists():
        raise RuntimeError(f"--resume set but no checkpoint under {out_dir}/checkpoints and --init-model is empty")
    init_path = str(latest_ckpt) if latest_ckpt is not None else args.init_model
    if not init_path:
        raise RuntimeError("--init-model is required (S2v2 final_model / 10G_loopshare_8KV_S2v2/final_model)")
    print(
        f"=== STAGE 3A OPD | init={init_path} | seq={args.seq_len} W={args.window_size} S={args.sink_tokens} "
        f"| target_onpolicy={args.target_onpolicy_tokens:,} replay_ratio={args.replay_ratio} "
        f"| lr={args.lr} warmup={args.warmup_frac} t_mb={args.teacher_micro_batch} ckpt_every={args.ckpt_every} ===",
        flush=True,
    )
    if Path(args.reference).is_dir():
        ref_modeling_dir = Path(args.reference)
    else:
        ref_modeling_dir = find_ref_modeling_dir()
    teacher = load_model(args.reference).eval()
    all_global = HybridKVConfig.all_global(len(teacher.model.layers), getattr(teacher.config, "num_loops", 2))
    patch_nanbeige_hybrid_kv(teacher, all_global)
    for p in teacher.parameters():
        p.requires_grad_(False)
    if args.compile_teacher:
        for dl in teacher.model.layers:
            dl.mlp = torch.compile(dl.mlp)
            dl.input_layernorm = torch.compile(dl.input_layernorm)
            dl.post_attention_layernorm = torch.compile(dl.post_attention_layernorm)

    student = load_model(init_path)
    class _C:
        pass
    c = _C()
    c.num_hidden_layers = int(student.config.num_hidden_layers)
    c.num_loops = int(getattr(student.config, "num_loops", 2))
    kv_cfg = build_kv_config(args.kv_preset, c, args.window_size, args.sink_tokens)
    patch_nanbeige_hybrid_kv(student, kv_cfg)
    _apply_cfg_metadata(student, kv_cfg, args.window_size, args.sink_tokens)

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
        momentum=args.muon_momentum, nesterov=(args.muon_momentum > 0.0),
        ns_steps=5, adjust_lr_fn="match_rms_adamw",
    )
    opt_other = torch.optim.AdamW(master_other, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    opt_bundle = {
        "name": "muon", "master_2d": master_2d, "master_other": master_other,
        "opt_main": opt_main, "opt_other": opt_other,
    }

    enable_flex_training_attention(student, args.seq_len)
    assert preflight_flex(student, args.seq_len) or args.allow_dense_fallback, "flex preflight failed"
    if student.model._hybrid_kv_state.get("flex_attn") is None:
        print("[s3] WARNING: flex unavailable, using dense fallback", flush=True)
        disable_flex(student)
    compiled_mods = _build_compiled_layer_wrappers(student)

    # ---------------- state / resume ----------------
    special = _resolve_special_ids(tok)
    tokens_per_step = args.seq_len * args.grad_accum
    onpolicy_frac = max(0.05, 1.0 - args.replay_ratio)
    onpolicy_tokens_per_step = max(1.0, tokens_per_step * onpolicy_frac)
    total_steps = max(1, int(math.ceil(args.target_onpolicy_tokens / onpolicy_tokens_per_step)))
    warmup_steps = max(5, int(args.warmup_frac * total_steps))
    state: Dict[str, Any] = {
        "stage": "3A", "step": 0, "tokens_seen": 0,
        "onpolicy_tokens_seen": 0, "replay_tokens_seen": 0,
        "onpolicy_response_tokens_seen": 0,
        "seq_len": args.seq_len, "window_size": args.window_size, "sink_tokens": args.sink_tokens,
        "target_onpolicy_tokens": args.target_onpolicy_tokens,
        "replay_ratio": args.replay_ratio,
        "total_steps": total_steps, "warmup_steps": warmup_steps,
        "lr": args.lr, "history": [], "cycles": [], "gates": {},
        "prompt_counts": {}, "replay_counts": {},
    }
    gates: Dict[str, Any] = {}
    if args.resume:
        loaded = None
        ckpt_step = None
        if latest_ckpt is not None:
            try:
                ckpt_step = int(latest_ckpt.name.split("_")[1])
            except Exception:
                ckpt_step = None
        if state_path.exists():
            try:
                st_disk = json.loads(state_path.read_text())
            except Exception:
                st_disk = None
            if st_disk is not None:
                if ckpt_step is not None and int(st_disk.get("step", -1)) == ckpt_step:
                    loaded = st_disk
                elif ckpt_step is None:
                    print(
                        f"[s3] WARNING: state.json is at step {st_disk.get('step')} but no checkpoint exists; "
                        "ignoring state and starting from init weights",
                        flush=True,
                    )
                else:
                    print(
                        f"[s3] WARNING: state.json step {st_disk.get('step')} != checkpoint step {ckpt_step}; "
                        "using checkpoint trainer_state instead",
                        flush=True,
                    )
        if loaded is None and latest_ckpt is not None:
            ts = latest_ckpt / "trainer_state.json"
            if ts.exists():
                try:
                    loaded = json.loads(ts.read_text())
                except Exception:
                    loaded = None
        if loaded is not None:
            for k in (
                "step", "tokens_seen", "onpolicy_tokens_seen", "replay_tokens_seen",
                "onpolicy_response_tokens_seen", "history", "cycles", "prompt_counts",
                "replay_counts", "target_onpolicy_tokens", "replay_ratio",
            ):
                if k in loaded:
                    state[k] = loaded[k]
            gates = dict(loaded.get("gates", {}))
            if gates_path.exists():
                try:
                    gates.update(json.loads(gates_path.read_text()))
                except Exception:
                    pass
            state["gates"] = gates
            # Keep the original LR schedule if resuming the same full target.
            if loaded.get("target_onpolicy_tokens") == args.target_onpolicy_tokens:
                total_steps = int(loaded.get("total_steps", total_steps))
                warmup_steps = int(loaded.get("warmup_steps", warmup_steps))
                state["total_steps"] = total_steps
                state["warmup_steps"] = warmup_steps
                if loaded.get("replay_ratio") == args.replay_ratio:
                    pass
            print(
                f"[s3] resumed state step={state['step']} tokens={state['tokens_seen']:,} "
                f"onpolicy={state['onpolicy_tokens_seen']:,} replay={state['replay_tokens_seen']:,} "
                f"history={len(state['history'])}",
                flush=True,
            )
        if latest_ckpt is not None and Path(latest_ckpt / "optimizer.pt").exists():
            try:
                ok = _load_optimizer_torch(latest_ckpt / "optimizer.pt", opt_bundle)
                if ok:
                    with torch.no_grad():
                        for sp, mp in zip(model_all, master_all):
                            sp.copy_(mp)
                    print(f"[s3] loaded optimizer state from {latest_ckpt / 'optimizer.pt'}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[s3] WARNING: failed to load optimizer state ({e}); keeping model weights only", flush=True)
        else:
            print("[s3] WARNING: no optimizer.pt found; resuming weights without Muon momentum", flush=True)

    def get_lr(st: int) -> float:
        if st < warmup_steps:
            return args.lr * (st + 1) / max(1, warmup_steps)
        prog = min(1.0, max(0.0, (st - warmup_steps) / max(1, total_steps - warmup_steps)))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    # ---------------- data sources ----------------
    prompt_src = Stage3PromptSource(
        tok, args.prompt_max, args.prompt_min, seed=args.seed,
        max_scanned=args.max_scanned, synthetic_only=args.synthetic_only,
    )
    replay_src = Stage3ReplaySource(
        tok, args.seq_len, args.window_size, args.replay_min_tok, args.replay_max_tok,
        seed=args.seed, max_scanned=args.max_scanned, synthetic_only=args.synthetic_only,
        prefetch_seqs=4,
    )
    save_opt = not args.no_save_optimizer
    rolling_up = _RollingHFUploaderS3(out_dir, eff_repo, args.hf_path_prefix, htok, squash_every=args.squash_every)

    history: List[dict] = list(state.get("history", []))
    step = int(state["step"])
    tokens_seen = int(state["tokens_seen"])
    onpolicy_tokens_seen = int(state["onpolicy_tokens_seen"])
    replay_tokens_seen = int(state["replay_tokens_seen"])
    onpolicy_response_tokens_seen = int(state.get("onpolicy_response_tokens_seen", 0))
    cycles: List[dict] = list(state.get("cycles", []))
    prompt_counts: Dict[str, int] = dict(state.get("prompt_counts", {}))
    replay_counts: Dict[str, int] = dict(state.get("replay_counts", {}))
    replay_budget = 0.0
    t_wall0 = time.perf_counter()
    abort_reason: Optional[str] = None
    stop_done = False
    last_ckpt_step = -1
    t_log = time.perf_counter()

    def write_state() -> None:
        state.update({
            "step": step, "tokens_seen": tokens_seen,
            "onpolicy_tokens_seen": onpolicy_tokens_seen,
            "replay_tokens_seen": replay_tokens_seen,
            "onpolicy_response_tokens_seen": onpolicy_response_tokens_seen,
            "history": history, "cycles": cycles, "gates": gates,
            "prompt_counts": prompt_counts, "replay_counts": replay_counts,
            "total_steps": total_steps, "warmup_steps": warmup_steps,
            "target_onpolicy_tokens": args.target_onpolicy_tokens,
            "replay_ratio": args.replay_ratio,
            "wall_min": round((time.perf_counter() - t_wall0) / 60.0, 2),
        })
        _save_json_atomic(state_path, state)
        _sync_results_file(state_path, results_dir)

    def write_gates() -> None:
        _save_json_atomic(gates_path, gates)
        _sync_results_file(gates_path, results_dir)

    def maybe_reverse_kl_gate() -> None:
        nonlocal abort_reason
        gate_name = args.gate_name
        if state["gates"].get(gate_name):
            return
        if onpolicy_tokens_seen < args.gate_onpolicy_tokens:
            return
        post_warm = [h["rollout_kl"] for h in history if h.get("step", 0) > warmup_steps and h.get("rollout_kl") is not None]
        skipped = sum(1 for h in history if h.get("skipped_update"))
        nonfinite = sum(1 for h in history if h.get("grad_norm") is None)
        trunc_rate = float(cycles[-1].get("trunc_rate", 0.0)) if cycles else 0.0
        health_ok = (skipped == 0 and nonfinite == 0 and trunc_rate <= 0.70)
        gate = {
            "onpolicy_tokens": onpolicy_tokens_seen,
            "step": step,
            "rollout_truncation_rate_last_cycle": cycles[-1].get("trunc_rate") if cycles else None,
            "skipped_updates": skipped,
            "nonfinite_grads": nonfinite,
            "health_ok": bool(health_ok),
        }
        if len(post_warm) >= 6:
            base_n = min(5, max(1, len(post_warm) // 3))
            baseline = sum(post_warm[:base_n]) / base_n
            recent_n = min(10, len(post_warm))
            recent = sum(post_warm[-recent_n:]) / recent_n
            improvement = (baseline - recent) / max(baseline, 1e-6)
            passed = (improvement >= args.gate_kl_min_improvement) and health_ok
            gate.update({
                "reverse_kl_post_warmup_baseline": round(baseline, 5),
                "reverse_kl_recent": round(recent, 5),
                "reverse_kl_improvement": round(improvement, 4),
                "reverse_kl_gate_passed": bool(passed),
                "min_required_improvement": args.gate_kl_min_improvement,
            })
            print(
                f"[s3-gate] {gate_name}: KL base={baseline:.4f} recent={recent:.4f} "
                f"improvement={improvement*100:.1f}% health_ok={health_ok} passed={passed}",
                flush=True,
            )
            if not passed and args.abort_on_kl_gate:
                abort_reason = "reverse_kl_health_gate_failed"
        else:
            gate.update({"reverse_kl_gate_passed": None, "note": "too few post-warmup steps to judge"})
            if not health_ok and args.abort_on_kl_gate:
                abort_reason = "reverse_kl_health_gate_failed"
        # Rollout truncation gate (last cycle).
        if cycles and cycles[-1].get("trunc_rate", 0.0) > 0.70:
            gate["rollout_truncation_gt_70pct"] = True
            if args.abort_high_trunc:
                abort_reason = abort_reason or "rollout_truncation_gt_70pct"
        state["gates"][gate_name] = gate
        write_gates()

    def save_ckpt_if_needed(force: bool = False) -> None:
        nonlocal last_ckpt_step
        if args.save_every_steps > 0 and (force or (step % args.save_every_steps == 0 and step != last_ckpt_step)):
            ckpt = _save_s3_checkpoint(
                out_dir=out_dir, student=student, tok=tok, kv_cfg=kv_cfg,
                ref_modeling_dir=ref_modeling_dir, args=args, step=step,
                state=state, opt_bundle=opt_bundle, history=history,
                save_optimizer=save_opt,
            )
            last_ckpt_step = step
            rolling_up.submit(ckpt, step)

    def do_train_step(batch_samples: List[Dict]) -> Dict[str, float]:
        """Run one optimizer step (grad_accum samples, teacher scoring mb)."""
        nonlocal step, tokens_seen, onpolicy_tokens_seen, replay_tokens_seen
        nonlocal onpolicy_response_tokens_seen, t_log
        cur_lr = get_lr(step)
        for pg in opt_main.param_groups:
            pg["lr"] = cur_lr
        for pg in opt_other.param_groups:
            pg["lr"] = cur_lr
        for sp in model_all:
            sp.grad = None
        opt_main.zero_grad(set_to_none=True)
        opt_other.zero_grad(set_to_none=True)

        # 1) Teacher forward in micro-batches (frozen, no grad).
        n_b = len(batch_samples)
        t_mb = max(1, min(n_b, args.teacher_micro_batch))
        h_t_list: List[Optional[torch.Tensor]] = [None] * n_b
        with torch.inference_mode():
            for bs in range(0, n_b, t_mb):
                be = min(n_b, bs + t_mb)
                xb = torch.stack([batch_samples[i]["ids"] for i in range(bs, be)], dim=0).cuda()
                hb = teacher.model(input_ids=xb, use_cache=False).last_hidden_state.detach()
                for j, i in enumerate(range(bs, be)):
                    h_t_list[i] = hb[j:j + 1]
                del xb, hb

        # 2) Student forward + exact analytic backward per sequence.
        sum_rkl = 0.0; n_rkl = 0
        sum_fkl = 0.0; n_fkl = 0
        sum_ce = 0.0; sum_cos = 0.0
        n_roll = 0; n_rep = 0; resp_toks = 0
        for i, sample in enumerate(batch_samples):
            x = sample["ids"].unsqueeze(0).cuda()
            targets = x[0, 1:].contiguous()
            w = sample["wts"].cuda()
            h_t = h_t_list[i]
            h_t_list[i] = None
            h_s = student_forward_fast(
                student, x, kv_cfg, ckpt_every=args.ckpt_every, compiled_mods=compiled_mods,
            )
            m = sample["meta"]
            is_rollout = str(m.get("source", "")).startswith("rollout")
            if is_rollout:
                kl_v, ce_v = online_reverse_kl_analytic_backward(
                    teacher.lm_head, student.lm_head, h_t, h_s, targets, w,
                    ce_weight=args.rollout_ce_weight, lm_chunk=args.lm_chunk,
                    grad_scale=1.0 / args.grad_accum,
                    top_k=args.rkl_top_k, fkl_weight=args.rkl_fkl_weight,
                )
                sum_rkl += kl_v
                n_rkl += 1
                n_roll += 1
                resp_toks += int(m.get("response_tokens", 0))
            else:
                kl_v, ce_v, cos_v = online_full_vocab_kl_analytic_backward(
                    teacher.lm_head, student.lm_head, h_t, h_s, targets, w,
                    ce_weight=args.ce_weight, hidden_cos_weight=args.hidden_cos_weight,
                    lm_chunk=args.lm_chunk, grad_scale=1.0 / args.grad_accum,
                )
                sum_fkl += kl_v
                sum_ce += ce_v
                sum_cos += cos_v
                n_fkl += 1
                n_rep += 1
            del h_t, h_s, x, targets, w

        # 3) FP32 master weights + Muon/AdamW, with NaN/Inf guards.
        for mp, sp in zip(master_all, model_all):
            mp.grad = sp.grad.float() if sp.grad is not None else None
            sp.grad = None
        total_norm = torch.nn.utils.clip_grad_norm_(master_all, 1.0)
        try:
            total_norm_f = float(total_norm.item())
        except Exception:
            total_norm_f = float("nan")
        skipped_update = False
        if not math.isfinite(total_norm_f):
            print(f"  [s3-guard] step {step + 1}: non-finite grad norm ({total_norm_f}); skipping optimizer update", flush=True)
            skipped_update = True
        else:
            opt_main.step()
            opt_other.step()
            bad_master = 0
            for mp in master_all:
                if mp.numel() > 0 and not bool(torch.isfinite(mp).all().item()):
                    bad_master += 1
                    break
            if bad_master:
                print(f"  [s3-guard] step {step + 1}: non-finite master weights after optimizer; restoring previous weights", flush=True)
                skipped_update = True
                with torch.no_grad():
                    for mp, sp in zip(master_all, model_all):
                        mp.copy_(sp.float())
                try:
                    opt_main.state.clear()
                    opt_other.state.clear()
                except Exception:
                    pass
        opt_main.zero_grad(set_to_none=True)
        opt_other.zero_grad(set_to_none=True)
        if args.muon_momentum == 0.0:
            # PyTorch Muon allocates a full FP32 momentum_buffer (~14.5 GiB) even when
            # momentum==0.0 (and immediately overwrites it with grad on the next step).
            # Clearing state is bit-exact for momentum==0.0 and frees ~14.5 GiB VRAM.
            opt_main.state.clear()
        if not skipped_update:
            with torch.no_grad():
                for sp, mp in zip(model_all, master_all):
                    sp.copy_(mp)

        step += 1
        tokens_seen += tokens_per_step
        onpolicy_tokens_seen += n_roll * args.seq_len
        replay_tokens_seen += n_rep * args.seq_len
        onpolicy_response_tokens_seen += resp_toks
        now = time.perf_counter()
        tps = tokens_per_step / max(1e-6, now - t_log)
        t_log = now
        peak = torch.cuda.max_memory_allocated() / 2**30
        rkl = sum_rkl / max(1, n_rkl) if n_rkl else None
        fkl = sum_fkl / max(1, n_fkl) if n_fkl else None
        fce = sum_ce / max(1, n_fkl) if n_fkl else None
        fcos = sum_cos / max(1, n_fkl) if n_fkl else None
        hist_entry = {
            "step": step, "tokens": tokens_seen,
            "onpolicy_tokens": onpolicy_tokens_seen,
            "replay_tokens": replay_tokens_seen,
            "onpolicy_response_tokens": onpolicy_response_tokens_seen,
            "rollout_kl": None if rkl is None else round(rkl, 5),
            "replay_kl": None if fkl is None else round(fkl, 5),
            "replay_ce": None if fce is None else round(fce, 5),
            "replay_cos": None if fcos is None else round(fcos, 5),
            "n_rollout": n_roll, "n_replay": n_rep,
            "lr": cur_lr, "peak_gib": round(peak, 2),
            "grad_norm": None if not math.isfinite(total_norm_f) else round(total_norm_f, 4),
            "skipped_update": bool(skipped_update),
            "tok_s": round(tps, 1),
            "wall_min": round((now - t_wall0) / 60.0, 2),
            "trunc_rate_last_cycle": cycles[-1].get("trunc_rate") if cycles else None,
        }
        history.append(hist_entry)
        print(
            f"  [s3] step {step:4d}/{total_steps} | tok={tokens_seen/1e6:5.2f}M "
            f"(onp={onpolicy_tokens_seen/1e6:5.2f}M rsp={onpolicy_response_tokens_seen/1e6:5.2f}M rep={replay_tokens_seen/1e6:4.2f}M) "
            f"({tps:5.0f} tok/s) | rKL={rkl if rkl is not None else float('nan'):.4f} "
            f"fKL={fkl if fkl is not None else float('nan'):.4f} CE={fce if fce is not None else float('nan'):.4f} "
            f"gnorm={total_norm_f:.3f}{' SKIP' if skipped_update else ''} "
            f"lr={cur_lr:.2e} peak={peak:.1f}GiB mix={n_roll}r/{n_rep}p wall={(now-t_wall0)/60:.1f}m",
            flush=True,
        )
        return hist_entry

    try:
        while step < total_steps and abort_reason is None and not stop_done:
            if args.max_minutes > 0 and (time.perf_counter() - t_wall0) / 60.0 >= args.max_minutes:
                print(f"[s3] HARD TIME CAP ({args.max_minutes}m) reached at step {step}/{total_steps}; saving", flush=True)
                break
            if args.stop_at_onpolicy_tokens > 0 and onpolicy_tokens_seen >= args.stop_at_onpolicy_tokens:
                stop_done = True
                break

            cycle_idx = step // max(1, args.steps_per_cycle)
            rollouts, stats = _refresh_rollout_pool(
                student=student, tok=tok, kv_cfg=kv_cfg, prompt_src=prompt_src,
                special=special, args=args, cycle_idx=cycle_idx, out_dir=out_dir,
            )
            cycles.append(stats)
            state["cycles"] = cycles
            # Prompt/replay source counters.
            scu = prompt_src.counts
            for k, v in scu.items():
                prompt_counts[k] = prompt_counts.get(k, 0) + int(v)
            prompt_src.counts = {}
            rcu = replay_src.counts
            for k, v in rcu.items():
                replay_counts[k] = replay_counts.get(k, 0) + int(v)
            replay_src.counts = {}

            # High-truncation is logged every cycle; the abort itself is a 2M gate check.
            if stats.get("trunc_rate", 0.0) > 0.70:
                gates.setdefault("high_trunc_cycles", []).append({
                    "cycle": cycle_idx, "step": step, "trunc_rate": stats["trunc_rate"],
                })
                write_gates()
                print(
                    f"  [s3-gate] WARNING: cycle {cycle_idx} rollout truncation "
                    f"{100*stats['trunc_rate']:.1f}% > 70% (prompts too hard / loop explosion)",
                    flush=True,
                )

            # Build step budget for this cycle (allow stopping mid-cycle at gate chunk).
            steps_this_cycle = min(args.steps_per_cycle, total_steps - step)
            if args.stop_at_onpolicy_tokens > 0:
                remain_onp = max(0, args.stop_at_onpolicy_tokens - onpolicy_tokens_seen)
                max_steps_stop = int(math.ceil(remain_onp / max(1.0, onpolicy_tokens_per_step)))
                steps_this_cycle = min(steps_this_cycle, max(1, max_steps_stop))
            if not rollouts:
                raise RuntimeError("rollout cycle produced 0 usable samples")

            rollout_pool = list(rollouts)
            random.Random(args.seed + cycle_idx * 17).shuffle(rollout_pool)
            for _ in range(steps_this_cycle):
                if step >= total_steps:
                    break
                if args.stop_at_onpolicy_tokens > 0 and onpolicy_tokens_seen >= args.stop_at_onpolicy_tokens:
                    stop_done = True
                    break
                if args.max_minutes > 0 and (time.perf_counter() - t_wall0) / 60.0 >= args.max_minutes:
                    print(f"[s3] HARD TIME CAP ({args.max_minutes}m) reached at step {step}/{total_steps}; saving", flush=True)
                    stop_done = True
                    break
                batch: List[Dict] = []
                for _slot in range(args.grad_accum):
                    replay_budget += args.replay_ratio
                    want_replay = replay_budget >= 0.5
                    if want_replay:
                        replay_budget -= 1.0
                        s = remap_replay_weights(replay_src.next(), args.window_size)
                        s["meta"]["source"] = "replay_" + str(s["meta"].get("source", ""))
                        batch.append(s)
                    else:
                        if rollout_pool:
                            batch.append(rollout_pool.pop())
                        else:
                            # Defensive fallback: use another replay sequence rather than crash.
                            replay_budget -= 1.0
                            s = remap_replay_weights(replay_src.next(), args.window_size)
                            s["meta"]["source"] = "replay_" + str(s["meta"].get("source", ""))
                            batch.append(s)
                do_train_step(batch)
                write_state()
                maybe_reverse_kl_gate()
                save_ckpt_if_needed()
                if abort_reason is not None:
                    break
                if args.stop_at_onpolicy_tokens > 0 and onpolicy_tokens_seen >= args.stop_at_onpolicy_tokens:
                    stop_done = True
                    break

        # Final checkpoint at current step for chunk boundaries / abort recovery.
        if step > 0 and step != last_ckpt_step:
            ckpt = _save_s3_checkpoint(
                out_dir=out_dir, student=student, tok=tok, kv_cfg=kv_cfg,
                ref_modeling_dir=ref_modeling_dir, args=args, step=step,
                state=state, opt_bundle=opt_bundle, history=history,
                save_optimizer=save_opt,
            )
            last_ckpt_step = step
            rolling_up.submit(ckpt, step)
        write_state()
        write_gates()

        completed = (step >= total_steps) and (onpolicy_tokens_seen >= args.target_onpolicy_tokens) and abort_reason is None
        if completed:
            final_dir = out_dir / "final_model"
            _save_model_dir_lowmem(
                student, tok, kv_cfg, final_dir, ref_modeling_dir,
                args.window_size, args.sink_tokens, step=step,
                tokens_seen=tokens_seen, history=history, seq_len=args.seq_len,
            )
            print(f"[s3] final_model saved to {final_dir}", flush=True)
            if eff_repo:
                rolling_up.join(timeout=120.0)
                _upload_final_s3(out_dir, final_dir, eff_repo, args.hf_path_prefix, htok, args.squash_every)
        else:
            print(
                f"[s3] stopped before full target: step={step}/{total_steps} "
                f"onpolicy={onpolicy_tokens_seen:,}/{args.target_onpolicy_tokens:,} "
                f"stop_done={stop_done} abort_reason={abort_reason}",
                flush=True,
            )
        print(
            f"=== S3A DONE: step={step} total_tokens={tokens_seen:,} "
            f"onpolicy={onpolicy_tokens_seen:,} replay={replay_tokens_seen:,} "
            f"completed={completed} abort={abort_reason} ===",
            flush=True,
        )
        return 3 if abort_reason is not None else 0
    finally:
        try:
            replay_src.close()
        except Exception:
            pass
        try:
            rolling_up.join(timeout=120.0)
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
