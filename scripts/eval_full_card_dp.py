#!/usr/bin/env python3
"""8-GPU Data-Parallel Continuous-Batching 2-Pass 128K Eval Runner.

Matches upstream Nanbeige4.3-3B README sampling:
  enable_thinking=True, temperature=0.6, top_p=0.95, top_k=20, max_new_tokens=131072

Architecture:
  - ContinuousBatchEngine: per-slot independent ring buffers + global KV cursors,
    ZERO left-padding, instant slot replacement on EOS/cap, CUDA-graph decode.
  - Shared flock() work queue across all GPU worker processes (1 process per GPU),
    so every GPU stays 100% busy with zero tail imbalance.
  - Two-pass exact 128K:
      Pass 1 (B=16/GPU, max_tok=16384): resolves ~60-70% of items fast.
      Pass 2 (B=3/GPU,  max_tok=131072): re-runs ONLY Pass-1 truncated items
        (incl. the 81 truncated GPQA-198 items from results/a100_s2v2/fullcard/gpqa_diamond.json)
        plus all 100 AA-LCR items (71K-115K prompt, output capped to fit 128K+16K or 131K total).
  - Appends every finished item immediately to JSONL (with raw gen_ids + text).
  - Merges & grades all 6 benchmarks cleanly into <out-dir>/summary.json + <bench>.json.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from eval_full_card import (
    _detect_rep_loop,
    _extract_boxed_str,
    _extract_python_code,
    _grade_lcb_problem,
    _math_equal,
    _to_id_list,
    load_aa_lcr,
    load_gpqa,
    load_lcb_v6,
    load_math_bench,
)
from eval_gpqa_local import _extract_choice, sample_batch_topk


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    def rot_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (rot_half(q) * sin), (k * cos) + (rot_half(k) * sin)


class ContinuousBatchEngine:
    """Per-slot independent KV caches with zero left-padding and CUDA-graph decode."""

    def __init__(
        self,
        model,
        cfg,
        batch_size: int,
        max_global_cap: int,
        glob_bucket_step: int = 2048,
        device: str = "cuda",
    ):
        self.model = model
        self.inner = model.model
        self.layers = list(self.inner.layers)
        self.num_phys = len(self.layers)
        self.num_loops = int(getattr(cfg, "num_loops", 2))
        self.skip_norm = bool(getattr(cfg, "skip_loop_final_norm", False))
        self.n_slots = self.num_phys * self.num_loops
        self.B = int(batch_size)
        self.Hkv = int(cfg.num_key_value_heads)
        self.D = int(cfg.head_dim)
        self.device = device
        self.dtype = torch.bfloat16

        self.real_window = int(cfg.sliding_window)
        self.real_sink = int(cfg.sliding_window_sink_tokens)
        self.recent_len = self.real_window - self.real_sink
        self.slide_cap = ((self.real_sink + self.recent_len + 63) // 64) * 64
        self.glob_bucket_step = int(glob_bucket_step)
        self.max_global_cap = ((int(max_global_cap) + 63) // 64) * 64

        self.shared = list(cfg.shared_kv_from)
        self.is_slide = list(cfg.sliding_window_pattern)
        self.sources = set(s for s in self.shared if s is not None)

        self.k_buf: List[Optional[torch.Tensor]] = [None] * self.n_slots
        self.v_buf: List[Optional[torch.Tensor]] = [None] * self.n_slots
        for s in range(self.n_slots):
            if self.shared[s] is not None:
                continue
            cap = self.slide_cap if self.is_slide[s] else self.max_global_cap
            # Zero-init (never torch.empty!): cuDNN boolean-mask SDPA propagates NaN/Inf from masked-out K/V.
            self.k_buf[s] = torch.zeros((self.B, self.Hkv, cap, self.D), dtype=self.dtype, device=device)
            self.v_buf[s] = torch.zeros((self.B, self.Hkv, cap, self.D), dtype=self.dtype, device=device)

        # Per-slot position trackers (-1 = empty/invalid)
        self.pos_glob = torch.full((self.B, self.max_global_cap), -1, dtype=torch.long, device=device)
        self.pos_slide = torch.full((self.B, self.slide_cap), -1, dtype=torch.long, device=device)
        self.mask_glob = torch.zeros((self.B, 1, 1, self.max_global_cap), dtype=torch.bool, device=device)
        self.mask_glob_as_slide = torch.zeros((self.B, 1, 1, self.max_global_cap), dtype=torch.bool, device=device)
        self.mask_slide = torch.zeros((self.B, 1, 1, self.slide_cap), dtype=torch.bool, device=device)

        # Host-side per-slot logical length (next position to write)
        self.slot_len: List[int] = [0] * self.B
        self.b_idx = torch.arange(self.B, device=device, dtype=torch.long)

        # Active global bucket cap (grows only when needed, shrinks on reset)
        self.glob_cap = self._round_glob_cap(2048)
        self._graph = None
        self._s_inp = None
        self._s_pos = None
        self._s_wg = None
        self._s_ws = None
        self._s_logits = None

    def kv_allocated_bytes(self) -> int:
        return sum(2 * k.numel() * k.element_size() for k in self.k_buf if k is not None)

    def _round_glob_cap(self, needed: int) -> int:
        st = self.glob_bucket_step
        cap = ((needed + st - 1) // st) * st
        return min(max(cap, st), self.max_global_cap)

    def _slide_idx(self, pos: int) -> int:
        if pos < self.real_sink:
            return pos
        return self.real_sink + ((pos - self.real_sink) % self.recent_len)

    def _invalidate_graph(self):
        self._graph = None

    @torch.inference_mode()
    def prefill_slot(self, slot_b: int, prompt_ids: List[int], chunk_size: int = 2048) -> torch.Tensor:
        """Prefill one slot (zero padding!) and return its first decode logits [1, V].
        chunk_size <= recent_len (3840) guarantees ring-buffer indices are unique per chunk.
        """
        chunk_size = min(int(chunk_size), self.recent_len)
        L = len(prompt_ids)
        assert L <= self.max_global_cap, f"prompt_len={L} > max_global_cap={self.max_global_cap}"
        if L + 64 > self.glob_cap:
            self.glob_cap = self._round_glob_cap(L + 256)
            self._invalidate_graph()

        self.pos_glob[slot_b].fill_(-1)
        self.pos_slide[slot_b].fill_(-1)
        self.slot_len[slot_b] = L

        # Process prompt in chunks so even 120K AA-LCR prefill uses minimal scratch VRAM
        inp_all = torch.tensor(prompt_ids, dtype=torch.long, device=self.device)
        last_logits = None
        for cs in range(0, L, chunk_size):
            ce = min(L, cs + chunk_size)
            clen = ce - cs
            inp = inp_all[cs:ce].unsqueeze(0)
            pos = torch.arange(cs, ce, dtype=torch.long, device=self.device).unsqueeze(0)

            # Write indices for this chunk
            if ce <= self.real_sink:
                widx_s = pos[0]
            else:
                # Exact ring mapping per position
                widx_s = torch.where(
                    pos[0] < self.real_sink,
                    pos[0],
                    self.real_sink + ((pos[0] - self.real_sink) % self.recent_len),
                )

            h = self.inner.embed_tokens(inp)
            shared_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            kv_end = ce  # global keys visible up to ce-1

            # Build exact chunk masks
            if cs == 0 and ce <= self.slide_cap:
                qp = pos[0].view(1, 1, clen, 1)
                kp = pos[0].view(1, 1, 1, clen)
                m_glob = kp <= qp
                m_slide = m_glob & ((kp < self.real_sink) | (kp > (qp - self.recent_len)))
                # First chunk: also update trackers after computing? No, write KV then attend.
                m_g_use, m_s_use, m_gs_use = m_glob, m_slide, m_slide
                direct_chunk0 = True
            else:
                direct_chunk0 = False
                # Snapshot pre-chunk sliding positions so queries in [cs, ce) still see boundary keys
                old_ps = self.pos_slide[slot_b].clone()
                self.pos_glob[slot_b, cs:ce].copy_(pos[0])
                qp = pos[0].view(1, 1, clen, 1)
                pg = self.pos_glob[slot_b, :kv_end].view(1, 1, 1, kv_end)
                m_g_use = (pg >= 0) & (pg <= qp)
                m_gs_use = m_g_use & ((pg < self.real_sink) | (pg > (qp - self.recent_len)))
                kp_s_cat = torch.cat([old_ps, pos[0]], dim=0).view(1, 1, 1, self.slide_cap + clen)
                m_s_use = (kp_s_cat >= 0) & (kp_s_cat <= qp) & ((kp_s_cat < self.real_sink) | (kp_s_cat > (qp - self.recent_len)))

            for loop_idx in range(self.num_loops):
                for p_idx, dl in enumerate(self.layers):
                    slot = loop_idx * self.num_phys + p_idx
                    norm_h = dl.input_layernorm(h)
                    sa = dl.self_attn
                    q = sa.q_proj(norm_h).view(1, clen, sa.num_heads, self.D).transpose(1, 2)
                    cos, sin = sa.rotary_emb(q, pos)
                    src = self.shared[slot]
                    if src is not None:
                        q_rot = _apply_rope(q, q[:, :1, :, :], cos, sin)[0]
                        ka, va = shared_kv[src]
                    else:
                        k = sa.k_proj(norm_h).view(1, clen, self.Hkv, self.D).transpose(1, 2)
                        v = sa.v_proj(norm_h).view(1, clen, self.Hkv, self.D).transpose(1, 2)
                        q_rot, k_rot = _apply_rope(q, k, cos, sin)
                        if self.is_slide[slot]:
                            if direct_chunk0:
                                self.k_buf[slot][slot_b:slot_b+1, :, :clen, :].copy_(k_rot)
                                self.v_buf[slot][slot_b:slot_b+1, :, :clen, :].copy_(v)
                                ka = self.k_buf[slot][slot_b:slot_b+1, :, :clen, :]
                                va = self.v_buf[slot][slot_b:slot_b+1, :, :clen, :]
                            else:
                                ka = torch.cat([self.k_buf[slot][slot_b:slot_b+1], k_rot], dim=2)
                                va = torch.cat([self.v_buf[slot][slot_b:slot_b+1], v], dim=2)
                                self.k_buf[slot][slot_b:slot_b+1].index_copy_(2, widx_s, k_rot)
                                self.v_buf[slot][slot_b:slot_b+1].index_copy_(2, widx_s, v)
                        else:
                            self.k_buf[slot][slot_b:slot_b+1, :, cs:ce, :].copy_(k_rot)
                            self.v_buf[slot][slot_b:slot_b+1, :, cs:ce, :].copy_(v)
                            ka = self.k_buf[slot][slot_b:slot_b+1, :, :kv_end, :]
                            va = self.v_buf[slot][slot_b:slot_b+1, :, :kv_end, :]
                        if slot in self.sources:
                            shared_kv[slot] = (ka, va)
                    kv_slot = src if src is not None else slot
                    if self.is_slide[kv_slot]:
                        m = m_s_use
                    elif self.is_slide[slot]:
                        m = m_gs_use
                    else:
                        m = m_g_use
                    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                        ao = F.scaled_dot_product_attention(q_rot, ka, va, attn_mask=m, is_causal=False, enable_gqa=True)
                    ao = ao.transpose(1, 2).contiguous().view(1, clen, sa.num_heads * self.D)
                    h = h + sa.o_proj(ao)
                    h = h + dl.mlp(dl.post_attention_layernorm(h))
                if not self.skip_norm:
                    h = self.inner.norm(h)
            if direct_chunk0:
                self.pos_glob[slot_b, cs:ce].copy_(pos[0])
                self.pos_slide[slot_b, :clen].copy_(pos[0])
            else:
                self.pos_slide[slot_b].index_copy_(0, widx_s, pos[0])
            if ce == L:
                if self.skip_norm:
                    h = self.inner.norm(h)
                last_logits = self.model.lm_head(h[:, -1:, :]).squeeze(1)
        return last_logits  # [1, V]

    def _decode_body(self, inp_t, pos_t, wg_t, ws_t):
        B = self.B
        gcap = self.glob_cap
        # Scatter per-slot pos into pos_glob / pos_slide (avoid Python loop!)
        self.pos_glob[self.b_idx, wg_t] = pos_t
        self.pos_slide[self.b_idx, ws_t] = pos_t

        qpos = pos_t.view(B, 1, 1, 1)
        pg = self.pos_glob[:, :gcap].view(B, 1, 1, gcap)
        ps = self.pos_slide.view(B, 1, 1, self.slide_cap)

        mg = self.mask_glob[:, :, :, :gcap]
        mgs = self.mask_glob_as_slide[:, :, :, :gcap]
        ms = self.mask_slide
        mg.copy_(pg >= 0)
        mgs.copy_((pg >= 0) & ((pg < self.real_sink) | (pg > (qpos - self.recent_len))))
        ms.copy_((ps >= 0) & ((ps < self.real_sink) | (ps > (qpos - self.recent_len))))

        h = self.inner.embed_tokens(inp_t)
        shared_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        b_idx = self.b_idx
        for loop_idx in range(self.num_loops):
            for p_idx, dl in enumerate(self.layers):
                slot = loop_idx * self.num_phys + p_idx
                norm_h = dl.input_layernorm(h)
                sa = dl.self_attn
                q = sa.q_proj(norm_h).view(B, 1, sa.num_heads, self.D).transpose(1, 2)
                cos, sin = sa.rotary_emb(q, pos_t.unsqueeze(1))
                src = self.shared[slot]
                if src is not None:
                    q_rot = _apply_rope(q, q, cos, sin)[0]
                    ka, va = shared_kv[src]
                else:
                    k = sa.k_proj(norm_h).view(B, 1, self.Hkv, self.D).transpose(1, 2)
                    v = sa.v_proj(norm_h).view(B, 1, self.Hkv, self.D).transpose(1, 2)
                    q_rot, k_rot = _apply_rope(q, k, cos, sin)
                    if self.is_slide[slot]:
                        self.k_buf[slot][b_idx, :, ws_t, :] = k_rot.squeeze(2)
                        self.v_buf[slot][b_idx, :, ws_t, :] = v.squeeze(2)
                        ka = self.k_buf[slot]
                        va = self.v_buf[slot]
                    else:
                        self.k_buf[slot][b_idx, :, wg_t, :] = k_rot.squeeze(2)
                        self.v_buf[slot][b_idx, :, wg_t, :] = v.squeeze(2)
                        ka = self.k_buf[slot][:, :, :gcap, :]
                        va = self.v_buf[slot][:, :, :gcap, :]
                    if slot in self.sources:
                        shared_kv[slot] = (ka, va)
                kv_slot = src if src is not None else slot
                if self.is_slide[kv_slot]:
                    m = ms
                elif self.is_slide[slot]:
                    m = mgs
                else:
                    m = mg
                with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                    ao = F.scaled_dot_product_attention(q_rot, ka, va, attn_mask=m, is_causal=False, enable_gqa=True)
                ao = ao.transpose(1, 2).contiguous().view(B, 1, sa.num_heads * self.D)
                h = h + sa.o_proj(ao)
                h = h + dl.mlp(dl.post_attention_layernorm(h))
            if not self.skip_norm:
                h = self.inner.norm(h)
        if self.skip_norm:
            h = self.inner.norm(h)
        return self.model.lm_head(h[:, -1:, :]).squeeze(1)

    @torch.inference_mode()
    def decode_step(self, nxt_ids: torch.Tensor) -> torch.Tensor:
        """Advance every slot by 1 token using its own slot_len[b]."""
        max_pos = max(self.slot_len)
        if max_pos >= self.glob_cap:
            new_cap = self._round_glob_cap(max_pos + 256)
            assert new_cap > self.glob_cap, f"glob_cap overflow: {max_pos} >= {self.max_global_cap}"
            self.glob_cap = new_cap
            self._invalidate_graph()
        pos_list = list(self.slot_len)
        ws_list = [self._slide_idx(p) for p in pos_list]
        for b in range(self.B):
            self.slot_len[b] = min(pos_list[b] + 1, self.max_global_cap - 1)

        pos_t = torch.tensor(pos_list, dtype=torch.long, device=self.device)
        wg_t = pos_t
        ws_t = torch.tensor(ws_list, dtype=torch.long, device=self.device)

        if self._graph is None:
            self._s_inp = nxt_ids.view(self.B, 1).clone()
            self._s_pos = pos_t.clone()
            self._s_wg = wg_t.clone()
            self._s_ws = ws_t.clone()
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s), torch.inference_mode():
                _ = self._decode_body(self._s_inp, self._s_pos, self._s_wg, self._s_ws)
            torch.cuda.current_stream(self.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.inference_mode():
                self._s_logits = self._decode_body(self._s_inp, self._s_pos, self._s_wg, self._s_ws)
            self._graph = g
            self._graph.replay()
            return self._s_logits

        self._s_inp.copy_(nxt_ids.view(self.B, 1))
        self._s_pos.copy_(pos_t)
        self._s_wg.copy_(wg_t)
        self._s_ws.copy_(ws_t)
        self._graph.replay()
        return self._s_logits


# ---------------------------------------------------------------------------
# Shared file-locked work queue
# ---------------------------------------------------------------------------

def _pop_task_mem(tasks: List[Dict], cursor_path: Path) -> Optional[Dict]:
    lock_path = cursor_path.with_suffix(".lock")
    with open(lock_path, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            idx = int(cursor_path.read_text().strip()) if cursor_path.exists() else 0
            if idx >= len(tasks):
                return None
            tmp = cursor_path.with_suffix(".tmp")
            tmp.write_text(str(idx + 1))
            os.replace(tmp, cursor_path)
            return dict(tasks[idx])
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _append_result(out_jsonl: Path, rec: Dict) -> None:
    lock_path = out_jsonl.with_suffix(".lock")
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with open(lock_path, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            with open(out_jsonl, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# Worker: continuous batching over shared queue
# ---------------------------------------------------------------------------

def worker_main(args):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    wid = int(args.worker_id)
    gpu_id = int(args.gpu_id)
    torch.cuda.set_device(gpu_id)
    torch.manual_seed(int(args.seed) + wid)
    torch.cuda.manual_seed_all(int(args.seed) + wid)
    ckpt = Path(args.ckpt)
    cfg = AutoConfig.from_pretrained(ckpt, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(ckpt, use_fast=False, trust_remote_code=True)
    # Streaming low-CPU-RAM load so 8 workers never blow host RAM (avoids ~125 GiB peak)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, dtype=torch.bfloat16, device_map={"": f"cuda:{gpu_id}"},
        low_cpu_mem_usage=True, trust_remote_code=True,
    ).eval()

    eos_ids = set()
    unk_id = tok.unk_token_id
    for s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and 0 <= tid < cfg.vocab_size and tid != unk_id:
            eos_ids.add(tid)
    if tok.eos_token_id is not None and 0 <= int(tok.eos_token_id) < cfg.vocab_size:
        eos_ids.add(int(tok.eos_token_id))

    B = int(args.batch_size)
    max_gcap = int(args.max_global_cap)
    engine = ContinuousBatchEngine(model, cfg, batch_size=B, max_global_cap=max_gcap, glob_bucket_step=2048 if max_gcap <= 53248 else 8192, device=f"cuda:{gpu_id}")
    kv_gb = engine.kv_allocated_bytes() / 2**30
    free_gb, tot_gb = (x / 2**30 for x in torch.cuda.mem_get_info(gpu_id))
    print(f"[w{wid} gpu{gpu_id}] ready | B={B} gcap={max_gcap} KV={kv_gb:.2f}GiB free={free_gb:.1f}/{tot_gb:.1f}GiB eos={sorted(eos_ids)}", flush=True)

    queue_path = Path(args.queue)
    cursor_path = Path(args.cursor)
    out_jsonl = Path(args.out_jsonl)
    queue_tasks = [json.loads(ln) for ln in queue_path.read_text().splitlines() if ln.strip()]

    active: List[Optional[Dict]] = [None] * B
    gen_ids: List[List[int]] = [[] for _ in range(B)]
    cur_logits = torch.zeros((B, cfg.vocab_size), dtype=torch.bfloat16, device=f"cuda:{gpu_id}")
    tot_tok = 0
    done_cnt = 0
    t0 = time.perf_counter()

    def fill_slot(b: int) -> bool:
        task = _pop_task_mem(queue_tasks, cursor_path)
        if task is None:
            active[b] = None
            return False
        ids = _to_id_list(
            tok.apply_chat_template(
                [{"role": "user", "content": task["prompt"]}],
                add_generation_prompt=True, enable_thinking=True, tokenize=True,
            )
        )
        p_cap = max_gcap - int(task["min_gen"]) - 64
        if len(ids) > p_cap:
            ids = ids[:1024] + ids[-(p_cap - 1024):]
        task["prompt_tokens"] = len(ids)
        task["eff_max_tokens"] = min(int(task["max_tokens"]), max_gcap - len(ids) - 64)
        task["t_start"] = time.perf_counter()
        active[b] = task
        gen_ids[b] = []
        lg = engine.prefill_slot(b, ids)
        cur_logits[b].copy_(lg[0])
        return True

    # Seed initial slots
    for b in range(B):
        fill_slot(b)

    last_log = t0
    while any(t is not None for t in active):
        # Sample next token for all slots (seed per step for reproducibility/diversity)
        nxt = sample_batch_topk(cur_logits, args.temperature, args.top_p, args.top_k)
        nxt_list = nxt.tolist()
        refilled = False
        for b in range(B):
            t = active[b]
            if t is None:
                continue
            tid = int(nxt_list[b])
            gen_ids[b].append(tid)
            tot_tok += 1
            hit_eos = tid in eos_ids
            hit_cap = len(gen_ids[b]) >= t["eff_max_tokens"]
            if hit_eos or hit_cap:
                raw_text = tok.decode(gen_ids[b], skip_special_tokens=False)
                rec = {
                    "bench": t["bench"],
                    "id": t["id"],
                    "gold": t.get("gold", ""),
                    "meta": t.get("meta", {}),
                    "prompt_tokens": t["prompt_tokens"],
                    "gen_tokens": len(gen_ids[b]),
                    "truncated": bool(hit_cap and not hit_eos),
                    "rep_loop": _detect_rep_loop(raw_text),
                    "elapsed_s": round(time.perf_counter() - t["t_start"], 1),
                    "text": raw_text,
                    "gen_ids": gen_ids[b],
                }
                _append_result(out_jsonl, rec)
                done_cnt += 1
                print(
                    f"  [w{wid}] DONE {t['bench']}:{t['id']} | gen={len(gen_ids[b])} "
                    f"trunc={rec['truncated']} ({done_cnt} done, {tot_tok/max(1e-6,time.perf_counter()-t0):.0f} tok/s)",
                    flush=True,
                )
                if fill_slot(b):
                    # New prompt placed in slot b; replace nxt[b] safely? Wait: prefill_slot returned
                    # first decode logits in cur_logits[b], NOT yet fed! So mark refilled.
                    refilled = True
                    # Feed a fresh sample for newly prefilled slot on the NEXT step!
                    # Actually better: record slot_just_prefilled and emit its token next step.
                    t_new = active[b]
                    t_new["_skip_feed"] = True
        if not any(t is not None for t in active):
            break
        # Handle slots that were JUST prefilled: sample their first token & keep it without double-advancing
        skip_slots = [b for b in range(B) if active[b] is not None and active[b].pop("_skip_feed", False)]
        if skip_slots:
            saved = []
            for b in skip_slots:
                ol = engine.slot_len[b]
                ws = engine._slide_idx(ol)
                old_ps = int(engine.pos_slide[b, ws].item())
                old_kv = []
                for s_idx in range(engine.n_slots):
                    if engine.shared[s_idx] is not None or not engine.is_slide[s_idx]:
                        old_kv.append(None)
                    else:
                        old_kv.append((
                            engine.k_buf[s_idx][b, :, ws, :].clone(),
                            engine.v_buf[s_idx][b, :, ws, :].clone(),
                        ))
                saved.append((b, ol, ws, old_ps, old_kv, cur_logits[b].clone()))
            lg_out = engine.decode_step(nxt)
            cur_logits.copy_(lg_out)
            for b, old_len, ws, old_ps, old_kv, old_lg in saved:
                engine.pos_glob[b, old_len] = -1
                engine.pos_slide[b, ws] = old_ps
                for s_idx, kv_pair in enumerate(old_kv):
                    if kv_pair is not None:
                        engine.k_buf[s_idx][b, :, ws, :].copy_(kv_pair[0])
                        engine.v_buf[s_idx][b, :, ws, :].copy_(kv_pair[1])
                engine.slot_len[b] = old_len
                cur_logits[b].copy_(old_lg)
        else:
            lg_out = engine.decode_step(nxt)
            cur_logits.copy_(lg_out)

        now = time.perf_counter()
        if now - last_log >= 60.0:
            n_act = sum(1 for t in active if t is not None)
            lens = [len(gen_ids[b]) for b in range(B) if active[b] is not None]
            print(f"[w{wid}] hb | active={n_act}/{B} lens={lens} | done={done_cnt} | agg={tot_tok/max(1e-6,now-t0):.0f} tok/s | el={(now-t0)/60:.1f}m", flush=True)
            last_log = now

    print(f"[w{wid}] FINISHED | done={done_cnt} tok={tot_tok:,} el={(time.perf_counter()-t0)/60:.1f}m", flush=True)


# ---------------------------------------------------------------------------
# Coordinator: build queues, spawn 8 workers, merge & grade
# ---------------------------------------------------------------------------

def _done_keys(jsonl_path: Path) -> set:
    keys = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                keys.add((r["bench"], str(r["id"])))
            except Exception:
                pass
    return keys


def _load_dedup_jsonl(jsonl_path: Path) -> Dict[Tuple[str, str], Dict]:
    out: Dict[Tuple[str, str], Dict] = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                out[(r["bench"], str(r["id"]))] = r
            except Exception:
                pass
    return out


def _build_pass1_queue(q_path: Path, p1_out: Path, benches: List[str], seed: int = 202601, reuse_gpqa_json: Optional[Path] = None) -> Tuple[int, List[Dict], Dict[str, int]]:
    reused_gpqa = []
    expected: Dict[str, int] = {}
    if reuse_gpqa_json is not None:
        if not reuse_gpqa_json.exists():
            raise FileNotFoundError(f"--reuse-gpqa-json not found: {reuse_gpqa_json}")
        d = json.loads(reuse_gpqa_json.read_text())
        for x in d.get("details", []):
            if not x.get("truncated"):
                reused_gpqa.append(x)
        print(f"[coord] reusing {len(reused_gpqa)} finished GPQA-198 rows from {reuse_gpqa_json}", flush=True)

    done = _done_keys(p1_out)
    tasks: List[Dict] = []
    for b in benches:
        if b in ("aime_2026", "hmmt_2025", "hmmt_2026"):
            rows = load_math_bench(b)
            expected[b] = len(rows)
            for r in rows:
                if (b, str(r["id"])) not in done:
                    tasks.append({"bench": b, "id": r["id"], "prompt": r["prompt"], "gold": r["gold"], "max_tokens": 16384, "min_gen": 1024, "meta": {}})
        elif b == "lcb_v6":
            rows = load_lcb_v6()
            expected[b] = len(rows)
            for r in rows:
                if (b, str(r["id"])) not in done:
                    tasks.append({"bench": b, "id": r["id"], "prompt": r["prompt"], "gold": "", "max_tokens": 16384, "min_gen": 1024,
                                  "meta": {"title": r["title"], "difficulty": r["difficulty"], "metadata": r["metadata"], "public_tests": r["public_tests"], "private_tests": r["private_tests"]}})
        elif b == "gpqa_diamond":
            rows = load_gpqa(seed)
            expected[b] = len(rows)
            reused_ids = {int(x["id"]) for x in reused_gpqa}
            # Also skip truncated rows from reuse file ONLY in pass1? No — run truncated in pass2 directly!
            trunc_reuse_ids = set()
            if reuse_gpqa_json is not None:
                d = json.loads(reuse_gpqa_json.read_text())
                trunc_reuse_ids = {int(x["id"]) for x in d.get("details", []) if x.get("truncated")}
            for r in rows:
                rid = int(r["id"])
                if rid in reused_ids or rid in trunc_reuse_ids:
                    continue
                if (b, str(rid)) not in done:
                    tasks.append({"bench": b, "id": rid, "prompt": r["prompt"], "gold": r["gold"], "max_tokens": 16384, "min_gen": 1024, "meta": {}})

    q_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + ("\n" if tasks else ""))
    return len(tasks), reused_gpqa, expected


def _build_followup_queue(
    q_path: Path, prev_jsonls: List[Path], out_jsonl: Path, benches: List[str],
    max_tokens: int, min_gen: int, seed: int = 202601,
    reuse_gpqa_json: Optional[Path] = None, include_aa_lcr: bool = False,
) -> int:
    gpqa_map = {int(r["id"]): r for r in load_gpqa(seed)} if "gpqa_diamond" in benches else {}
    math_maps = {b: {int(r["id"]): r for r in load_math_bench(b)} for b in ("aime_2026", "hmmt_2025", "hmmt_2026") if b in benches}
    lcb_map = {str(r["id"]): r for r in load_lcb_v6()} if "lcb_v6" in benches else {}

    # Latest result per (bench, id) across previous passes
    latest: Dict[Tuple[str, str], Dict] = {}
    if reuse_gpqa_json is not None and "gpqa_diamond" in benches:
        d = json.loads(reuse_gpqa_json.read_text())
        for x in d.get("details", []):
            latest[("gpqa_diamond", str(x["id"]))] = {"bench": "gpqa_diamond", "id": x["id"], "truncated": bool(x.get("truncated"))}
    for jp in prev_jsonls:
        latest.update(_load_dedup_jsonl(jp))

    already = _done_keys(out_jsonl)
    tasks: List[Dict] = []
    for (b, tid), rec in latest.items():
        if not rec.get("truncated") or (b, tid) in already:
            continue
        if b == "gpqa_diamond" and int(tid) in gpqa_map:
            r = gpqa_map[int(tid)]
            tasks.append({"bench": b, "id": r["id"], "prompt": r["prompt"], "gold": r["gold"], "max_tokens": max_tokens, "min_gen": min_gen, "meta": {}})
        elif b in math_maps and int(tid) in math_maps[b]:
            r = math_maps[b][int(tid)]
            tasks.append({"bench": b, "id": r["id"], "prompt": r["prompt"], "gold": r["gold"], "max_tokens": max_tokens, "min_gen": min_gen, "meta": {}})
        elif b == "lcb_v6" and str(tid) in lcb_map:
            r = lcb_map[str(tid)]
            tasks.append({"bench": b, "id": r["id"], "prompt": r["prompt"], "gold": "", "max_tokens": max_tokens, "min_gen": min_gen,
                          "meta": {"title": r["title"], "difficulty": r["difficulty"], "metadata": r["metadata"], "public_tests": r["public_tests"], "private_tests": r["private_tests"]}})

    if include_aa_lcr and "aa_lcr" in benches:
        for r in load_aa_lcr():
            if ("aa_lcr", str(r["id"])) not in already:
                tasks.append({"bench": "aa_lcr", "id": r["id"], "prompt": r["prompt"], "gold": r["gold"], "max_tokens": 32768, "min_gen": 2048,
                              "meta": {"category": r["category"], "input_tokens_meta": r["input_tokens_meta"], "n_docs": r["n_docs"]}})

    q_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + ("\n" if tasks else ""))
    return len(tasks)


def _run_workers(args, queue_path: Path, cursor_path: Path, out_jsonl: Path, batch_size: int, max_gcap: int, pass_tag: str):
    if cursor_path.exists():
        cursor_path.unlink()
    n_gpus = int(args.n_gpus)
    procs = []
    for g in range(n_gpus):
        cmd = [
            sys.executable, __file__, "--mode", "worker",
            "--worker-id", str(g), "--gpu-id", str(g),
            "--ckpt", args.ckpt,
            "--queue", str(queue_path),
            "--cursor", str(cursor_path),
            "--out-jsonl", str(out_jsonl),
            "--batch-size", str(batch_size),
            "--max-global-cap", str(max_gcap),
            "--temperature", str(args.temperature),
            "--top-p", str(args.top_p),
            "--top-k", str(args.top_k),
            "--seed", str(args.seed),
        ]
        env = os.environ.copy()
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        log_f = open(Path(args.out_dir) / f"{pass_tag}_gpu{g}.log", "w")
        procs.append((g, subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT), log_f))
    print(f"[coord] {pass_tag}: spawned {n_gpus} workers (B={batch_size}/GPU, gcap={max_gcap})", flush=True)
    for g, p, lf in procs:
        rc = p.wait()
        lf.close()
        print(f"[coord] {pass_tag} gpu{g} exited rc={rc}", flush=True)
        if rc != 0:
            raise RuntimeError(f"{pass_tag} gpu{g} failed rc={rc}")


def _merge_and_grade(out_dir: Path, pass_jsonls: List[Tuple[str, Path]], reused_gpqa: List[Dict], expected: Dict[str, int]) -> Dict[str, Any]:
    by_key: Dict[Tuple[str, str], Dict] = {}
    for x in reused_gpqa:
        by_key[("gpqa_diamond", str(x["id"]))] = {
            "bench": "gpqa_diamond", "id": x["id"], "gold": x["gold"], "pred": x["pred"],
            "ok": x["ok"], "gen_tokens": x["gen_tokens"], "truncated": False, "rep_loop": x.get("rep_loop", False), "pass": "reused_16k",
        }
    for src_tag, jp in pass_jsonls:
        if not jp.exists():
            continue
        for k, r in _load_dedup_jsonl(jp).items():
            r["pass"] = src_tag
            by_key[k] = r  # later pass overwrites earlier truncated rows!

    summary: Dict[str, Any] = {}
    benches = ["gpqa_diamond", "aime_2026", "hmmt_2025", "hmmt_2026", "lcb_v6", "aa_lcr"]
    for b in benches:
        items = [v for (bk, _), v in by_key.items() if bk == b]
        if not items:
            continue
        details = []
        correct = fin = fin_ok = trunc = rep = 0
        if b == "gpqa_diamond":
            for it in items:
                if "pred" in it and "ok" in it and it["pass"] == "reused_16k":
                    pred, ok = it["pred"], bool(it["ok"])
                else:
                    pred = _extract_choice(it["text"])
                    ok = (pred == it["gold"])
                correct += int(ok); trunc += int(it["truncated"]); rep += int(it["rep_loop"])
                if not it["truncated"]:
                    fin += 1; fin_ok += int(ok)
                details.append({"id": it["id"], "gold": it["gold"], "pred": pred, "ok": ok, "gen_tokens": it["gen_tokens"], "truncated": it["truncated"], "rep_loop": it["rep_loop"], "pass": it["pass"]})
            payload = {"bench": b, "n": len(items), "correct": correct, "acc": correct / len(items), "finished": fin, "finished_correct": fin_ok, "truncated": trunc, "rep_loops": rep, "details": details}
        elif b in ("aime_2026", "hmmt_2025", "hmmt_2026"):
            for it in items:
                pred = _extract_boxed_str(it["text"])
                ok = _math_equal(pred, it["gold"])
                correct += int(ok); trunc += int(it["truncated"]); rep += int(it["rep_loop"])
                if not it["truncated"]:
                    fin += 1; fin_ok += int(ok)
                details.append({"id": it["id"], "gold": it["gold"], "pred": pred, "ok": ok, "gen_tokens": it["gen_tokens"], "truncated": it["truncated"], "rep_loop": it["rep_loop"], "pass": it["pass"]})
            payload = {"bench": b, "n": len(items), "correct": correct, "acc": correct / len(items), "finished": fin, "finished_correct": fin_ok, "truncated": trunc, "rep_loops": rep, "details": details}
        elif b == "lcb_v6":
            for it in items:
                code = _extract_python_code(it["text"])
                m = it.get("meta", {})
                tests = (m.get("public_tests") or []) + (m.get("private_tests") or [])
                passed, total = _grade_lcb_problem(code, tests, m.get("metadata", {}), timeout_s=4.0)
                ok = (total > 0 and passed == total)
                correct += int(ok); trunc += int(it["truncated"]); rep += int(it["rep_loop"])
                details.append({"id": it["id"], "title": m.get("title", ""), "difficulty": m.get("difficulty", ""), "passed": passed, "total_tests": total, "ok": ok, "gen_tokens": it["gen_tokens"], "truncated": it["truncated"], "rep_loop": it["rep_loop"], "pass": it["pass"]})
            payload = {"bench": b, "n": len(items), "correct": correct, "acc": correct / len(items), "truncated": trunc, "rep_loops": rep, "details": details}
        else:  # aa_lcr
            em_ok = sub_ok = 0
            for it in items:
                ans = it["text"].split("</think>")[-1].replace("<|im_end|>", "").strip()
                gold = it["gold"]
                em = (ans.lower().strip() == gold.lower().strip())
                sub = (gold.lower().strip() in ans.lower().strip()) if gold.strip() else False
                em_ok += int(em); sub_ok += int(sub); trunc += int(it["truncated"]); rep += int(it["rep_loop"])
                details.append({"id": it["id"], "category": it.get("meta", {}).get("category", ""), "prompt_tokens": it["prompt_tokens"], "gen_tokens": it["gen_tokens"], "gold": gold, "pred": ans[:1000], "em": em, "substr": sub, "truncated": it["truncated"], "rep_loop": it["rep_loop"]})
            payload = {"bench": b, "n": len(items), "em_correct": em_ok, "em_acc": em_ok / len(items), "substr_correct": sub_ok, "substr_acc": sub_ok / len(items), "truncated": trunc, "rep_loops": rep, "details": details}
        (out_dir / f"{b}.json").write_text(json.dumps(payload, indent=2))
        s_row = {k: v for k, v in payload.items() if k != "details"}
        if b in expected and len(items) != expected[b]:
            print(f"[WARN] {b}: got {len(items)} != expected {expected[b]}!", flush=True)
            s_row["expected"] = expected[b]
        summary[b] = s_row
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def self_test_main(args):
    """Verify ContinuousBatchEngine greedy output matches SingleAllocGraphEngine bit-for-bit."""
    from safetensors.torch import load_file as st_load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from eval_aime_local import SingleAllocGraphEngine

    ckpt = Path(args.ckpt)
    cfg = AutoConfig.from_pretrained(ckpt, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(ckpt, use_fast=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    sd = st_load_file(str(ckpt / "model.safetensors"))
    model.load_state_dict(sd, strict=True)
    del sd
    model = model.to("cuda", dtype=torch.bfloat16).eval()

    prompts = [
        "What is 17 * 24 + 13? Reply briefly.",
        "Name three prime numbers greater than 50.",
    ]
    ids_list = [_to_id_list(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=False, tokenize=True)) for p in prompts]

    # Reference SingleAllocGraphEngine (B=1 each)
    ref_outs = []
    for ids in ids_list:
        eng = SingleAllocGraphEngine(model, cfg, batch_size=1, max_global_cap=1024, max_pad=0, glob_bucket_step=512)
        inp = torch.tensor([ids], dtype=torch.long, device="cuda")
        pos = torch.arange(len(ids), dtype=torch.long, device="cuda").unsqueeze(0)
        lg = eng.reset_and_prefill(inp, pos, [0])
        np_t = torch.tensor([[len(ids)]], dtype=torch.long, device="cuda")
        out = []
        for _ in range(24):
            nxt = lg.argmax(dim=-1)
            out.append(int(nxt.item()))
            lg = eng.decode_step(nxt, np_t)
            np_t = np_t + 1
        ref_outs.append(out)
        del eng

    # ContinuousBatchEngine (B=2 mixed lengths!)
    ceng = ContinuousBatchEngine(model, cfg, batch_size=2, max_global_cap=1024, glob_bucket_step=512)
    l0 = ceng.prefill_slot(0, ids_list[0])
    l1 = ceng.prefill_slot(1, ids_list[1])
    cur = torch.cat([l0, l1], dim=0)
    got = [[], []]
    for _ in range(24):
        nxt = cur.argmax(dim=-1)
        got[0].append(int(nxt[0].item()))
        got[1].append(int(nxt[1].item()))
        cur = ceng.decode_step(nxt)

    print("ref[0]:", ref_outs[0])
    print("got[0]:", got[0])
    print("ref[1]:", ref_outs[1])
    print("got[1]:", got[1])
    assert ref_outs[0] == got[0] and ref_outs[1] == got[1], "MISMATCH between ContinuousBatchEngine and SingleAllocGraphEngine!"
    print("SELF-TEST PASSED: 100% BIT-EXACT GREEDY MATCH ACROSS MIXED-LENGTH SLOTS!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["coord", "worker", "selftest"], default="coord")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", default="/root/eval128k_out")
    ap.add_argument("--benches", default="gpqa_diamond,aime_2026")
    ap.add_argument("--reuse-gpqa-json", default="")
    ap.add_argument("--n-gpus", type=int, default=8)
    ap.add_argument("--pass1-bs", type=int, default=16)
    ap.add_argument("--pass2-bs", type=int, default=6)
    ap.add_argument("--pass3-bs", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=202601)
    # Worker-only args
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--queue", default="")
    ap.add_argument("--cursor", default="")
    ap.add_argument("--out-jsonl", default="")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-global-cap", type=int, default=20480)
    args = ap.parse_args()

    if args.mode == "selftest":
        self_test_main(args)
        return
    if args.mode == "worker":
        worker_main(args)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    benches = [b.strip() for b in args.benches.split(",") if b.strip()]
    t0 = time.perf_counter()
    reuse_p = Path(args.reuse_gpqa_json) if args.reuse_gpqa_json else None

    # Pass 1: fast 16K sweep (skips already-reused/truncated GPQA rows!)
    p1_q, p1_c, p1_out, p1_done = out_dir / "pass1_queue.jsonl", out_dir / "pass1_cursor.txt", out_dir / "pass1_results.jsonl", out_dir / "PASS1_DONE"
    n_p1, reused_gpqa, expected = _build_pass1_queue(p1_q, p1_out, benches, args.seed, reuse_p)
    print(f"=== PASS 1 (16K): {n_p1} items ({args.n_gpus}x B={args.pass1_bs}) | benches={benches} ===", flush=True)
    if not p1_done.exists() and n_p1 > 0:
        _run_workers(args, p1_q, p1_c, p1_out, args.pass1_bs, 20480, "pass1")
        p1_done.write_text("ok\n")
    print(f"=== PASS 1 DONE in {(time.perf_counter()-t0)/60:.1f}m ===", flush=True)

    # Pass 2: mid 48K sweep (cuts KV traffic ~2.5x vs jumping straight to 134K!)
    p2_q, p2_c, p2_out, p2_done = out_dir / "pass2_48k_queue.jsonl", out_dir / "pass2_48k_cursor.txt", out_dir / "pass2_48k_results.jsonl", out_dir / "PASS2_DONE"
    n_p2 = _build_followup_queue(p2_q, [p1_out], p2_out, benches, max_tokens=49152, min_gen=2048, seed=args.seed, reuse_gpqa_json=reuse_p, include_aa_lcr=False)
    print(f"=== PASS 2 (48K): {n_p2} items ({args.n_gpus}x B={args.pass2_bs}) ===", flush=True)
    if not p2_done.exists() and n_p2 > 0:
        _run_workers(args, p2_q, p2_c, p2_out, args.pass2_bs, 53248, "pass2_48k")
        p2_done.write_text("ok\n")
    print(f"=== PASS 2 DONE in {(time.perf_counter()-t0)/60:.1f}m ===", flush=True)

    # Pass 3: full upstream 131,072 cap (only items still truncated after 48K + optional AA-LCR!)
    p3_q, p3_c, p3_out, p3_done = out_dir / "pass3_128k_queue.jsonl", out_dir / "pass3_128k_cursor.txt", out_dir / "pass3_128k_results.jsonl", out_dir / "PASS3_DONE"
    n_p3 = _build_followup_queue(p3_q, [p1_out, p2_out], p3_out, benches, max_tokens=131072, min_gen=4096, seed=args.seed, reuse_gpqa_json=reuse_p, include_aa_lcr=("aa_lcr" in benches))
    print(f"=== PASS 3 (128K): {n_p3} items ({args.n_gpus}x B={args.pass3_bs}) ===", flush=True)
    if not p3_done.exists() and n_p3 > 0:
        _run_workers(args, p3_q, p3_c, p3_out, args.pass3_bs, 134144, "pass3_128k")
        p3_done.write_text("ok\n")
    print(f"=== PASS 3 DONE in {(time.perf_counter()-t0)/60:.1f}m ===", flush=True)

    summary = _merge_and_grade(out_dir, [("pass1_16k", p1_out), ("pass2_48k", p2_out), ("pass3_128k", p3_out)], reused_gpqa, expected)
    print(f"=== FULL 128K EVAL COMPLETE in {(time.perf_counter()-t0)/60:.1f}m ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
