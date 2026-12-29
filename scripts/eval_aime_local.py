#!/usr/bin/env python3
"""Max-context local AIME 2026 evaluator for RTX 5060 Ti (16 GiB VRAM).

Uses single-allocation pre-allocated bf16 KV buffers (zero OOM fragmentation
when growing global buckets up to 128K), zero-copy circular ring buffer for
sliding slots (W=4096, sink=16), explicit SDPBackend.CUDNN_ATTENTION on fixed
bucket views, and full CUDA Graph capture over all 44 logical layers + lm_head.

Features:
  - Resumable: saves results JSON + full-text JSONL after EVERY problem.
  - Per-problem deterministic RNG (`seed + idx`) for reproducible resume.
  - Live progress line every `--log-every` tokens (tok/s, ms/step, VRAM, ETA).

Usage:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/alfi/miniforge3/envs/mle-corpus/bin/python3 scripts/eval_aime_local.py \
    --ckpt checkpoints/a100_muon_step1900 \
    --out results/a100_step1900_aime2026_128k_local.json \
    --max-tokens 131072 --batch-size 1 --resume
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def _apply_rotary_pos_emb(q, k, cos, sin):
    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def _apply_rotary_q(q, cos, sin):
    x1 = q[..., : q.shape[-1] // 2]
    x2 = q[..., q.shape[-1] // 2 :]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (torch.cat((-x2, x1), dim=-1) * sin)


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


class SingleAllocGraphEngine:
    """Single-allocation static KV cache + fixed-bucket cuDNN + CUDAGraph.

    Pre-allocates global buffers ONCE at `max_global_cap` so growing the active
    attention bucket from 2K -> 128K never triggers temporary 2x VRAM spikes.
    """

    def __init__(
        self,
        model,
        cfg,
        batch_size: int,
        max_global_cap: int,
        max_pad: int = 0,
        glob_bucket_step: int = 4096,
        device: str = "cuda",
    ):
        self.model = model
        self.inner = model.model
        self.layers = list(self.inner.layers)
        self.num_phys = len(self.layers)
        self.num_loops = int(getattr(cfg, "num_loops", 2))
        self.skip_norm = bool(getattr(cfg, "skip_loop_final_norm", False))
        self.n_slots = self.num_phys * self.num_loops
        self.B_alloc = int(batch_size)
        self.B = int(batch_size)
        self.Hkv = int(cfg.num_key_value_heads)
        self.D = int(cfg.head_dim)
        self.device = device
        self.dtype = torch.bfloat16

        self.real_window = int(cfg.sliding_window)
        self.real_sink = int(cfg.sliding_window_sink_tokens)
        self.recent_len = self.real_window - self.real_sink
        self.max_pad = int(max_pad)
        self.keep_sink = self.real_sink + self.max_pad
        raw_slide_cap = self.keep_sink + self.recent_len
        self.slide_cap = ((raw_slide_cap + 63) // 64) * 64
        self.glob_bucket_step = int(glob_bucket_step)
        self.max_global_cap = ((int(max_global_cap) + 63) // 64) * 64

        self.shared = list(cfg.shared_kv_from)
        self.is_slide = list(cfg.sliding_window_pattern)
        self.sources = set(s for s in self.shared if s is not None)

        # Single allocation up front (zero fragmentation / zero OOM spike on grow)
        self.k_buf: List[Optional[torch.Tensor]] = [None] * self.n_slots
        self.v_buf: List[Optional[torch.Tensor]] = [None] * self.n_slots
        for s in range(self.n_slots):
            if self.shared[s] is not None:
                continue
            cap = self.slide_cap if self.is_slide[s] else self.max_global_cap
            self.k_buf[s] = torch.zeros(
                (self.B_alloc, self.Hkv, cap, self.D), dtype=self.dtype, device=device
            )
            self.v_buf[s] = torch.zeros(
                (self.B_alloc, self.Hkv, cap, self.D), dtype=self.dtype, device=device
            )

        self.pos_slide_full = torch.full((self.slide_cap,), -1, dtype=torch.long, device=device)
        self.pos_glob_full = torch.full((self.max_global_cap,), -1, dtype=torch.long, device=device)
        self.mask_slide_full = torch.zeros(
            (self.B_alloc, 1, 1, self.slide_cap), dtype=torch.bool, device=device
        )
        self.mask_glob_full = torch.zeros(
            (self.B_alloc, 1, 1, self.max_global_cap), dtype=torch.bool, device=device
        )
        self.mask_glob_as_slide_full = torch.zeros(
            (self.B_alloc, 1, 1, self.max_global_cap), dtype=torch.bool, device=device
        )

        self.pad_col = torch.zeros((self.B_alloc, 1), dtype=torch.long, device=device)
        self.glob_cap = self.glob_bucket_step
        self._cur_write_pos = 0
        self._graph = None
        self._static_inp = None
        self._static_pos = None
        self._static_qpos = None
        self._static_widx_g = None
        self._static_widx_s = None
        self._static_logits = None

    def kv_allocated_bytes(self) -> int:
        return sum(2 * k.numel() * k.element_size() for k in self.k_buf if k is not None)

    def _round_glob_cap(self, needed: int) -> int:
        step = self.glob_bucket_step
        cap = ((needed + step - 1) // step) * step
        return min(max(cap, step), self.max_global_cap)

    def _invalidate_graph(self):
        self._graph = None
        self._static_inp = None
        self._static_pos = None
        self._static_qpos = None
        self._static_widx_g = None
        self._static_widx_s = None
        self._static_logits = None

    def reset_and_prefill(self, input_ids: torch.Tensor, pos_ids: torch.Tensor, pad_lens: List[int]) -> torch.Tensor:
        """Reset state cleanly for a new batch (no reallocation!) and prefill."""
        B, q_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        assert B <= self.B_alloc, f"B={B} > B_alloc={self.B_alloc}"
        assert q_len <= self.slide_cap, f"prompt len {q_len} > slide_cap {self.slide_cap}"
        assert max(pad_lens) <= self.max_pad, f"max_pad {max(pad_lens)} > allocated {self.max_pad}"

        self.B = B
        self.pad_col = torch.tensor(pad_lens, device=self.device, dtype=torch.long).view(B, 1)
        self.pos_slide_full.fill_(-1)
        self.pos_glob_full.fill_(-1)
        self.mask_slide_full.zero_()
        self.mask_glob_full.zero_()
        self.mask_glob_as_slide_full.zero_()
        self.glob_cap = self._round_glob_cap(q_len + 256)
        self._cur_write_pos = q_len
        self._invalidate_graph()

        q_pos = torch.arange(q_len, device=self.device, dtype=torch.long)
        self.pos_slide_full[:q_len].copy_(q_pos)
        self.pos_glob_full[:q_len].copy_(q_pos)

        pad_4d = self.pad_col.view(B, 1, 1, 1)
        qp = q_pos.view(1, 1, q_len, 1)
        kp = q_pos.view(1, 1, 1, q_len)
        valid_k = kp >= pad_4d
        base_mask = (kp <= qp) & valid_k
        self_diag = (~(qp >= pad_4d)) & (kp == qp)
        mask_glob_pf = base_mask | self_diag
        in_win = (kp > (qp - self.recent_len)) | (
            (kp >= pad_4d) & (kp < (pad_4d + self.real_sink))
        )
        mask_slide_pf = (base_mask & in_win) | self_diag

        with torch.inference_mode():
            h = self.inner.embed_tokens(input_ids)
            shared_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            for loop_idx in range(self.num_loops):
                for p_idx, dl in enumerate(self.layers):
                    slot = loop_idx * self.num_phys + p_idx
                    norm_h = dl.input_layernorm(h)
                    sa = dl.self_attn
                    q = sa.q_proj(norm_h).view(B, q_len, sa.num_heads, self.D).transpose(1, 2)
                    cos, sin = sa.rotary_emb(q, pos_ids)
                    src = self.shared[slot]
                    if src is not None:
                        q_rot = _apply_rotary_pos_emb(q, q[:, :1, :, :], cos, sin)[0]
                        ka, va = shared_kv[src]
                    else:
                        k = sa.k_proj(norm_h).view(B, q_len, self.Hkv, self.D).transpose(1, 2)
                        v = sa.v_proj(norm_h).view(B, q_len, self.Hkv, self.D).transpose(1, 2)
                        q_rot, k_rot = _apply_rotary_pos_emb(q, k, cos, sin)
                        self.k_buf[slot][:B, :, :q_len, :].copy_(k_rot)
                        self.v_buf[slot][:B, :, :q_len, :].copy_(v)
                        ka = self.k_buf[slot][:B, :, :q_len, :]
                        va = self.v_buf[slot][:B, :, :q_len, :]
                        if slot in self.sources:
                            shared_kv[slot] = (ka, va)
                    kv_slot = src if src is not None else slot
                    m = mask_slide_pf if (self.is_slide[kv_slot] or self.is_slide[slot]) else mask_glob_pf
                    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                        ao = F.scaled_dot_product_attention(
                            q_rot, ka, va, attn_mask=m, is_causal=False, enable_gqa=True
                        )
                    ao = ao.transpose(1, 2).contiguous().view(B, q_len, sa.num_heads * self.D)
                    h = h + sa.o_proj(ao)
                    h = h + dl.mlp(dl.post_attention_layernorm(h))
                if not self.skip_norm:
                    h = self.inner.norm(h)
            if self.skip_norm:
                h = self.inner.norm(h)
            return self.model.lm_head(h[:, -1:, :]).squeeze(1)

    def _run_decode_body(self, inp_t, pos_t, qpos_t, widx_g_t, widx_s_t):
        B = self.B
        gcap = self.glob_cap

        self.pos_glob_full.index_copy_(0, widx_g_t, qpos_t)
        self.pos_slide_full.index_copy_(0, widx_s_t, qpos_t)

        pad_c = self.pad_col  # [B, 1]
        pg = self.pos_glob_full[:gcap].view(1, -1)
        ps = self.pos_slide_full.view(1, -1)
        mg = self.mask_glob_full[:B, :, :, :gcap]
        mgs = self.mask_glob_as_slide_full[:B, :, :, :gcap]
        ms = self.mask_slide_full[:B]

        mg.copy_((pg >= pad_c).view(B, 1, 1, -1))
        mgs.copy_(((pg >= pad_c) & ((pg < (pad_c + self.real_sink)) | (pg > (qpos_t - self.recent_len)))).view(B, 1, 1, -1))
        ms.copy_(((ps >= pad_c) & ((ps < (pad_c + self.real_sink)) | (ps > (qpos_t - self.recent_len)))).view(B, 1, 1, -1))

        h = self.inner.embed_tokens(inp_t)
        shared_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for loop_idx in range(self.num_loops):
            for p_idx, dl in enumerate(self.layers):
                slot = loop_idx * self.num_phys + p_idx
                norm_h = dl.input_layernorm(h)
                sa = dl.self_attn
                q = sa.q_proj(norm_h).view(B, 1, sa.num_heads, self.D).transpose(1, 2)
                cos, sin = sa.rotary_emb(q, pos_t)
                src = self.shared[slot]
                if src is not None:
                    q_rot = _apply_rotary_q(q, cos, sin)
                    ka, va = shared_kv[src]
                else:
                    k = sa.k_proj(norm_h).view(B, 1, self.Hkv, self.D).transpose(1, 2)
                    v = sa.v_proj(norm_h).view(B, 1, self.Hkv, self.D).transpose(1, 2)
                    q_rot, k_rot = _apply_rotary_pos_emb(q, k, cos, sin)
                    if self.is_slide[slot]:
                        self.k_buf[slot][:B].index_copy_(2, widx_s_t, k_rot)
                        self.v_buf[slot][:B].index_copy_(2, widx_s_t, v)
                        ka = self.k_buf[slot][:B]
                        va = self.v_buf[slot][:B]
                    else:
                        self.k_buf[slot][:B].index_copy_(2, widx_g_t, k_rot)
                        self.v_buf[slot][:B].index_copy_(2, widx_g_t, v)
                        ka = self.k_buf[slot][:B, :, :gcap, :]
                        va = self.v_buf[slot][:B, :, :gcap, :]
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
                    ao = F.scaled_dot_product_attention(
                        q_rot, ka, va, attn_mask=m, is_causal=False, enable_gqa=True
                    )
                ao = ao.transpose(1, 2).contiguous().view(B, 1, sa.num_heads * self.D)
                h = h + sa.o_proj(ao)
                h = h + dl.mlp(dl.post_attention_layernorm(h))
            if not self.skip_norm:
                h = self.inner.norm(h)
        if self.skip_norm:
            h = self.inner.norm(h)
        return self.model.lm_head(h[:, -1:, :]).squeeze(1)

    def _slide_write_idx(self, write_pos: int) -> int:
        if write_pos < self.keep_sink:
            return write_pos
        return self.keep_sink + ((write_pos - self.keep_sink) % self.recent_len)

    def decode_step(self, nxt_ids: torch.Tensor, next_pos: torch.Tensor) -> torch.Tensor:
        write_pos = self._cur_write_pos
        if write_pos >= self.glob_cap:
            new_cap = self._round_glob_cap(write_pos + 1)
            assert new_cap > self.glob_cap, f"glob_cap overflow: {write_pos} >= {self.max_global_cap}"
            self.glob_cap = new_cap
            self._invalidate_graph()
        widx_s = self._slide_write_idx(write_pos)
        self._cur_write_pos = write_pos + 1

        if self._graph is None:
            self._static_inp = nxt_ids.unsqueeze(1).clone()
            self._static_pos = next_pos.clone()
            self._static_qpos = torch.tensor([write_pos], device=self.device, dtype=torch.long)
            self._static_widx_g = torch.tensor([write_pos], device=self.device, dtype=torch.long)
            self._static_widx_s = torch.tensor([widx_s], device=self.device, dtype=torch.long)

            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s), torch.inference_mode():
                _ = self._run_decode_body(
                    self._static_inp, self._static_pos, self._static_qpos,
                    self._static_widx_g, self._static_widx_s,
                )
            torch.cuda.current_stream(self.device).wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.inference_mode():
                self._static_logits = self._run_decode_body(
                    self._static_inp, self._static_pos, self._static_qpos,
                    self._static_widx_g, self._static_widx_s,
                )
            self._graph = g
            self._graph.replay()
            return self._static_logits

        self._static_inp.copy_(nxt_ids.unsqueeze(1))
        self._static_pos.copy_(next_pos)
        self._static_qpos.fill_(write_pos)
        self._static_widx_g.fill_(write_pos)
        self._static_widx_s.fill_(widx_s)
        self._graph.replay()
        return self._static_logits


def sample_batch(logits_bv: torch.Tensor, temperature: float, top_p: float, top_k: int = 0) -> torch.Tensor:
    if temperature <= 0.0:
        return logits_bv.argmax(dim=-1)
    if top_k and 0 < int(top_k) < logits_bv.shape[-1]:
        k = int(top_k)
        vals, idxs = torch.topk(logits_bv, k, dim=-1, sorted=True)
        lg = vals.float() / temperature
        probs = torch.softmax(lg, dim=-1)
        if top_p < 1.0:
            cum = torch.cumsum(probs, dim=-1)
            probs = probs.masked_fill((cum - probs) > top_p, 0.0)
            probs = probs / probs.sum(dim=-1, keepdim=True)
        chosen = torch.multinomial(probs, 1)
        return idxs.gather(-1, chosen).squeeze(-1)
    lg = logits_bv.float() / temperature
    probs_bv = torch.softmax(lg, dim=-1)
    sp, si = torch.sort(probs_bv, descending=True, dim=-1)
    cum = torch.cumsum(sp, dim=-1)
    sp = sp.masked_fill((cum - sp) > top_p, 0.0)
    sp = sp / sp.sum(dim=-1, keepdim=True)
    idx = torch.multinomial(sp, 1)
    return si.gather(-1, idx).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="MathArena/aime_2026")
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-tokens", type=int, default=131072)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--glob-bucket-step", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=202601)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=2048)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only-idxs", default="", help="Optional comma-separated 0-based indices")
    args = ap.parse_args()

    from datasets import load_dataset
    from safetensors.torch import load_file as st_load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    traces_p = out_p.with_suffix(".jsonl")

    done_map: Dict[int, dict] = {}
    if args.resume and out_p.exists():
        prev = json.loads(out_p.read_text())
        for item in prev.get("details", []):
            done_map[int(item["idx"])] = item
        print(f"Resuming from {out_p}: {len(done_map)} problems already complete", flush=True)

    ckpt = Path(args.ckpt)
    print(f"GPU: {torch.cuda.get_device_name(0)} | loading {ckpt}", flush=True)
    cfg = AutoConfig.from_pretrained(ckpt, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(ckpt, use_fast=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    sd = st_load_file(str(ckpt / "model.safetensors"))
    model.load_state_dict(sd, strict=True)
    del sd
    model = model.to(device="cuda", dtype=torch.bfloat16).eval()

    ds = load_dataset(args.dataset, split=args.split)
    probs = [(i, row["problem"], int(str(row["answer"]).strip())) for i, row in enumerate(ds)]
    if args.only_idxs.strip():
        want = {int(x) for x in args.only_idxs.split(",") if x.strip()}
        probs = [p for p in probs if p[0] in want]
    elif args.limit > 0:
        probs = probs[: args.limit]
    total_target = len(probs)

    # Tokenize all prompts up front so we know max_prompt_len & exact single allocation
    prompt_ids: Dict[int, List[int]] = {}
    for idx, q, _ in probs:
        prompt = q + "\n\nSolve carefully and put your final integer answer inside \\boxed{}."
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True, enable_thinking=True, tokenize=True,
        )
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        elif isinstance(ids, dict):
            ids = ids["input_ids"]
        if len(ids) > 0 and isinstance(ids[0], list):
            ids = ids[0]
        prompt_ids[idx] = [int(x) for x in ids]

    max_prompt_len = max(len(v) for v in prompt_ids.values())
    max_pad = max_prompt_len - min(len(v) for v in prompt_ids.values()) if args.batch_size > 1 else 0
    max_global_cap = max_prompt_len + args.max_tokens + 16
    eos = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    engine = SingleAllocGraphEngine(
        model, cfg,
        batch_size=args.batch_size,
        max_global_cap=max_global_cap,
        max_pad=max_pad,
        glob_bucket_step=args.glob_bucket_step,
        device="cuda",
    )
    print(
        f"Allocated single-shot bf16 KV: {engine.kv_allocated_bytes()/2**30:.2f} GiB | "
        f"max_tokens={args.max_tokens} max_global_cap={engine.max_global_cap} "
        f"slide_cap={engine.slide_cap} bs={args.batch_size} | "
        f"vram_alloc={torch.cuda.memory_allocated()/2**30:.2f} GiB",
        flush=True,
    )

    pending = [p for p in probs if p[0] not in done_map]
    t_all = time.perf_counter()

    def write_summary():
        details = [done_map[i] for i in sorted(done_map.keys())]
        correct = sum(int(x["ok"]) for x in details)
        trunc = sum(int(x["truncated"]) for x in details)
        tot_toks = sum(int(x["completion_tokens"]) for x in details)
        res = {
            "model": ckpt.name,
            "dataset": args.dataset,
            "split": args.split,
            "max_tokens": args.max_tokens,
            "batch_size": args.batch_size,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "seed": args.seed,
            "gpu": torch.cuda.get_device_name(0),
            "done": len(details),
            "total": total_target,
            "correct": correct,
            "acc": (correct / len(details)) if details else 0.0,
            "truncated": trunc,
            "total_completion_tokens": tot_toks,
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "details": details,
        }
        out_p.write_text(json.dumps(res, indent=2))
        return res

    # Process in chunks of args.batch_size (for B=1, strictly 1 problem at a time)
    for start in range(0, len(pending), args.batch_size):
        chunk = pending[start : start + args.batch_size]
        B = len(chunk)
        lens = [len(prompt_ids[idx]) for idx, _, _ in chunk]
        max_len = max(lens)
        pad_lens = [max_len - l for l in lens]

        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device="cuda")
        pos_ids = torch.zeros((B, max_len), dtype=torch.long, device="cuda")
        for b, (idx, _, _) in enumerate(chunk):
            p = pad_lens[b]
            seq = prompt_ids[idx]
            input_ids[b, p:] = torch.tensor(seq, dtype=torch.long, device="cuda")
            pos_ids[b, p:] = torch.arange(len(seq), dtype=torch.long, device="cuda")

        # Deterministic per-batch seed (matches single-prob seed when B=1)
        s_val = args.seed + chunk[0][0]
        torch.manual_seed(s_val)
        torch.cuda.manual_seed_all(s_val)

        t_p = time.perf_counter()
        t_mark = t_p
        last_mark = 0
        gen_ids: List[List[int]] = [[] for _ in range(B)]
        finished = [False] * B
        is_trunc = [True] * B

        with torch.inference_mode():
            logits = engine.reset_and_prefill(input_ids, pos_ids, pad_lens)
            next_pos = torch.tensor(lens, dtype=torch.long, device="cuda").unsqueeze(1)

            for step in range(args.max_tokens):
                nxt = sample_batch(logits, args.temperature, args.top_p, args.top_k)
                nxt_cpu = nxt.tolist()
                all_done = True
                for b in range(B):
                    if not finished[b]:
                        tid = int(nxt_cpu[b])
                        gen_ids[b].append(tid)
                        if eos is not None and tid == eos:
                            finished[b] = True
                            is_trunc[b] = False
                        else:
                            all_done = False
                if all_done:
                    break

                if (step + 1) == 64 or (step + 1) == 256 or (step + 1) % args.log_every == 0:
                    now = time.perf_counter()
                    dt = now - t_p
                    ms = 1000.0 * (now - t_mark) / max(1, (step + 1 - last_mark))
                    tps = (1000.0 / ms) * sum(not f for f in finished) if ms > 0 else 0.0
                    peak = torch.cuda.max_memory_allocated() / 2**30
                    ids_str = ",".join(f"#{idx+1}" for idx, _, _ in chunk)
                    print(
                        f"  [{ids_str}] step {step+1:6d}/{args.max_tokens} | gb={engine.glob_cap:6d} | "
                        f"{ms:5.2f} ms/step ({tps:4.1f} tok/s) | peak={peak:.2f}G | {dt:.0f}s",
                        flush=True,
                    )
                    t_mark = now
                    last_mark = step + 1

                logits = engine.decode_step(nxt, next_pos)
                next_pos = next_pos + 1

        elapsed_p = time.perf_counter() - t_p
        with traces_p.open("a") as tf:
            for b, (idx, _, gold) in enumerate(chunk):
                txt = tok.decode(gen_ids[b], skip_special_tokens=True)
                pred = _extract_boxed_int(txt)
                ok = (pred == gold)
                trunc = bool(is_trunc[b] and len(gen_ids[b]) >= args.max_tokens)
                item = {
                    "idx": idx,
                    "gold": gold,
                    "pred": pred,
                    "ok": bool(ok),
                    "truncated": trunc,
                    "completion_tokens": len(gen_ids[b]),
                    "elapsed_s": round(elapsed_p, 1),
                    "tail": txt[-400:],
                }
                done_map[idx] = item
                tf.write(json.dumps({**item, "text": txt}) + "\n")
                tf.flush()
                print(
                    f"DONE #{idx+1:2d}/{total_target}: pred={pred} gold={gold} ok={ok} "
                    f"trunc={trunc} tok={len(gen_ids[b]):6d} in {elapsed_p:.1f}s",
                    flush=True,
                )

        res = write_summary()
        print(
            f"  [RUNNING TOTAL] {res['correct']}/{res['done']} ({100*res['acc']:.1f}%) | "
            f"trunc={res['truncated']} | peak={res['peak_vram_gib']}G | wall={(time.perf_counter()-t_all)/60:.1f}m",
            flush=True,
        )

    res = write_summary()
    print(
        f"=== LOCAL AIME 2026 DONE: {res['correct']}/{res['done']} ({100*res['acc']:.1f}%) | "
        f"trunc={res['truncated']} | {res['total_completion_tokens']:,} tok | "
        f"peak={res['peak_vram_gib']} GiB | wall={(time.perf_counter()-t_all)/3600:.2f}h ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
