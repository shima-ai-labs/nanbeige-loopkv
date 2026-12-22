#!/usr/bin/env python3
"""Ultra-fast CUDAGraph + fixed-bucket cuDNN AIME 2026 eval on Modal H100 SXM5.

v3 fixes the two bottlenecks discovered from v2 + local profiling:
  1. Default PyTorch 2.11 SDPA with bool attn_mask + enable_gqa=True + q_len=1
     silently fell back / re-planned on growing sequence lengths (10x-43x slower!).
  2. Using fixed-size global KV buckets (+2048 steps) + zero-copy circular ring
     buffers for sliding slots lets explicit `SDPBackend.CUDNN_ATTENTION` run at
     ~86% of peak HBM bandwidth (verified locally: 384/448 GB/s on RTX 5060 Ti!).
  3. Full `torch.cuda.CUDAGraph` captures all 44 logical layers + lm_head into a
     single GPU launch per decode token (zero Python dispatch overhead).
  4. Hard safety fuse: aborts immediately if projected runtime > 12 min at step
     256 (costing < $0.03), plus Modal timeout=660s (~$0.87 max cap).

Usage:
  modal run scripts/eval_aime_modal.py --dst-name step_0001900 --out results/a100_step1900_aime2026.json
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

VOL_NAME = "nanbeige-weights"
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=False)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.11.0",
        "transformers>=5.0",
        "datasets>=3.0",
        "safetensors>=0.4",
        "accelerate>=1.0",
        "sentencepiece",
        "protobuf",
    )
    .add_local_file("src/hybrid_kv.py", "/app/src/hybrid_kv.py")
)
app = modal.App("nanbeige-aime26-graph")


def _apply_rotary_pos_emb(q, k, cos, sin):
    import torch

    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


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


class RingBucketGraphEngine:
    """Exact hybrid-KV decode engine with ring-buffer sliding slots, bucketed
    global slots, fixed-shape cuDNN GQA SDPA, and CUDA Graph capture."""

    def __init__(
        self,
        model,
        cfg,
        batch_size: int,
        max_len: int,
        pad_lens: List[int],
        max_new_tokens: int,
        glob_bucket_step: int = 2048,
        device: str = "cuda",
    ):
        import torch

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
        self.max_pad = max(pad_lens)
        self.keep_sink = self.real_sink + self.max_pad
        raw_slide_cap = self.keep_sink + self.recent_len
        self.slide_cap = ((raw_slide_cap + 63) // 64) * 64
        self.glob_bucket_step = int(glob_bucket_step)
        self.max_global_cap = max_len + max_new_tokens + 16

        self.shared = list(cfg.shared_kv_from)
        self.is_slide = list(cfg.sliding_window_pattern)
        self.sources = set(s for s in self.shared if s is not None)

        init_glob_cap = self._round_glob_cap(max_len + 256)
        self.glob_cap = init_glob_cap

        assert max_len <= self.slide_cap, f"max_len={max_len} > slide_cap={self.slide_cap}"

        self.pad_col = torch.tensor(pad_lens, device=device, dtype=torch.long).view(self.B, 1)

        # Allocate KV buffers: sliding fixed at slide_cap; global starts at init_glob_cap
        self.k_buf: List[Optional[torch.Tensor]] = [None] * self.n_slots
        self.v_buf: List[Optional[torch.Tensor]] = [None] * self.n_slots
        for s in range(self.n_slots):
            if self.shared[s] is not None:
                continue
            cap = self.slide_cap if self.is_slide[s] else self.glob_cap
            self.k_buf[s] = torch.zeros((self.B, self.Hkv, cap, self.D), dtype=self.dtype, device=device)
            self.v_buf[s] = torch.zeros((self.B, self.Hkv, cap, self.D), dtype=self.dtype, device=device)

        # Shared absolute-position trackers (one for sliding ring, one for global)
        self.pos_slide = torch.full((self.slide_cap,), -1, dtype=torch.long, device=device)
        self.pos_glob = torch.full((self.glob_cap,), -1, dtype=torch.long, device=device)

        # Static decode masks: [B, 1, 1, cap]
        self.mask_slide = torch.zeros((self.B, 1, 1, self.slide_cap), dtype=torch.bool, device=device)
        self.mask_glob = torch.zeros((self.B, 1, 1, self.glob_cap), dtype=torch.bool, device=device)
        # For sliding consumers reading a global shared KV source (e.g. slot 24 -> src 2)
        self.mask_glob_as_slide = torch.zeros((self.B, 1, 1, self.glob_cap), dtype=torch.bool, device=device)

        # Static graph I/O buffers (rebuilt on graph invalidation / batch compaction)
        self._graph = None
        self._static_inp = None
        self._static_pos = None
        self._static_qpos = None
        self._static_widx_g = None
        self._static_widx_s = None
        self._static_logits = None
        self._cur_write_pos = 0

    def _round_glob_cap(self, needed: int) -> int:
        step = self.glob_bucket_step
        cap = ((needed + step - 1) // step) * step
        return max(cap, step)

    def kv_memory_bytes(self) -> int:
        tot = 0
        for s in range(self.n_slots):
            kb = self.k_buf[s]
            if kb is not None:
                tot += 2 * kb.numel() * kb.element_size()
        return tot

    def _invalidate_graph(self):
        self._graph = None
        self._static_inp = None
        self._static_pos = None
        self._static_qpos = None
        self._static_widx_g = None
        self._static_widx_s = None
        self._static_logits = None

    def _grow_glob_if_needed(self, next_write_pos: int):
        import torch

        if next_write_pos < self.glob_cap:
            return
        new_cap = self._round_glob_cap(next_write_pos + 1)
        assert new_cap > self.glob_cap, f"glob_cap overflow: {next_write_pos} >= {self.glob_cap}"
        old_cap = self.glob_cap
        for s in range(self.n_slots):
            if self.k_buf[s] is None or self.is_slide[s]:
                continue
            new_k = torch.zeros((self.B, self.Hkv, new_cap, self.D), dtype=self.dtype, device=self.device)
            new_v = torch.zeros((self.B, self.Hkv, new_cap, self.D), dtype=self.dtype, device=self.device)
            new_k[:, :, :old_cap, :].copy_(self.k_buf[s])
            new_v[:, :, :old_cap, :].copy_(self.v_buf[s])
            self.k_buf[s] = new_k
            self.v_buf[s] = new_v
        new_pg = torch.full((new_cap,), -1, dtype=torch.long, device=self.device)
        new_pg[:old_cap].copy_(self.pos_glob)
        self.pos_glob = new_pg
        self.mask_glob = torch.zeros((self.B, 1, 1, new_cap), dtype=torch.bool, device=self.device)
        self.mask_glob_as_slide = torch.zeros((self.B, 1, 1, new_cap), dtype=torch.bool, device=self.device)
        self.glob_cap = new_cap
        self._invalidate_graph()

    def compact_batch(self, keep_idx):
        self.B = int(keep_idx.numel())
        self.pad_col = self.pad_col.index_select(0, keep_idx).contiguous()
        for s in range(self.n_slots):
            if self.k_buf[s] is None:
                continue
            self.k_buf[s] = self.k_buf[s].index_select(0, keep_idx).contiguous()
            self.v_buf[s] = self.v_buf[s].index_select(0, keep_idx).contiguous()
        self.mask_slide = self.mask_slide.index_select(0, keep_idx).contiguous()
        self.mask_glob = self.mask_glob.index_select(0, keep_idx).contiguous()
        self.mask_glob_as_slide = self.mask_glob_as_slide.index_select(0, keep_idx).contiguous()
        self._invalidate_graph()

    def prefill(self, input_ids, pos_ids):
        import torch
        import torch.nn.functional as F
        from torch.nn.attention import SDPBackend, sdpa_kernel

        q_len = int(input_ids.shape[1])
        self._cur_write_pos = q_len
        q_pos = torch.arange(q_len, device=self.device, dtype=torch.long)
        self.pos_slide[:q_len].copy_(q_pos)
        self.pos_glob[:q_len].copy_(q_pos)

        pad_4d = self.pad_col.view(self.B, 1, 1, 1)
        qp = q_pos.view(1, 1, q_len, 1)
        kp = q_pos.view(1, 1, 1, q_len)
        valid_k = kp >= pad_4d
        base_mask = (kp <= qp) & valid_k
        # Ensure padded query positions attend to themselves (no NaN softmax row)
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
                    q = sa.q_proj(norm_h).view(self.B, q_len, sa.num_heads, self.D).transpose(1, 2)
                    cos, sin = sa.rotary_emb(q, pos_ids)
                    src = self.shared[slot]
                    if src is not None:
                        q_rot = _apply_rotary_pos_emb(q, q[:, :1, :, :], cos, sin)[0]
                        ka, va = shared_kv[src]
                    else:
                        k = sa.k_proj(norm_h).view(self.B, q_len, self.Hkv, self.D).transpose(1, 2)
                        v = sa.v_proj(norm_h).view(self.B, q_len, self.Hkv, self.D).transpose(1, 2)
                        q_rot, k_rot = _apply_rotary_pos_emb(q, k, cos, sin)
                        self.k_buf[slot][:, :, :q_len, :].copy_(k_rot)
                        self.v_buf[slot][:, :, :q_len, :].copy_(v)
                        ka = self.k_buf[slot][:, :, :q_len, :]
                        va = self.v_buf[slot][:, :, :q_len, :]
                        if slot in self.sources:
                            shared_kv[slot] = (ka, va)
                    kv_slot = src if src is not None else slot
                    if self.is_slide[kv_slot]:
                        m = mask_slide_pf
                    elif self.is_slide[slot]:
                        m = mask_slide_pf
                    else:
                        m = mask_glob_pf
                    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                        ao = F.scaled_dot_product_attention(
                            q_rot, ka, va, attn_mask=m, is_causal=False, enable_gqa=True
                        )
                    ao = ao.transpose(1, 2).contiguous().view(self.B, q_len, sa.num_heads * self.D)
                    h = h + sa.o_proj(ao)
                    h = h + dl.mlp(dl.post_attention_layernorm(h))
                if not self.skip_norm:
                    h = self.inner.norm(h)
            if self.skip_norm:
                h = self.inner.norm(h)
            logits = self.model.lm_head(h[:, -1:, :]).squeeze(1)
        return logits

    def _run_decode_body(self, inp_t, pos_t, qpos_t, widx_g_t, widx_s_t):
        import torch
        import torch.nn.functional as F
        from torch.nn.attention import SDPBackend, sdpa_kernel

        # Update position trackers and masks in-place (exact inside CUDAGraph!)
        self.pos_glob.index_copy_(0, widx_g_t, qpos_t)
        self.pos_slide.index_copy_(0, widx_s_t, qpos_t)

        pad_c = self.pad_col  # [B, 1]
        pg = self.pos_glob.view(1, -1)
        ps = self.pos_slide.view(1, -1)
        # Global mask: kp >= pad_c
        self.mask_glob.copy_((pg >= pad_c).view(self.B, 1, 1, -1))
        # Global-buffer-with-sliding-window mask (for sliding consumers of a global KV source)
        mgs = (pg >= pad_c) & ((pg < (pad_c + self.real_sink)) | (pg > (qpos_t - self.recent_len)))
        self.mask_glob_as_slide.copy_(mgs.view(self.B, 1, 1, -1))
        # Sliding mask: kp >= pad_c AND (kp < pad_c + real_sink OR kp > qpos - recent_len)
        ms = (ps >= pad_c) & ((ps < (pad_c + self.real_sink)) | (ps > (qpos_t - self.recent_len)))
        self.mask_slide.copy_(ms.view(self.B, 1, 1, -1))

        h = self.inner.embed_tokens(inp_t)
        shared_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for loop_idx in range(self.num_loops):
            for p_idx, dl in enumerate(self.layers):
                slot = loop_idx * self.num_phys + p_idx
                norm_h = dl.input_layernorm(h)
                sa = dl.self_attn
                q = sa.q_proj(norm_h).view(self.B, 1, sa.num_heads, self.D).transpose(1, 2)
                cos, sin = sa.rotary_emb(q, pos_t)
                src = self.shared[slot]
                if src is not None:
                    q_rot = _apply_rotary_pos_emb(q, q, cos, sin)[0]
                    ka, va = shared_kv[src]
                else:
                    k = sa.k_proj(norm_h).view(self.B, 1, self.Hkv, self.D).transpose(1, 2)
                    v = sa.v_proj(norm_h).view(self.B, 1, self.Hkv, self.D).transpose(1, 2)
                    q_rot, k_rot = _apply_rotary_pos_emb(q, k, cos, sin)
                    widx = widx_s_t if self.is_slide[slot] else widx_g_t
                    self.k_buf[slot].index_copy_(2, widx, k_rot)
                    self.v_buf[slot].index_copy_(2, widx, v)
                    ka = self.k_buf[slot]
                    va = self.v_buf[slot]
                    if slot in self.sources:
                        shared_kv[slot] = (ka, va)
                kv_slot = src if src is not None else slot
                if self.is_slide[kv_slot]:
                    m = self.mask_slide
                elif self.is_slide[slot]:
                    m = self.mask_glob_as_slide
                else:
                    m = self.mask_glob
                with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                    ao = F.scaled_dot_product_attention(
                        q_rot, ka, va, attn_mask=m, is_causal=False, enable_gqa=True
                    )
                ao = ao.transpose(1, 2).contiguous().view(self.B, 1, sa.num_heads * self.D)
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

    def decode_step(self, nxt_ids, next_pos):
        import torch

        write_pos = self._cur_write_pos
        self._grow_glob_if_needed(write_pos)
        widx_s = self._slide_write_idx(write_pos)
        self._cur_write_pos = write_pos + 1

        if self._graph is None:
            # Capture directly on the real first step of this (B, glob_cap) bucket
            # (after saving the overwritten slot? No: single graph warmup with clone
            # then capture preserves exact KV state!).
            self._static_inp = nxt_ids.unsqueeze(1).clone()
            self._static_pos = next_pos.clone()
            self._static_qpos = torch.tensor([write_pos], device=self.device, dtype=torch.long)
            self._static_widx_g = torch.tensor([write_pos], device=self.device, dtype=torch.long)
            self._static_widx_s = torch.tensor([widx_s], device=self.device, dtype=torch.long)

            # Warmup run on side stream? No, run once to populate cuDNN workspaces,
            # overwriting write_pos which the graph replay immediately overwrites again!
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
            # Replay executes the real step cleanly (same write_pos, overwrites warmup entry)
            self._graph.replay()
            return self._static_logits

        self._static_inp.copy_(nxt_ids.unsqueeze(1))
        self._static_pos.copy_(next_pos)
        self._static_qpos.fill_(write_pos)
        self._static_widx_g.fill_(write_pos)
        self._static_widx_s.fill_(widx_s)
        self._graph.replay()
        return self._static_logits


@app.function(
    gpu="H100",
    image=image,
    volumes={"/weights": vol},
    timeout=780,  # 13 min hard cap (~$1.02 max on H100)
    cpu=4,
    memory=32768,
)
def run_aime26(
    dst_name: str = "step_0001900",
    dataset_name: str = "MathArena/aime_2026",
    split: str = "train",
    max_tokens: int = 24576,
    temperature: float = 0.6,
    top_p: float = 0.95,
    seed: int = 202601,
    limit: int = 0,
    abort_proj_min: float = 12.5,
) -> dict:
    import torch
    from datasets import load_dataset
    from safetensors.torch import load_file as st_load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    ckpt = Path("/weights") / dst_name
    print(f"GPU: {torch.cuda.get_device_name(0)} | loading {ckpt}", flush=True)

    cfg = AutoConfig.from_pretrained(ckpt, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(ckpt, use_fast=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    sd = st_load_file(str(ckpt / "model.safetensors"))
    model.load_state_dict(sd, strict=True)
    del sd
    model = model.to(device="cuda", dtype=torch.bfloat16).eval()

    ds = load_dataset(dataset_name, split=split)
    probs = [(row["problem"], int(str(row["answer"]).strip())) for row in ds]
    if limit > 0:
        probs = probs[:limit]
    B_orig = len(probs)
    print(f"Loaded {B_orig} problems from {dataset_name} ({split})", flush=True)

    prompt_ids_list: List[List[int]] = []
    for q, _ in probs:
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
        prompt_ids_list.append([int(x) for x in ids])

    lens = [len(x) for x in prompt_ids_list]
    max_len = max(lens)
    pad_lens = [max_len - l for l in lens]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    print(f"Prompt lens: min={min(lens)} max={max_len} max_pad={max(pad_lens)}", flush=True)

    engine = RingBucketGraphEngine(
        model, cfg, batch_size=B_orig, max_len=max_len, pad_lens=pad_lens,
        max_new_tokens=max_tokens, glob_bucket_step=2048, device="cuda",
    )

    input_ids = torch.full((B_orig, max_len), pad_id, dtype=torch.long, device="cuda")
    pos_ids = torch.zeros((B_orig, max_len), dtype=torch.long, device="cuda")
    for b, seq in enumerate(prompt_ids_list):
        p = pad_lens[b]
        input_ids[b, p:] = torch.tensor(seq, dtype=torch.long, device="cuda")
        pos_ids[b, p:] = torch.arange(len(seq), dtype=torch.long, device="cuda")

    eos = tok.eos_token_id

    def sample_batch(logits_bv: torch.Tensor) -> torch.Tensor:
        if temperature <= 0.0:
            return logits_bv.argmax(dim=-1)
        lg = logits_bv.float() / temperature
        probs_bv = torch.softmax(lg, dim=-1)
        sp, si = torch.sort(probs_bv, descending=True, dim=-1)
        cum = torch.cumsum(sp, dim=-1)
        sp = sp.masked_fill((cum - sp) > top_p, 0.0)
        sp = sp / sp.sum(dim=-1, keepdim=True)
        idx = torch.multinomial(sp, 1)
        return si.gather(-1, idx).squeeze(-1)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    active_orig_idx = list(range(B_orig))
    gen_ids: List[List[int]] = [[] for _ in range(B_orig)]
    is_trunc_flag = [True] * B_orig
    partial_path = Path("/weights") / f"aime26_{dst_name}_partial.json"

    def save_partial(step_done: int, elapsed: float):
        details = []
        correct = 0
        done_n = 0
        for b, (_, gold) in enumerate(probs):
            if b in active_orig_idx:
                continue
            done_n += 1
            txt = tok.decode(gen_ids[b], skip_special_tokens=True)
            pred = _extract_boxed_int(txt)
            ok = (pred == gold)
            correct += int(ok)
            details.append({"idx": b, "gold": gold, "pred": pred, "ok": bool(ok), "truncated": bool(is_trunc_flag[b]), "completion_tokens": len(gen_ids[b])})
        partial_path.write_text(json.dumps({
            "step": step_done, "done": done_n, "total": B_orig,
            "correct_done": correct, "elapsed_s": round(elapsed, 1),
            "details_done": details,
        }, indent=2))
        vol.commit()

    t_gen = time.perf_counter()
    t_mark = t_gen
    last_mark_step = 0
    total_active_toks = 0

    with torch.inference_mode():
        logits = engine.prefill(input_ids, pos_ids)
        next_pos = torch.tensor(lens, dtype=torch.long, device="cuda").unsqueeze(1)

        for step in range(max_tokens):
            nxt = sample_batch(logits)
            nxt_cpu = nxt.tolist()
            keep_local = []
            newly_finished = False
            for loc_i, orig_b in enumerate(active_orig_idx):
                tid = int(nxt_cpu[loc_i])
                gen_ids[orig_b].append(tid)
                total_active_toks += 1
                if eos is not None and tid == eos:
                    is_trunc_flag[orig_b] = False
                    newly_finished = True
                else:
                    keep_local.append(loc_i)

            if newly_finished:
                if not keep_local:
                    print(f"All {B_orig} sequences hit EOS at step {step + 1}!", flush=True)
                    break
                keep_t = torch.tensor(keep_local, device="cuda", dtype=torch.long)
                engine.compact_batch(keep_t)
                next_pos = next_pos.index_select(0, keep_t)
                nxt = nxt.index_select(0, keep_t)
                active_orig_idx = [active_orig_idx[i] for i in keep_local]

            if (step + 1) % 256 == 0 or step == 0 or newly_finished or (step + 1) == 64:
                now = time.perf_counter()
                dt = now - t_gen
                n_act = len(active_orig_idx)
                peak = torch.cuda.max_memory_allocated() / 2**30
                kv_gib = engine.kv_memory_bytes() / 2**30
                if (step + 1) > last_mark_step and (now - t_mark) > 0:
                    step_ms = 1000.0 * (now - t_mark) / (step + 1 - last_mark_step)
                    proj_min = ((max_tokens - step - 1) * step_ms / 1000.0 + dt) / 60.0
                else:
                    step_ms = 0.0
                    proj_min = 0.0
                print(
                    f"  step {step+1:5d}/{max_tokens} | act={n_act:2d}/{B_orig} | "
                    f"gbucket={engine.glob_cap:5d} | tok={total_active_toks:7d} ({total_active_toks/max(1e-3,dt):6.0f} agg tok/s) | "
                    f"{step_ms:5.2f} ms/step proj={proj_min:4.1f}m | kv={kv_gib:.1f}G peak={peak:.1f}G ({dt:.1f}s)",
                    flush=True,
                )
                if abort_proj_min > 0 and (step + 1) == 256 and proj_min > abort_proj_min:
                    raise RuntimeError(
                        f"AUTO-ABORT at step 256: {step_ms:.2f} ms/step -> proj {proj_min:.1f}m > {abort_proj_min:.1f}m cap!"
                    )
                if (step + 1) % 2048 == 0 or newly_finished:
                    save_partial(step + 1, dt)
                if (step + 1) % 256 == 0 or (step + 1) == 64:
                    t_mark = now
                    last_mark_step = step + 1

            logits = engine.decode_step(nxt, next_pos)
            next_pos = next_pos + 1

    elapsed_gen = time.perf_counter() - t_gen
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    details = []
    correct = 0
    trunc = 0
    for b, (q, gold) in enumerate(probs):
        txt = tok.decode(gen_ids[b], skip_special_tokens=True)
        pred = _extract_boxed_int(txt)
        ok = (pred == gold)
        is_trunc = bool(is_trunc_flag[b] and len(gen_ids[b]) >= max_tokens)
        correct += int(ok)
        trunc += int(is_trunc)
        details.append({
            "idx": b,
            "gold": gold,
            "pred": pred,
            "ok": bool(ok),
            "truncated": is_trunc,
            "completion_tokens": len(gen_ids[b]),
            "tail": txt[-200:],
        })
        print(f"  [{b+1:2d}/{B_orig}] pred={pred} gold={gold} ok={ok} trunc={is_trunc} tok={len(gen_ids[b])}", flush=True)

    res = {
        "model": f"a100_muon_{dst_name}",
        "dataset": dataset_name,
        "split": split,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "gpu": torch.cuda.get_device_name(0),
        "correct": correct,
        "total": B_orig,
        "acc": correct / B_orig,
        "truncated": trunc,
        "total_completion_tokens": total_active_toks,
        "gen_elapsed_s": round(elapsed_gen, 1),
        "total_elapsed_s": round(time.perf_counter() - t_start, 1),
        "agg_tok_s": round(total_active_toks / max(1e-3, elapsed_gen), 1),
        "peak_vram_gib": round(peak_gib, 2),
        "details": details,
    }
    (Path("/weights") / f"aime26_{dst_name}_final.json").write_text(json.dumps(res, indent=2))
    vol.commit()
    print(
        f"=== AIME 2026 DONE: {correct}/{B_orig} ({100*correct/B_orig:.1f}%) | trunc={trunc} | "
        f"{total_active_toks:,} tok in {elapsed_gen:.1f}s ({res['agg_tok_s']:.1f} agg tok/s) | "
        f"peak={peak_gib:.1f} GiB ===",
        flush=True,
    )
    return res


@app.local_entrypoint()
def main(
    dst_name: str = "step_0001900",
    out: str = "results/a100_step1900_aime2026.json",
    max_tokens: int = 24576,
    limit: int = 0,
    abort_proj_min: float = 12.5,
):
    res = run_aime26.remote(
        dst_name=dst_name, max_tokens=max_tokens, limit=limit, abort_proj_min=abort_proj_min
    )
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved: {out_p} -> {res['correct']}/{res['total']} ({100*res['acc']:.1f}%), trunc={res['truncated']}, {res['gen_elapsed_s']}s, {res['agg_tok_s']} agg tok/s")
