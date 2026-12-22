# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "torch>=2.6",
#     "transformers>=5.0",
#     "datasets>=3.0",
#     "safetensors>=0.4",
#     "accelerate>=1.0",
#     "sentencepiece",
#     "protobuf",
#     "huggingface_hub>=0.26",
# ]
# ///

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md(
        """
        # Nanbeige4.3-3B-SWA · Fast Eval on Molab (GPQA-Diamond & AIME 2026)

        Self-contained **CUDAGraph + fixed-bucket `CUDNN_ATTENTION` + zero-copy ring buffer** evaluator.
        Works identically for:
        - **Hybrid KV students** (`alfiwillianz/KVLoop` → `eval_step1900`, `10G_loopshare_8KV_250M/final_model`, etc.)
        - **Stock all-global teacher** (`Nanbeige/Nanbeige4.3-3B`)

        Defaults match the official `Nanbeige4.3-3B` README (`enable_thinking=True`, `temp=0.6`, `top_p=0.95`, `top_k=20`).
        Nothing downloads or runs until you click **Run Evaluation**.
        """
    )
    return


@app.cell
def _(mo):
    import os
    hf_token_in = mo.ui.text(
        label="HF Token (needed for private KVLoop & gated Idavidrein/gpqa)",
        kind="password",
        value=os.environ.get("HF_TOKEN", ""),
        full_width=True,
    )
    model_preset = mo.ui.dropdown(
        options={
            "student: eval_step1900 (alfiwillianz/KVLoop)": ("alfiwillianz/KVLoop", "eval_step1900"),
            "student: final 250M (alfiwillianz/KVLoop)": ("alfiwillianz/KVLoop", "10G_loopshare_8KV_250M/final_model"),
            "teacher: stock Nanbeige4.3-3B (all-global)": ("Nanbeige/Nanbeige4.3-3B", ""),
        },
        value="student: eval_step1900 (alfiwillianz/KVLoop)",
        label="Model",
    )
    bench_in = mo.ui.dropdown(
        options={
            "GPQA-Diamond (official Idavidrein/gpqa, 198)": "gpqa",
            "AIME 2026 (MathArena/aime_2026, 30)": "aime26",
        },
        value="GPQA-Diamond (official Idavidrein/gpqa, 198)",
        label="Benchmark",
    )
    thinking_in = mo.ui.checkbox(value=True, label="enable_thinking")
    max_tokens_in = mo.ui.number(start=256, stop=131072, step=1024, value=16384, label="max_new_tokens")
    batch_size_in = mo.ui.number(start=1, stop=198, step=1, value=32, label="batch_size (32-48 on 96GB)")
    temp_in = mo.ui.number(start=0.0, stop=1.5, step=0.05, value=0.6, label="temperature")
    top_p_in = mo.ui.number(start=0.1, stop=1.0, step=0.01, value=0.95, label="top_p")
    top_k_in = mo.ui.number(start=0, stop=200, step=1, value=20, label="top_k (0=off)")
    seed_in = mo.ui.number(start=0, stop=9999999, step=1, value=202601, label="seed")
    limit_in = mo.ui.number(start=0, stop=198, step=1, value=0, label="limit (0=all)")
    out_name_in = mo.ui.text(value="molab_eval_results.json", label="Output JSON filename")
    run_btn = mo.ui.run_button(label="Run Evaluation")

    ui_panel = mo.vstack([
        hf_token_in,
        mo.hstack([model_preset, bench_in], justify="start", gap=1.5),
        mo.hstack([thinking_in, max_tokens_in, batch_size_in, limit_in], justify="start", gap=1.5),
        mo.hstack([temp_in, top_p_in, top_k_in, seed_in, out_name_in], justify="start", gap=1.5),
        run_btn,
    ])
    ui_panel
    return (
        batch_size_in,
        bench_in,
        hf_token_in,
        limit_in,
        max_tokens_in,
        model_preset,
        out_name_in,
        run_btn,
        seed_in,
        temp_in,
        thinking_in,
        top_k_in,
        top_p_in,
    )


@app.cell
def _():
    import json
    import random
    import re
    import shutil
    import time
    from pathlib import Path
    from typing import Dict, List, Optional, Tuple

    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def apply_rotary_pos_emb(q, k, cos, sin):
        def _rot(x):
            x1 = x[..., : x.shape[-1] // 2]
            x2 = x[..., x.shape[-1] // 2 :]
            return torch.cat((-x2, x1), dim=-1)

        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        return (q * cos) + (_rot(q) * sin), (k * cos) + (_rot(k) * sin)

    def extract_boxed_int(text: str) -> Optional[int]:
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

    def extract_choice(text: str) -> Optional[str]:
        if "</think>" in text:
            text = text.split("</think>")[-1]
        boxes = re.findall(r"\\boxed\{\s*([A-D])\s*\}", text)
        if boxes:
            return boxes[-1]
        m = re.findall(
            r"(?:answer(?:\s+is)?\s*[:\-]?\s*\**\(?|\b)([A-D])(?:\)?\**)\s*$",
            text.strip(),
            re.I,
        )
        if m:
            return m[-1].upper()
        m = re.findall(r"\b([A-D])\b", text)
        return m[-1].upper() if m else None

    def has_rep_loop(tail: str) -> bool:
        return any(tail.count(tail[i : i + 20]) >= 3 for i in range(0, max(0, len(tail) - 20), 4))

    def sample_batch(logits_bv: torch.Tensor, temperature: float, top_p: float, top_k: int) -> torch.Tensor:
        if temperature <= 0.0:
            return logits_bv.argmax(dim=-1)
        lg = logits_bv.float() / temperature
        if top_k > 0:
            kv = torch.topk(lg, min(top_k, lg.shape[-1]), dim=-1).values[:, -1:]
            lg = lg.masked_fill(lg < kv, float("-inf"))
        probs_bv = torch.softmax(lg, dim=-1)
        sp, si = torch.sort(probs_bv, descending=True, dim=-1)
        cum = torch.cumsum(sp, dim=-1)
        sp = sp.masked_fill((cum - sp) > top_p, 0.0)
        sp = sp / sp.sum(dim=-1, keepdim=True)
        idx = torch.multinomial(sp, 1)
        return si.gather(-1, idx).squeeze(-1)

    class RingBucketGraphEngine:
        """Exact hybrid-or-all-global decode engine with ring sliding buffers,
        +2048 global buckets, explicit CUDNN_ATTENTION, active-batch compaction,
        and CUDA Graph capture over all 44 logical layers + lm_head."""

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

            raw_shared = getattr(cfg, "shared_kv_from", None)
            raw_pat = getattr(cfg, "sliding_window_pattern", None)
            self.shared = list(raw_shared) if raw_shared is not None else [None] * self.n_slots
            self.is_slide = list(raw_pat) if raw_pat is not None else [False] * self.n_slots
            self.has_sliding = any(self.is_slide)
            self.sources = {s for s in self.shared if s is not None}

            self.real_window = int(getattr(cfg, "sliding_window", None) or 4096)
            self.real_sink = int(getattr(cfg, "sliding_window_sink_tokens", None) or 0)
            self.recent_len = max(1, self.real_window - self.real_sink)
            self.max_pad = max(pad_lens) if pad_lens else 0
            self.keep_sink = self.real_sink + self.max_pad
            if self.has_sliding:
                raw_slide_cap = max(self.keep_sink + self.recent_len, max_len)
                self.slide_cap = ((raw_slide_cap + 63) // 64) * 64
            else:
                self.slide_cap = 64

            self.glob_bucket_step = int(glob_bucket_step)
            self.glob_cap = self._round_glob_cap(max_len + 256)
            self.pad_col = torch.tensor(pad_lens, device=device, dtype=torch.long).view(self.B, 1)

            self.k_buf: List[Optional[torch.Tensor]] = [None] * self.n_slots
            self.v_buf: List[Optional[torch.Tensor]] = [None] * self.n_slots
            for s in range(self.n_slots):
                if self.shared[s] is not None:
                    continue
                cap = self.slide_cap if self.is_slide[s] else self.glob_cap
                self.k_buf[s] = torch.zeros((self.B, self.Hkv, cap, self.D), dtype=self.dtype, device=device)
                self.v_buf[s] = torch.zeros((self.B, self.Hkv, cap, self.D), dtype=self.dtype, device=device)

            self.pos_slide = torch.full((self.slide_cap,), -1, dtype=torch.long, device=device)
            self.pos_glob = torch.full((self.glob_cap,), -1, dtype=torch.long, device=device)
            self.mask_slide = torch.zeros((self.B, 1, 1, self.slide_cap), dtype=torch.bool, device=device)
            self.mask_glob = torch.zeros((self.B, 1, 1, self.glob_cap), dtype=torch.bool, device=device)
            self.mask_glob_as_slide = torch.zeros((self.B, 1, 1, self.glob_cap), dtype=torch.bool, device=device)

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
            return sum(2 * k.numel() * k.element_size() for k in self.k_buf if k is not None)

        def _invalidate_graph(self):
            self._graph = None
            self._static_inp = None
            self._static_pos = None
            self._static_qpos = None
            self._static_widx_g = None
            self._static_widx_s = None
            self._static_logits = None

        def _grow_glob_if_needed(self, next_write_pos: int):
            if next_write_pos < self.glob_cap:
                return
            new_cap = self._round_glob_cap(next_write_pos + 1)
            old_cap = self.glob_cap
            for s in range(self.n_slots):
                if self.k_buf[s] is None or self.is_slide[s]:
                    continue
                nk = torch.zeros((self.B, self.Hkv, new_cap, self.D), dtype=self.dtype, device=self.device)
                nv = torch.zeros((self.B, self.Hkv, new_cap, self.D), dtype=self.dtype, device=self.device)
                nk[:, :, :old_cap, :].copy_(self.k_buf[s])
                nv[:, :, :old_cap, :].copy_(self.v_buf[s])
                self.k_buf[s] = nk
                self.v_buf[s] = nv
            npg = torch.full((new_cap,), -1, dtype=torch.long, device=self.device)
            npg[:old_cap].copy_(self.pos_glob)
            self.pos_glob = npg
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
            q_len = int(input_ids.shape[1])
            self._cur_write_pos = q_len
            q_pos = torch.arange(q_len, device=self.device, dtype=torch.long)
            if self.has_sliding:
                self.pos_slide[:q_len].copy_(q_pos)
            self.pos_glob[:q_len].copy_(q_pos)

            pad_4d = self.pad_col.view(self.B, 1, 1, 1)
            qp = q_pos.view(1, 1, q_len, 1)
            kp = q_pos.view(1, 1, 1, q_len)
            valid_k = kp >= pad_4d
            base_mask = (kp <= qp) & valid_k
            self_diag = (~(qp >= pad_4d)) & (kp == qp)
            mask_glob_pf = base_mask | self_diag
            in_win = (kp > (qp - self.recent_len)) | ((kp >= pad_4d) & (kp < (pad_4d + self.real_sink)))
            mask_slide_pf = (base_mask & in_win) | self_diag

            with torch.inference_mode():
                h = self.inner.embed_tokens(input_ids)
                shared_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
                for loop_idx in range(self.num_loops):
                    for p_idx, dl in enumerate(self.layers):
                        slot = loop_idx * self.num_phys + p_idx
                        nh = dl.input_layernorm(h)
                        sa = dl.self_attn
                        q = sa.q_proj(nh).view(self.B, q_len, sa.num_heads, self.D).transpose(1, 2)
                        cos, sin = sa.rotary_emb(q, pos_ids)
                        src = self.shared[slot]
                        if src is not None:
                            q_rot = apply_rotary_pos_emb(q, q[:, :1, :, :], cos, sin)[0]
                            ka, va = shared_kv[src]
                        else:
                            k = sa.k_proj(nh).view(self.B, q_len, self.Hkv, self.D).transpose(1, 2)
                            v = sa.v_proj(nh).view(self.B, q_len, self.Hkv, self.D).transpose(1, 2)
                            q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
                            self.k_buf[slot][:, :, :q_len, :].copy_(k_rot)
                            self.v_buf[slot][:, :, :q_len, :].copy_(v)
                            ka = self.k_buf[slot][:, :, :q_len, :]
                            va = self.v_buf[slot][:, :, :q_len, :]
                            if slot in self.sources:
                                shared_kv[slot] = (ka, va)
                        kv_slot = src if src is not None else slot
                        m = mask_slide_pf if (self.is_slide[kv_slot] or self.is_slide[slot]) else mask_glob_pf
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
                return self.model.lm_head(h[:, -1:, :]).squeeze(1)

        def _run_decode_body(self, inp_t, pos_t, qpos_t, widx_g_t, widx_s_t):
            self.pos_glob.index_copy_(0, widx_g_t, qpos_t)
            pad_c = self.pad_col
            pg = self.pos_glob.view(1, -1)
            self.mask_glob.copy_((pg >= pad_c).view(self.B, 1, 1, -1))
            if self.has_sliding:
                self.pos_slide.index_copy_(0, widx_s_t, qpos_t)
                ps = self.pos_slide.view(1, -1)
                mgs = (pg >= pad_c) & ((pg < (pad_c + self.real_sink)) | (pg > (qpos_t - self.recent_len)))
                self.mask_glob_as_slide.copy_(mgs.view(self.B, 1, 1, -1))
                ms = (ps >= pad_c) & ((ps < (pad_c + self.real_sink)) | (ps > (qpos_t - self.recent_len)))
                self.mask_slide.copy_(ms.view(self.B, 1, 1, -1))

            h = self.inner.embed_tokens(inp_t)
            shared_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            for loop_idx in range(self.num_loops):
                for p_idx, dl in enumerate(self.layers):
                    slot = loop_idx * self.num_phys + p_idx
                    nh = dl.input_layernorm(h)
                    sa = dl.self_attn
                    q = sa.q_proj(nh).view(self.B, 1, sa.num_heads, self.D).transpose(1, 2)
                    cos, sin = sa.rotary_emb(q, pos_t)
                    src = self.shared[slot]
                    if src is not None:
                        q_rot = apply_rotary_pos_emb(q, q, cos, sin)[0]
                        ka, va = shared_kv[src]
                    else:
                        k = sa.k_proj(nh).view(self.B, 1, self.Hkv, self.D).transpose(1, 2)
                        v = sa.v_proj(nh).view(self.B, 1, self.Hkv, self.D).transpose(1, 2)
                        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
                        widx = widx_s_t if self.is_slide[slot] else widx_g_t
                        self.k_buf[slot].index_copy_(2, widx, k_rot)
                        self.v_buf[slot].index_copy_(2, widx, v)
                        ka, va = self.k_buf[slot], self.v_buf[slot]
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
            if not self.has_sliding:
                return 0
            if write_pos < self.keep_sink:
                return write_pos
            return self.keep_sink + ((write_pos - self.keep_sink) % self.recent_len)

        def decode_step(self, nxt_ids, next_pos):
            write_pos = self._cur_write_pos
            self._grow_glob_if_needed(write_pos)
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

    return (
        Path,
        RingBucketGraphEngine,
        extract_boxed_int,
        extract_choice,
        has_rep_loop,
        json,
        random,
        sample_batch,
        shutil,
        time,
        torch,
    )


@app.cell
def _(
    Path,
    RingBucketGraphEngine,
    batch_size_in,
    bench_in,
    extract_boxed_int,
    extract_choice,
    has_rep_loop,
    hf_token_in,
    json,
    limit_in,
    max_tokens_in,
    mo,
    model_preset,
    out_name_in,
    random,
    run_btn,
    sample_batch,
    seed_in,
    shutil,
    temp_in,
    thinking_in,
    time,
    top_k_in,
    top_p_in,
    torch,
):
    mo.stop(not run_btn.value, mo.md("_Configure options above and click **Run Evaluation**._"))

    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file as st_load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    _tok_str = hf_token_in.value.strip() or None
    _repo_id, _subdir = model_preset.value
    _bench = bench_in.value
    _thinking = bool(thinking_in.value)
    _max_tokens = int(max_tokens_in.value)
    _bs = int(batch_size_in.value)
    _temp = float(temp_in.value)
    _top_p = float(top_p_in.value)
    _top_k = int(top_k_in.value)
    _seed = int(seed_in.value)
    _limit = int(limit_in.value)
    _out_path = Path(out_name_in.value)

    print(f"GPU: {torch.cuda.get_device_name(0)} | {_repo_id} / {_subdir or 'root'}", flush=True)
    if _subdir:
        _dl_root = Path("/tmp/molab_model_dl")
        if _dl_root.exists():
            shutil.rmtree(_dl_root)
        snapshot_download(
            repo_id=_repo_id,
            allow_patterns=[f"{_subdir}/*"],
            local_dir=str(_dl_root),
            token=_tok_str,
        )
        _ckpt = _dl_root / _subdir
        cfg = AutoConfig.from_pretrained(_ckpt, trust_remote_code=True)
        tok = AutoTokenizer.from_pretrained(_ckpt, use_fast=False, trust_remote_code=True)
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
        _sd = st_load_file(str(_ckpt / "model.safetensors"))
        model.load_state_dict(_sd, strict=True)
        del _sd
        model = model.to(device="cuda", dtype=torch.bfloat16).eval()
    else:
        cfg = AutoConfig.from_pretrained(_repo_id, trust_remote_code=True, token=_tok_str)
        tok = AutoTokenizer.from_pretrained(_repo_id, use_fast=False, trust_remote_code=True, token=_tok_str)
        model = AutoModelForCausalLM.from_pretrained(
            _repo_id, dtype=torch.bfloat16, trust_remote_code=True, token=_tok_str
        ).to("cuda").eval()

    # Load benchmark
    if _bench == "gpqa":
        _ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train", token=_tok_str)
        _letters = ["A", "B", "C", "D"]
        _rows = []
        for _i, _r in enumerate(_ds):
            _choices = [
                ("correct", str(_r["Correct Answer"]).strip()),
                ("wrong", str(_r["Incorrect Answer 1"]).strip()),
                ("wrong", str(_r["Incorrect Answer 2"]).strip()),
                ("wrong", str(_r["Incorrect Answer 3"]).strip()),
            ]
            random.Random(_seed + _i).shuffle(_choices)
            _gi = next(j for j, (k, _) in enumerate(_choices) if k == "correct")
            _q = str(_r["Question"]).strip() + "\n\n" + "\n".join(
                f"{_letters[j]}. {t}" for j, (_, t) in enumerate(_choices)
            )
            _suf = (
                "\n\nSolve carefully and put your final choice letter (A, B, C, or D) inside \\boxed{}."
                if _thinking
                else "\n\nRespond with only the final choice letter (A, B, C, or D) inside \\boxed{}."
            )
            _rows.append((_i, _q + _suf, _letters[_gi]))
    else:
        _ds = load_dataset("MathArena/aime_2026", split="train", token=_tok_str)
        _rows = [
            (_i, _r["problem"] + "\n\nSolve carefully and put your final integer answer inside \\boxed{}.", int(str(_r["answer"]).strip()))
            for _i, _r in enumerate(_ds)
        ]

    if _limit > 0:
        _rows = _rows[:_limit]

    _prompt_ids = {}
    for _idx, _q, _ in _rows:
        _ids = tok.apply_chat_template(
            [{"role": "user", "content": _q}],
            add_generation_prompt=True,
            enable_thinking=_thinking,
            tokenize=True,
        )
        if hasattr(_ids, "input_ids"):
            _ids = _ids.input_ids
        elif isinstance(_ids, dict):
            _ids = _ids["input_ids"]
        if len(_ids) > 0 and isinstance(_ids[0], list):
            _ids = _ids[0]
        _prompt_ids[_idx] = [int(x) for x in _ids]

    # Sort by prompt length so batch left-padding stays tiny
    _rows_sorted = sorted(_rows, key=lambda r: len(_prompt_ids[r[0]]))
    _eos = tok.eos_token_id
    _pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    _details = []
    _correct = 0
    _trunc = 0
    _rep_loops = 0
    _tot_toks = 0
    _t0 = time.perf_counter()

    torch.manual_seed(_seed)
    torch.cuda.manual_seed_all(_seed)

    for _start in range(0, len(_rows_sorted), _bs):
        _chunk = _rows_sorted[_start : _start + _bs]
        _B_orig = len(_chunk)
        _lens = [len(_prompt_ids[r[0]]) for r in _chunk]
        _max_len = max(_lens)
        _pad_lens = [_max_len - l for l in _lens]

        torch.cuda.empty_cache()
        _eng = RingBucketGraphEngine(
            model, cfg, batch_size=_B_orig, max_len=_max_len,
            pad_lens=_pad_lens, max_new_tokens=_max_tokens,
            glob_bucket_step=2048, device="cuda",
        )
        _inp = torch.full((_B_orig, _max_len), _pad_id, dtype=torch.long, device="cuda")
        _pos = torch.zeros((_B_orig, _max_len), dtype=torch.long, device="cuda")
        for _b, (_idx, _, _) in enumerate(_chunk):
            _p = _pad_lens[_b]
            _seq = _prompt_ids[_idx]
            _inp[_b, _p:] = torch.tensor(_seq, dtype=torch.long, device="cuda")
            _pos[_b, _p:] = torch.arange(len(_seq), dtype=torch.long, device="cuda")

        _active = list(range(_B_orig))
        _gen_ids = [[] for _ in range(_B_orig)]
        _is_trunc = [True] * _B_orig
        _tb = time.perf_counter()
        _t_mark = _tb
        _last_m = 0

        with torch.inference_mode():
            _logits = _eng.prefill(_inp, _pos)
            _next_pos = torch.tensor(_lens, dtype=torch.long, device="cuda").unsqueeze(1)
            for _step in range(_max_tokens):
                _nxt = sample_batch(_logits, _temp, _top_p, _top_k)
                _nxt_cpu = _nxt.tolist()
                _keep = []
                _newly_done = False
                for _li, _ob in enumerate(_active):
                    _tid = int(_nxt_cpu[_li])
                    _gen_ids[_ob].append(_tid)
                    _tot_toks += 1
                    if _eos is not None and _tid == _eos:
                        _is_trunc[_ob] = False
                        _newly_done = True
                    else:
                        _keep.append(_li)
                if _newly_done:
                    if not _keep:
                        break
                    _kt = torch.tensor(_keep, device="cuda", dtype=torch.long)
                    _eng.compact_batch(_kt)
                    _next_pos = _next_pos.index_select(0, _kt)
                    _nxt = _nxt.index_select(0, _kt)
                    _active = [_active[i] for i in _keep]
                if (_step + 1) == 64 or (_step + 1) % 1024 == 0:
                    _now = time.perf_counter()
                    _ms = 1000.0 * (_now - _t_mark) / max(1, (_step + 1 - _last_m))
                    print(
                        f"  batch {_start//_bs + 1} step {_step+1:5d}/{_max_tokens} | "
                        f"act={len(_active):2d}/{_B_orig} | gb={_eng.glob_cap:5d} | "
                        f"{_ms:5.1f} ms/step | peak={torch.cuda.max_memory_allocated()/2**30:.1f}G",
                        flush=True,
                    )
                    _t_mark = _now
                    _last_m = _step + 1
                _logits = _eng.decode_step(_nxt, _next_pos)
                _next_pos = _next_pos + 1

        del _eng
        for _b, (_idx, _, _gold) in enumerate(_chunk):
            _txt = tok.decode(_gen_ids[_b], skip_special_tokens=True)
            _pred = extract_choice(_txt) if _bench == "gpqa" else extract_boxed_int(_txt)
            _ok = (_pred == _gold)
            _tr = bool(_is_trunc[_b] and len(_gen_ids[_b]) >= _max_tokens)
            _rl = bool(_tr and has_rep_loop(_txt[-200:]))
            _correct += int(_ok)
            _trunc += int(_tr)
            _rep_loops += int(_rl)
            _details.append({
                "idx": _idx, "gold": _gold, "pred": _pred, "ok": bool(_ok),
                "truncated": _tr, "rep_loop": _rl,
                "completion_tokens": len(_gen_ids[_b]),
                "tail": _txt[-240:],
            })

        _done_n = len(_details)
        _dt = time.perf_counter() - _t0
        results_obj = {
            "model": f"{_repo_id}/{_subdir}" if _subdir else _repo_id,
            "benchmark": _bench,
            "enable_thinking": _thinking,
            "max_tokens": _max_tokens,
            "batch_size": _bs,
            "temperature": _temp,
            "top_p": _top_p,
            "top_k": _top_k,
            "seed": _seed,
            "gpu": torch.cuda.get_device_name(0),
            "done": _done_n,
            "total": len(_rows_sorted),
            "correct": _correct,
            "acc": _correct / _done_n,
            "truncated": _trunc,
            "rep_loops": _rep_loops,
            "total_completion_tokens": _tot_toks,
            "elapsed_s": round(_dt, 1),
            "agg_tok_s": round(_tot_toks / max(1e-3, _dt), 1),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "details": sorted(_details, key=lambda x: x["idx"]),
        }
        _out_path.write_text(json.dumps(results_obj, indent=2))
        print(
            f"  [PROGRESS {_done_n}/{len(_rows_sorted)}] acc={_correct}/{_done_n} ({100*_correct/_done_n:.1f}%) | "
            f"trunc={_trunc} (rep_loops={_rep_loops}) | {_tot_toks/max(1e-3,_dt):.0f} agg tok/s | {_dt/60:.1f}m",
            flush=True,
        )

    _fin = [x for x in results_obj["details"] if not x["truncated"]]
    _fin_ok = sum(x["ok"] for x in _fin)
    _summary_md = mo.md(
        f"""
        ### Done — `{results_obj['model']}` on `{_bench}`
        - **Overall:** **`{results_obj['correct']} / {results_obj['total']} ({100*results_obj['acc']:.1f}%)`**
        - **Finished-only:** **`{_fin_ok} / {len(_fin)} ({100*_fin_ok/max(1,len(_fin)):.1f}%)`**
        - **Truncated:** **`{results_obj['truncated']}`** (`rep_loops={results_obj['rep_loops']}`)
        - **Throughput:** `{results_obj['total_completion_tokens']:,}` tok in `{results_obj['elapsed_s']}s` (`{results_obj['agg_tok_s']}` agg tok/s), peak VRAM `{results_obj['peak_vram_gib']} GiB`
        - Saved to `{_out_path}`
        """
    )
    mo.vstack([
        _summary_md,
        mo.download(data=_out_path.read_bytes(), filename=_out_path.name, mimetype="application/json", label=f"Download {_out_path.name}"),
    ])
    return (results_obj,)


if __name__ == "__main__":
    app.run()
