#!/usr/bin/env python3
"""OpenAI-compatible HTTP/SSE server for hybrid-KV Nanbeige4.3-3B-SWA.

Wraps SingleAllocGraphEngine (bf16, CUDAGraph + fixed-bucket CUDNN_ATTENTION +
zero-copy ring buffer) so shimad / shimaruns / coding agents (OpenCode, Cline,
Claude Code via proxy, etc.) can run the latest trained checkpoint directly on
RTX 5060 Ti 16 GB with full <think> + XML/JSON tool calling support.

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions  (stream: true SSE and stream: false)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_aime_local import SingleAllocGraphEngine, _apply_rotary_pos_emb


def _coerce_param_value(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return ""
    if s in ("true", "false", "null") or (s[0] in "{[\"" and s[-1] in "}]\""):
        try:
            return json.loads(s)
        except Exception:
            return s
    try:
        if "." in s or "e" in s.lower():
            return float(s)
        return int(s)
    except ValueError:
        return s


def _parse_tool_calls(text: str) -> Tuple[str, List[dict]]:
    """Parse Nanbeige XML <tool_call><function=...>...</function></tool_call>
    (with JSON fallback) into OpenAI tool_calls format."""
    calls: List[dict] = []
    tc_pat = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
    fn_pat = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.S)
    pm_pat = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)

    for m in tc_pat.finditer(text):
        body = m.group(1).strip()
        fm = fn_pat.search(body)
        if fm:
            fname = fm.group(1).strip()
            args: Dict[str, Any] = {}
            for pm in pm_pat.finditer(fm.group(2)):
                args[pm.group(1).strip()] = _coerce_param_value(pm.group(2))
            calls.append({
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": fname, "arguments": json.dumps(args, ensure_ascii=False)},
            })
            continue
        # Fallback JSON format
        try:
            obj = json.loads(body)
            if isinstance(obj, dict) and "name" in obj:
                a = obj.get("arguments", obj.get("parameters", {}))
                if not isinstance(a, str):
                    a = json.dumps(a, ensure_ascii=False)
                calls.append({
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": str(obj["name"]), "arguments": a},
                })
        except Exception:
            pass

    cleaned = tc_pat.sub("", text).strip()
    return cleaned, calls


def _split_think(text: str) -> Tuple[str, str]:
    if "</think>" in text:
        parts = text.split("</think>", 1)
        think = parts[0].replace("<think>", "").strip()
        rest = parts[1].strip()
        return think, rest
    if text.startswith("<think>"):
        return text[len("<think>"):].strip(), ""
    return "", text


def _sample_one(logits_1v: torch.Tensor, temperature: float, top_p: float, top_k: int) -> int:
    if temperature <= 0.0:
        return int(logits_1v.argmax(dim=-1).item())
    lg = logits_1v.float() / temperature
    if top_k > 0:
        kv = torch.topk(lg, min(top_k, lg.shape[-1]), dim=-1).values[:, -1:]
        lg = lg.masked_fill(lg < kv, float("-inf"))
    probs = torch.softmax(lg, dim=-1)
    sp, si = torch.sort(probs, descending=True, dim=-1)
    cum = torch.cumsum(sp, dim=-1)
    sp = sp.masked_fill((cum - sp) > top_p, 0.0)
    sp = sp / sp.sum(dim=-1, keepdim=True)
    idx = torch.multinomial(sp, 1)
    return int(si.gather(-1, idx).item())


class NanbeigeSWARunner:
    """Thread-safe B=1 runner over SingleAllocGraphEngine with chunked prefill."""

    def __init__(self, model_dir: str, alias: str, max_ctx: int = 65536, prefill_chunk: int = 1024):
        from safetensors.torch import load_file as st_load_file
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.model_dir = Path(model_dir).resolve()
        self.alias = alias
        self.max_ctx = int(max_ctx)
        self.prefill_chunk = int(prefill_chunk)
        self.lock = threading.Lock()

        print(f"[swa-srv] loading {self.model_dir} (max_ctx={self.max_ctx})...", flush=True)
        t0 = time.perf_counter()
        self.cfg = AutoConfig.from_pretrained(self.model_dir, trust_remote_code=True)
        self.tok = AutoTokenizer.from_pretrained(self.model_dir, use_fast=False, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_config(self.cfg, trust_remote_code=True)
        sd = st_load_file(str(self.model_dir / "model.safetensors"))
        self.model.load_state_dict(sd, strict=True)
        del sd
        self.model = self.model.to(device="cuda", dtype=torch.bfloat16).eval()

        self.engine = SingleAllocGraphEngine(
            self.model, self.cfg,
            batch_size=1,
            max_global_cap=self.max_ctx + 64,
            max_pad=0,
            glob_bucket_step=2048,
            device="cuda",
        )
        self.eos_id = self.tok.eos_token_id
        self.im_end_id = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.stop_ids = {x for x in (self.eos_id, self.im_end_id) if isinstance(x, int) and x >= 0}
        print(
            f"[swa-srv] ready in {time.perf_counter()-t0:.1f}s | alias={self.alias} | "
            f"kv={self.engine.kv_allocated_bytes()/2**30:.2f}G | "
            f"vram={torch.cuda.memory_allocated()/2**30:.2f}G | stop_ids={sorted(self.stop_ids)}",
            flush=True,
        )

    def _prefill_long(self, seq: List[int]) -> torch.Tensor:
        """Exact chunked prefill supporting prompts longer than W=4096."""
        eng = self.engine
        q_total = len(seq)
        if q_total <= min(self.prefill_chunk, eng.slide_cap):
            inp = torch.tensor([seq], dtype=torch.long, device="cuda")
            pos = torch.arange(q_total, dtype=torch.long, device="cuda").unsqueeze(0)
            return eng.reset_and_prefill(inp, pos, [0])

        # Reset engine state cleanly
        eng.B = 1
        eng.pad_col = torch.zeros((1, 1), dtype=torch.long, device="cuda")
        eng.pos_slide_full.fill_(-1)
        eng.pos_glob_full.fill_(-1)
        eng.mask_slide_full.zero_()
        eng.mask_glob_full.zero_()
        eng.mask_glob_as_slide_full.zero_()
        eng.glob_cap = eng._round_glob_cap(q_total + 256)
        eng._cur_write_pos = 0
        eng._invalidate_graph()

        logits = None
        for s in range(0, q_total, self.prefill_chunk):
            e = min(q_total, s + self.prefill_chunk)
            c_len = e - s
            assert c_len <= eng.recent_len, f"prefill_chunk {c_len} > recent_len {eng.recent_len}"
            q_pos = torch.arange(s, e, device="cuda", dtype=torch.long)
            inp = torch.tensor([seq[s:e]], dtype=torch.long, device="cuda")
            pos_ids = q_pos.unsqueeze(0)

            w_glob = q_pos
            w_slide = torch.tensor([eng._slide_write_idx(t) for t in range(s, e)], device="cuda", dtype=torch.long)

            # Snapshot pre-write sliding positions BEFORE committing this chunk
            # (otherwise tokens at the end of the chunk overwrite tokens still
            # needed by queries at the start of the same chunk!).
            prev_slide_end = min(s, eng.slide_cap)
            ps_prev = eng.pos_slide_full[:prev_slide_end]
            pa_slide = torch.cat([ps_prev, q_pos], dim=0) if prev_slide_end > 0 else q_pos
            s_tot_len = int(pa_slide.shape[0])

            # Commit global positions now (no wrap -> never overwrites history)
            eng.pos_glob_full.index_copy_(0, w_glob, q_pos)
            pg = eng.pos_glob_full[:e].view(1, 1, 1, e)
            qp = q_pos.view(1, 1, c_len, 1)
            mask_glob_c = (pg >= 0) & (pg <= qp)
            mask_g2s_c = mask_glob_c & ((pg < eng.real_sink) | (pg > (qp - eng.recent_len)))

            ps_cat = pa_slide.view(1, 1, 1, s_tot_len)
            mask_slide_c = (ps_cat >= 0) & (ps_cat <= qp) & ((ps_cat < eng.real_sink) | (ps_cat > (qp - eng.recent_len)))

            pending_slide_writes: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
            with torch.inference_mode():
                h = eng.inner.embed_tokens(inp)
                shared_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
                for loop_idx in range(eng.num_loops):
                    for p_idx, dl in enumerate(eng.layers):
                        slot = loop_idx * eng.num_phys + p_idx
                        nh = dl.input_layernorm(h)
                        sa = dl.self_attn
                        q = sa.q_proj(nh).view(1, c_len, sa.num_heads, eng.D).transpose(1, 2)
                        cos, sin = sa.rotary_emb(q, pos_ids)
                        src = eng.shared[slot]
                        if src is not None:
                            q_rot = _apply_rotary_pos_emb(q, q[:, :1, :, :], cos, sin)[0]
                            ka, va = shared_kv[src]
                        else:
                            k = sa.k_proj(nh).view(1, c_len, eng.Hkv, eng.D).transpose(1, 2)
                            v = sa.v_proj(nh).view(1, c_len, eng.Hkv, eng.D).transpose(1, 2)
                            q_rot, k_rot = _apply_rotary_pos_emb(q, k, cos, sin)
                            if eng.is_slide[slot]:
                                # Read [old_ring, new_chunk] WITHOUT overwriting old_ring yet!
                                if prev_slide_end > 0:
                                    ka = torch.cat([eng.k_buf[slot][:1, :, :prev_slide_end, :], k_rot], dim=2)
                                    va = torch.cat([eng.v_buf[slot][:1, :, :prev_slide_end, :], v], dim=2)
                                else:
                                    ka, va = k_rot, v
                                pending_slide_writes.append((slot, k_rot, v))
                            else:
                                eng.k_buf[slot][:1].index_copy_(2, w_glob, k_rot)
                                eng.v_buf[slot][:1].index_copy_(2, w_glob, v)
                                ka = eng.k_buf[slot][:1, :, :e, :]
                                va = eng.v_buf[slot][:1, :, :e, :]
                            if slot in eng.sources:
                                shared_kv[slot] = (ka, va)
                        kv_slot = src if src is not None else slot
                        if eng.is_slide[kv_slot]:
                            m = mask_slide_c
                        elif eng.is_slide[slot]:
                            m = mask_g2s_c
                        else:
                            m = mask_glob_c
                        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                            ao = F.scaled_dot_product_attention(
                                q_rot, ka, va, attn_mask=m, is_causal=False, enable_gqa=True
                            )
                        ao = ao.transpose(1, 2).contiguous().view(1, c_len, sa.num_heads * eng.D)
                        h = h + sa.o_proj(ao)
                        h = h + dl.mlp(dl.post_attention_layernorm(h))
                    if not eng.skip_norm:
                        h = eng.inner.norm(h)
                if eng.skip_norm:
                    h = eng.inner.norm(h)
                # Commit all sliding ring-buffer writes AFTER both loops finish reading this chunk!
                for sl_w, kr_w, vv_w in pending_slide_writes:
                    eng.k_buf[sl_w][:1].index_copy_(2, w_slide, kr_w)
                    eng.v_buf[sl_w][:1].index_copy_(2, w_slide, vv_w)
                eng.pos_slide_full.index_copy_(0, w_slide, q_pos)
                if e == q_total:
                    logits = eng.model.lm_head(h[:, -1:, :]).squeeze(1)
            eng._cur_write_pos = e

        return logits  # type: ignore[return-value]

    def format_prompt(self, req: dict) -> Tuple[List[int], bool, bool]:
        msgs = req.get("messages", [])
        tools = req.get("tools") or None
        ctk = req.get("chat_template_kwargs") or {}
        enable_thinking = bool(ctk.get("enable_thinking", True))
        if req.get("reasoning_effort") == "none":
            enable_thinking = False
        preserve_thinking = bool(ctk.get("preserve_thinking", bool(tools)))

        # Ensure tool_calls arguments inside assistant history messages are dicts for Jinja template
        norm_msgs = []
        for m in msgs:
            mc = dict(m)
            if mc.get("tool_calls"):
                ntcs = []
                for tc in mc["tool_calls"]:
                    tcc = dict(tc)
                    fn = dict(tcc.get("function", {}))
                    a = fn.get("arguments")
                    if isinstance(a, str):
                        try:
                            fn["arguments"] = json.loads(a)
                        except Exception:
                            pass
                    tcc["function"] = fn
                    ntcs.append(tcc)
                mc["tool_calls"] = ntcs
            norm_msgs.append(mc)

        kwargs: Dict[str, Any] = dict(
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            tokenize=True,
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["preserve_thinking"] = preserve_thinking
        ids = self.tok.apply_chat_template(norm_msgs, **kwargs)
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        elif isinstance(ids, dict):
            ids = ids["input_ids"]
        if len(ids) > 0 and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids], bool(tools), enable_thinking

    def generate(self, prompt_ids: List[int], max_new: int, temperature: float, top_p: float, top_k: int, stop_strs: List[str]):
        """Yields incremental decoded text deltas, then returns stats via stop."""
        if len(prompt_ids) >= self.max_ctx - 16:
            raise ValueError(f"prompt ({len(prompt_ids)} tok) exceeds max_ctx ({self.max_ctx})")
        max_new = max(1, min(max_new, self.max_ctx - len(prompt_ids)))

        t0 = time.perf_counter()
        logits = self._prefill_long(prompt_ids)
        t_pp = time.perf_counter()
        pp_s = len(prompt_ids) / max(1e-6, t_pp - t0)

        gen_ids: List[int] = []
        last_text = ""
        next_pos = torch.tensor([[len(prompt_ids)]], device="cuda", dtype=torch.long)

        with torch.inference_mode():
            for step in range(max_new):
                tid = _sample_one(logits, temperature, top_p, top_k)
                if tid in self.stop_ids:
                    break
                gen_ids.append(tid)
                txt = self.tok.decode(gen_ids, skip_special_tokens=False)
                hit_stop = False
                for ss in stop_strs:
                    if ss and ss in txt:
                        txt = txt.split(ss, 1)[0]
                        hit_stop = True
                        break
                if len(txt) > len(last_text):
                    delta = txt[len(last_text):]
                    last_text = txt
                    yield delta
                if hit_stop:
                    break
                nxt_t = torch.tensor([tid], device="cuda", dtype=torch.long)
                logits = self.engine.decode_step(nxt_t, next_pos)
                next_pos = next_pos + 1

        dt_tg = max(1e-6, time.perf_counter() - t_pp)
        print(
            f"[swa-srv] pp={len(prompt_ids)} tok ({pp_s:.0f} t/s) | "
            f"tg={len(gen_ids)} tok ({len(gen_ids)/dt_tg:.1f} t/s)",
            flush=True,
        )


def make_handler(runner: NanbeigeSWARunner):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: Any):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/health", "/healthz"):
                return self._send_json(200, {"status": "ok", "model": runner.alias, "max_ctx": runner.max_ctx})
            if self.path == "/v1/models":
                return self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": runner.alias,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "shima-ai-labs",
                    }],
                })
            self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self._send_json(404, {"error": "not found"})
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as e:
                return self._send_json(400, {"error": f"invalid json: {e}"})

            try:
                prompt_ids, has_tools, started_in_think = runner.format_prompt(req)
            except Exception as e:
                return self._send_json(400, {"error": f"template error: {e}"})

            default_temp = 1.0 if has_tools else 0.6
            temp = float(req.get("temperature", default_temp))
            top_p = float(req.get("top_p", 0.95))
            top_k = int(req.get("top_k", 20))
            max_new = int(req.get("max_tokens") or req.get("max_completion_tokens") or 8192)
            stream = bool(req.get("stream", False))
            stop_raw = req.get("stop") or []
            stop_strs = [stop_raw] if isinstance(stop_raw, str) else list(stop_raw)
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            with runner.lock:
                if not stream:
                    try:
                        full = "".join(runner.generate(prompt_ids, max_new, temp, top_p, top_k, stop_strs))
                    except Exception as e:
                        return self._send_json(500, {"error": str(e)})
                    think, rest = _split_think(("<think>\n" + full) if started_in_think else full)
                    content, tool_calls = _parse_tool_calls(rest) if has_tools else (rest, [])
                    msg: Dict[str, Any] = {"role": "assistant", "content": content}
                    if think:
                        msg["reasoning_content"] = think
                    if tool_calls:
                        msg["tool_calls"] = tool_calls
                        msg["content"] = content or None
                    return self._send_json(200, {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": runner.alias,
                        "choices": [{
                            "index": 0,
                            "message": msg,
                            "finish_reason": "tool_calls" if tool_calls else "stop",
                        }],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": 0,
                            "total_tokens": len(prompt_ids),
                        },
                    })

                # SSE streaming
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def send_chunk(delta: dict, finish_reason: Optional[str] = None):
                    payload = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": runner.alias,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                    }
                    self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                try:
                    send_chunk({"role": "assistant"})
                    buf = ""
                    in_think = started_in_think
                    for d in runner.generate(prompt_ids, max_new, temp, top_p, top_k, stop_strs):
                        buf += d
                        if in_think:
                            if "</think>" in buf:
                                th, rest = buf.split("</think>", 1)
                                th_clean = th.replace("<think>", "")
                                if th_clean:
                                    send_chunk({"reasoning_content": th_clean})
                                in_think = False
                                buf = rest
                                if buf and not has_tools:
                                    send_chunk({"content": buf})
                                    buf = ""
                            else:
                                # Keep 10-char tail buffered so '</think>' is never split across chunks
                                safe_end = len(buf) - 10
                                if safe_end > 0:
                                    chunk = buf[:safe_end].replace("<think>", "")
                                    if chunk:
                                        send_chunk({"reasoning_content": chunk})
                                    buf = buf[safe_end:]
                        else:
                            if not has_tools:
                                send_chunk({"content": d})
                    if in_think and buf:
                        send_chunk({"reasoning_content": buf.replace("<think>", "")})
                        buf = ""
                    tool_calls = []
                    if has_tools and buf:
                        cleaned, tool_calls = _parse_tool_calls(buf)
                        if cleaned:
                            send_chunk({"content": cleaned})
                        for ti, tc in enumerate(tool_calls):
                            send_chunk({"tool_calls": [{"index": ti, **tc}]})
                    send_chunk({}, finish_reason="tool_calls" if tool_calls else "stop")
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as e:
                    try:
                        send_chunk({"content": f"\n[error: {e}]"}, finish_reason="stop")
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except Exception:
                        pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--alias", default="nanbeige-swa-64k")
    ap.add_argument("--max-ctx", type=int, default=65536)
    ap.add_argument("--prefill-chunk", type=int, default=1024)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    runner = NanbeigeSWARunner(args.model_dir, args.alias, max_ctx=args.max_ctx, prefill_chunk=args.prefill_chunk)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(runner))
    print(f"[swa-srv] listening on http://{args.host}:{args.port}/v1", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
