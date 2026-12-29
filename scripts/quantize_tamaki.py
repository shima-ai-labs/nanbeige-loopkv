#!/usr/bin/env python3
"""Quantize Tamaki-3B-Preview (BF16) locally into INT4, FP8, and NVFP4.

Formats:
  - INT4:  BitsAndBytes NF4 4-bit (double quant, bf16 compute) -> safetensors
  - INT4_TORCHAO: TorchAO Int4WeightOnlyConfig (TILE_PACKED_TO_4D, g=128) -> pytorch_model.bin
  - FP8:   TorchAO Float8WeightOnlyConfig (float8_e4m3fn, per-row) -> pytorch_model.bin
  - NVFP4: TorchAO NVFP4WeightOnlyConfig (dynamic per-tensor scale) -> pytorch_model.bin

Verifies every saved checkpoint by:
  1. Reloading from disk with AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)
  2. Computing logits cosine similarity, top-1 match, and top-5 overlap vs BF16 reference
  3. Generating 16 greedy tokens and printing the output

Usage:
  /home/alfi/miniforge3/envs/mle-corpus/bin/python3 scripts/quantize_tamaki.py \
    --src checkpoints/Tamaki-3B-preview \
    --out-root checkpoints \
    --formats INT4,FP8,NVFP4
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TorchAoConfig


def _build_quant_cfg(fmt: str):
    fmt = fmt.upper()
    if fmt == "INT4":
        return (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            ),
            True,
            "safetensors_bnb_nf4",
        )
    if fmt == "INT4_TORCHAO":
        from torchao.quantization import Int4WeightOnlyConfig
        from torchao.quantization.quantize_.workflows.int4.int4_packing_format import Int4PackingFormat
        return (
            TorchAoConfig(
                quant_type=Int4WeightOnlyConfig(
                    group_size=128,
                    int4_packing_format=Int4PackingFormat.TILE_PACKED_TO_4D,
                    version=2,
                ),
                include_input_output_embeddings=False,
            ),
            False,
            "safetensors_torchao_int4_wo",
        )
    if fmt == "FP8":
        from torchao.quantization import Float8WeightOnlyConfig
        return (
            TorchAoConfig(
                quant_type=Float8WeightOnlyConfig(weight_dtype=torch.float8_e4m3fn),
                include_input_output_embeddings=False,
            ),
            False,
            "safetensors_torchao_fp8_wo",
        )
    if fmt == "NVFP4":
        from torchao.prototype.mx_formats import NVFP4WeightOnlyConfig
        return (
            TorchAoConfig(
                quant_type=NVFP4WeightOnlyConfig(),
                include_input_output_embeddings=False,
            ),
            False,
            "safetensors_torchao_nvfp4_wo",
        )
    if fmt == "NVFP4_ACT":
        from torchao.prototype.mx_formats import NVFP4DynamicActivationNVFP4WeightConfig
        return (
            TorchAoConfig(
                quant_type=NVFP4DynamicActivationNVFP4WeightConfig(),
                include_input_output_embeddings=False,
            ),
            False,
            "safetensors_torchao_nvfp4_w4a4",
        )
    raise ValueError(f"Unknown format: {fmt}")


def _copy_custom_files(src: Path, dst: Path) -> None:
    for fn in ("modeling_nanbeige.py", "configuration_nanbeige.py", "chat_template.jinja", "generation_config.json"):
        sp = src / fn
        if sp.exists() and not (dst / fn).exists():
            shutil.copy2(sp, dst / fn)


def _dir_size_gb(p: Path) -> float:
    return sum(
        f.stat().st_size for f in p.rglob("*") if f.is_file() and f.suffix != ".gguf"
    ) / 2**30


def _greedy_gen(model, input_ids: torch.Tensor, max_new_tokens: int = 16) -> torch.Tensor:
    cur = input_ids
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            nxt = model(input_ids=cur, use_cache=False).logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
    return cur


def _patch_tied_weights_for_save(model) -> None:
    """Work around transformers 5.18 expecting _tied_weights_keys to be a dict."""
    for mod in model.modules():
        twk = getattr(mod, "_tied_weights_keys", None)
        if isinstance(twk, list):
            mod._tied_weights_keys = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="checkpoints/Tamaki-3B-preview")
    ap.add_argument("--out-root", default="checkpoints")
    ap.add_argument("--prefix", default="Tamaki-3B-Preview")
    ap.add_argument("--formats", default="INT4,FP8,NVFP4")
    ap.add_argument("--report", default="results/a100_s2v2/quant_verify.json")
    args = ap.parse_args()

    src = Path(args.src)
    out_root = Path(args.out_root)
    formats = [x.strip().upper() for x in args.formats.split(",") if x.strip()]

    tok = AutoTokenizer.from_pretrained(src, use_fast=False, trust_remote_code=True)
    prompt = "The capital of France is"
    inp = tok(prompt, return_tensors="pt").to("cuda")

    print("=== Computing BF16 reference logits ===", flush=True)
    ref_model = AutoModelForCausalLM.from_pretrained(
        src, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    ).eval()
    with torch.inference_mode():
        ref_logits = ref_model(input_ids=inp["input_ids"], use_cache=False).logits[:, -1, :].float().cpu()
    ref_top5 = set(ref_logits.topk(5, dim=-1).indices[0].tolist())
    ref_out = _greedy_gen(ref_model, inp["input_ids"], max_new_tokens=16)
    ref_text = tok.decode(ref_out[0], skip_special_tokens=True)
    bf16_sz = round(_dir_size_gb(src), 2)
    print(f"BF16 ref ({bf16_sz:.2f} GiB, excl. gguf): {ref_text!r}", flush=True)
    del ref_model
    gc.collect()
    torch.cuda.empty_cache()

    results = {"bf16_ref_text": ref_text, "bf16_size_gib": bf16_sz, "formats": {}}

    for fmt in formats:
        dst = out_root / f"{args.prefix}-{fmt}"
        t0 = time.perf_counter()
        print(f"\n=== Quantizing {fmt} -> {dst} ===", flush=True)
        try:
            qcfg, safe_ser, save_fmt = _build_quant_cfg(fmt)
            q_model = AutoModelForCausalLM.from_pretrained(
                src,
                dtype=torch.bfloat16,
                device_map="cuda",
                quantization_config=qcfg,
                trust_remote_code=True,
            ).eval()
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True, exist_ok=True)
            _patch_tied_weights_for_save(q_model)
            q_model.save_pretrained(dst, safe_serialization=safe_ser)
            cfg_path = dst / "config.json"
            if cfg_path.exists():
                cfg = json.loads(cfg_path.read_text())
                qc = cfg.get("quantization_config")
                if isinstance(qc, dict) and "modules_to_not_convert" in qc and qc["modules_to_not_convert"] is None:
                    qc["modules_to_not_convert"] = []
                    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
            tok.save_pretrained(dst)
            _copy_custom_files(src, dst)
            del q_model
            gc.collect()
            torch.cuda.empty_cache()

            # Reload from disk and verify parity vs BF16!
            reloaded = AutoModelForCausalLM.from_pretrained(
                dst, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
            ).eval()
            with torch.inference_mode():
                q_logits = reloaded(input_ids=inp["input_ids"], use_cache=False).logits[:, -1, :].float().cpu()
                cos = F.cosine_similarity(ref_logits, q_logits, dim=-1).item()
                top1_match = bool(ref_logits.argmax(-1).item() == q_logits.argmax(-1).item())
                q_top5 = set(q_logits.topk(5, dim=-1).indices[0].tolist())
                top5_overlap = len(ref_top5 & q_top5)
                max_diff = float((ref_logits - q_logits).abs().max().item())
            q_out = _greedy_gen(reloaded, inp["input_ids"], max_new_tokens=16)
            q_text = tok.decode(q_out[0], skip_special_tokens=True)
            del reloaded
            gc.collect()
            torch.cuda.empty_cache()

            sz = _dir_size_gb(dst)
            dt = time.perf_counter() - t0
            rec = {
                "ok": True, "path": str(dst), "size_gib": round(sz, 2),
                "logits_cos": round(cos, 6), "top1_match": top1_match,
                "top5_overlap": f"{top5_overlap}/5", "max_abs_diff": round(max_diff, 4),
                "sample_text": q_text, "elapsed_s": round(dt, 1),
                "save_format": save_fmt,
            }
            print(
                f"[{fmt}] OK | {sz:.2f} GiB | cos={cos:.6f} top1={top1_match} top5={top5_overlap}/5 "
                f"| {dt:.1f}s | {q_text!r}",
                flush=True,
            )
        except Exception as e:
            traceback.print_exc()
            rec = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            print(f"[{fmt}] FAILED: {rec['error']}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        results["formats"][fmt] = rec

    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(results, indent=2))
    print("\n=== QUANT SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
