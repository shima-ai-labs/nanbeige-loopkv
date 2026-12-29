#!/usr/bin/env python3
"""Quantize Tamaki-3B v1.0 (BF16) to FP8, INT4, and NVFP4 using torchao + transformers."""
import argparse
import gc
import shutil
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TorchAoConfig
from torchao.quantization import Float8WeightOnlyConfig
from torchao.prototype.mx_formats import NVFP4WeightOnlyConfig

SRC = Path("/home/alfi/Active/Nanbeige4.3-3B-SlidingKV/results/stage3b_local/grpo/final_model")
OUT_ROOT = Path("/home/alfi/Active/Nanbeige4.3-3B-SlidingKV/releases")
EXTRA_FILES = ["modeling_nanbeige.py", "configuration_nanbeige.py", "chat_template.jinja", "generation_config.json"]


def _dir_size_gb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024 ** 3)


def quantize_one(kind: str) -> None:
    out_dir = OUT_ROOT / f"Tamaki-3B-v1.0-{kind}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if kind == "FP8":
        qcfg = TorchAoConfig(
            quant_type=Float8WeightOnlyConfig(),
            modules_to_not_convert=["lm_head"],
        )
    elif kind == "INT4":
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif kind == "NVFP4":
        qcfg = TorchAoConfig(
            quant_type=NVFP4WeightOnlyConfig(),
            modules_to_not_convert=["lm_head"],
        )
    else:
        raise ValueError(f"unknown kind: {kind}")

    print(f"\n=== [{kind}] loading & quantizing -> {out_dir} ===", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(SRC, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        SRC,
        dtype=torch.bfloat16,
        device_map="cuda",
        quantization_config=qcfg,
        trust_remote_code=True,
    ).eval()
    vram_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"[{kind}] quantized on CUDA in {time.time() - t0:.1f}s | peak_vram={vram_gib:.2f} GiB", flush=True)

    # Quick smoke test (greedy, use_cache=False)
    msgs = [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    inp = enc["input_ids"].to("cuda")
    with torch.inference_mode():
        cur = inp
        gen_ids = []
        for _ in range(32):
            logits = model(input_ids=cur, use_cache=False).logits[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
            tid = int(nxt.item())
            gen_ids.append(tid)
            if tok.eos_token_id is not None and tid == tok.eos_token_id:
                break
            cur = torch.cat([cur, nxt], dim=1)
    gen = tok.decode(gen_ids, skip_special_tokens=True)
    print(f"[{kind}] smoke test tail: {gen[-160:]!r}", flush=True)

    # Save (transformers 5.x expects _tied_weights_keys to be a dict during save_pretrained)
    t1 = time.time()
    for mod in model.modules():
        tw = getattr(mod, "_tied_weights_keys", None)
        if isinstance(tw, list):
            mod._tied_weights_keys = {k: k for k in tw}
    model.save_pretrained(out_dir, safe_serialization=False)
    tok.save_pretrained(out_dir)
    for fn in EXTRA_FILES:
        src_f = SRC / fn
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fn)
    print(f"[{kind}] saved {out_dir} ({_dir_size_gb(out_dir):.2f} GiB) in {time.time() - t1:.1f}s", flush=True)

    del model, inp, cur
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="FP8,INT4,NVFP4")
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for k in [x.strip().upper() for x in args.kinds.split(",") if x.strip()]:
        quantize_one(k)
    print("\n=== ALL QUANTIZATION DONE ===", flush=True)


if __name__ == "__main__":
    main()
