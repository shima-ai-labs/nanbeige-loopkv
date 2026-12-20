#!/usr/bin/env python3
"""Clean apples-to-apples exact full-vocab KL & PPL evaluation on a SINGLE coherent
long Python/technical document (no unrelated concatenated WikiText article distraction!).
"""

from __future__ import annotations

import gc
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hybrid_kv import HybridKVConfig, patch_nanbeige_hybrid_kv
from profile_stage1 import eval_nll_and_kl

MODEL_ID = "Nanbeige/Nanbeige4.3-3B"


def build_coherent_long_doc(tokenizer, target_len: int = 16384) -> torch.Tensor:
    """Single coherent real Python file (`transformers/generation/utils.py` or `modeling_utils.py`)."""
    import transformers
    tf_dir = Path(transformers.__file__).parent
    p = tf_dir / "modeling_utils.py"
    txt = p.read_text(encoding="utf-8", errors="ignore")
    ids = tokenizer.encode(txt, add_special_tokens=False)
    return torch.tensor(ids[:target_len], dtype=torch.long)


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False, trust_remote_code=True)
    doc_16k = build_coherent_long_doc(tok, 16384)
    print(f"Coherent single-file eval doc: transformers/modeling_utils.py ({doc_16k.numel()} tok)")

    # Teacher baseline + full-vocab logprobs on tail 1024 tokens
    teacher = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, attn_implementation="sdpa"
    ).eval()
    patch_nanbeige_hybrid_kv(teacher, HybridKVConfig.all_global())
    base_res, t_lp = eval_nll_and_kl(teacher, doc_16k, teacher_logprobs_cpu=None, chunk_size=2048, eval_tail_only=1024)
    print(f"[stock_full_8KV       ] PPL={base_res['ppl']:.3f} NLL={base_res['nll']:.4f} KL=0.0000 top1=100.0%")
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    out = {"stock_full_8KV": base_res}
    for name in ("tierC_10G_loopshare_8KV_chat", "tierC_8KV_v2", "tierC_10G_loopshare_4KV_chat", "tierC_4KV_v2"):
        ckpt = ROOT / "checkpoints" / name
        if not (ckpt / "model.safetensors").exists():
            continue
        cfg = AutoConfig.from_pretrained(ckpt, trust_remote_code=True)
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
        sd = st_load_file(str(ckpt / "model.safetensors"))
        model.load_state_dict(sd, strict=True)
        del sd
        model = model.to(device="cuda", dtype=torch.bfloat16).eval()
        for win in (2048, 4096):
            kv_cfg = HybridKVConfig(
                window_sizes=[win if flag else None for flag in cfg.sliding_window_pattern],
                sink_tokens=cfg.sliding_window_sink_tokens,
                shared_kv_from=cfg.shared_kv_from,
            )
            patch_nanbeige_hybrid_kv(model, kv_cfg)
            m = eval_nll_and_kl(model, doc_16k, teacher_logprobs_cpu=t_lp, chunk_size=2048, eval_tail_only=1024, kv_config=kv_cfg)
            label = f"{name}_W{win}"
            print(f"[{label:<36}] PPL={m['ppl']:.3f} NLL={m['nll']:.4f} KL={m['kl']:.4f} top1={m['top1_agree']*100:.1f}%")
            out[label] = m
        del model
        gc.collect()
        torch.cuda.empty_cache()

    out_path = ROOT / "results" / "coherent_kl_eval.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
