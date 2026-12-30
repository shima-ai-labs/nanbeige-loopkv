#!/usr/bin/env python3
"""Merge Tamaki-3B v1.1 GRPO step_0000080 LoRA into v11_agentic_sft/final_model
and upload all v1.1 release artifacts to Hugging Face before terminating pod.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi
from transformers import AutoTokenizer

sys.path.insert(0, "/root/work/src")
sys.path.insert(0, "/root/work/scripts")

from distill_a100 import build_kv_config, load_model
from hybrid_kv import patch_nanbeige_hybrid_kv
from stage3_grpo import (
    _save_model_dir_lowmem,
    apply_grpo_lora,
    load_lora_state_dict,
    merge_all_lora_grpo,
    set_lora_enabled,
)


def main() -> None:
    t0 = time.time()
    base_dir = Path("/root/v11_agentic_sft/final_model")
    adapter_path = Path("/root/v11_grpo_15m/saved_step_0000080/adapter.pt")
    out_dir = Path("/root/v11_final_step80")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading base model: {base_dir}", flush=True)
    tok = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
    model = load_model(str(base_dir))

    class _C:
        pass
    c = _C()
    c.num_hidden_layers = int(model.config.num_hidden_layers)
    c.num_loops = int(getattr(model.config, "num_loops", 2))
    kv_cfg = build_kv_config("10G_loopshare_8KV", c, 4096, 2048)
    patch_nanbeige_hybrid_kv(model, kv_cfg)

    apply_grpo_lora(model, r=32, alpha=64.0)
    sd = torch.load(adapter_path, map_location="cpu", weights_only=False)
    n_loaded = load_lora_state_dict(model, sd)
    print(f"Loaded {n_loaded} LoRA tensors from {adapter_path}", flush=True)
    set_lora_enabled(model, True)
    ok = merge_all_lora_grpo(model)
    assert ok, "merge_all_lora_grpo failed!"

    _save_model_dir_lowmem(
        model, tok, kv_cfg, out_dir, str(base_dir),
        window_size=4096, sink_tokens=2048, step=80,
        tokens_seen=4150000, history=[], seq_len=13312,
    )
    cfg_j = json.loads((out_dir / "config.json").read_text())
    print(
        f"Saved merged model -> {out_dir} | W={cfg_j.get('sliding_window')} "
        f"sink={cfg_j.get('sliding_window_sink_tokens')} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    t1 = time.time()
    api = HfApi(token=Path("/root/.hf_token").read_text().strip())
    prefix = "Tamaki-3B-v1.1-GRPO-step80"
    api.upload_folder(
        repo_id="alfiwillianz/KVLoop",
        repo_type="model",
        folder_path=str(out_dir),
        path_in_repo=f"{prefix}/final_model",
        commit_message="Upload Tamaki-3B v1.1 merged final_model (OPD step1400 -> 2ep agentic SFT -> GRPO step80, sink=2048)",
    )
    for local_p, remote_name in [
        (adapter_path, "lora_adapter_step80.pt"),
        (Path("/root/v11_grpo_15m/state.json"), "state.json"),
        (Path("/root/v11_post_opd.log"), "v11_post_opd.log"),
        (Path("/root/v11_agentic_sft/lora_final.pt"), "agentic_sft_lora_final.pt"),
    ]:
        if local_p.exists():
            api.upload_file(
                repo_id="alfiwillianz/KVLoop",
                repo_type="model",
                path_or_fileobj=str(local_p),
                path_in_repo=f"{prefix}/{remote_name}",
                commit_message=f"Upload Tamaki-3B v1.1 {remote_name}",
            )
            print(f"  uploaded {remote_name}", flush=True)
    print(f"HF upload DONE in {time.time()-t1:.1f}s", flush=True)


if __name__ == "__main__":
    main()
