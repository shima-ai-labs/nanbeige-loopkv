#!/usr/bin/env python3
"""Held-out 2x2 eval of local SWE GRPO PoC on data/swe_rl_tasks/eval_tasks.jsonl.

Separates the effect of sink=2048 vs GRPO LoRA (lora_step_0030.pt):
  1. base_sink256   (agentic_fix_local/final_model, W=4096, sink=256)
  2. base_sink2048  (agentic_fix_local/final_model, W=4096, sink=2048)
  3. grpo30_sink256 (+ lora_step_0030.pt, W=4096, sink=256)
  4. grpo30_sink2048 (+ lora_step_0030.pt, W=4096, sink=2048)
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from distill_a100 import build_kv_config, load_model
from hybrid_kv import patch_nanbeige_hybrid_kv
from stage3_grpo import apply_grpo_lora, set_lora_enabled
from train_swe_rl import load_tasks, run_episode


def main() -> None:
    t0 = time.time()
    init_model = Path("results/agentic_fix_local/final_model")
    lora_path = Path("results/swe_rl_local/lora_step_0030.pt")
    tasks = load_tasks(Path("data/swe_rl_tasks/eval_tasks.jsonl"))
    trials = 2
    max_turns = 6
    max_ctx = 6144
    max_new = 384
    print(f"=== HELD-OUT SWE PoC 2x2 EVAL | {len(tasks)} tasks x {trials} trials = {len(tasks)*trials} eps/cfg ===", flush=True)

    tok = AutoTokenizer.from_pretrained(init_model, trust_remote_code=True)
    model = load_model(str(init_model))
    apply_grpo_lora(model, r=16, alpha=32.0)
    sd = torch.load(lora_path, map_location="cpu", weights_only=True)
    named = dict(model.named_parameters())
    for k, v in sd.items():
        named[k].data.copy_(v.to(device=named[k].device, dtype=named[k].dtype))
    print(f"Loaded {len(sd)} LoRA tensors from {lora_path}", flush=True)

    eos_id = tok.convert_tokens_to_ids("<|im_end|>")

    class _C:
        pass
    c = _C()
    c.num_hidden_layers = int(model.config.num_hidden_layers)
    c.num_loops = int(getattr(model.config, "num_loops", 2))

    def _gen(prompt_text: str) -> str:
        ids = tok.encode(prompt_text, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device="cuda")
        model.eval()
        with torch.inference_mode():
            out = model.generate(
                inp,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                top_k=20,
                eos_token_id=eos_id,
                use_cache=True,
            )
        txt = tok.decode(out[0, len(ids):], skip_special_tokens=True)
        tc_end = txt.find("</tool_call>")
        if tc_end != -1:
            txt = txt[: tc_end + len("</tool_call>")]
        return txt

    configs = [
        ("base_sink256", False, 256),
        ("base_sink2048", False, 2048),
        ("grpo30_sink256", True, 256),
        ("grpo30_sink2048", True, 2048),
    ]
    out = {}
    for name, use_lora, sink in configs:
        ts = time.time()
        set_lora_enabled(model, use_lora)
        kv_cfg = build_kv_config("10G_loopshare_8KV", c, 4096, sink)
        patch_nanbeige_hybrid_kv(model, kv_cfg)
        random.seed(2029)
        torch.manual_seed(2029)
        eps = []
        for task in tasks:
            for tr in range(trials):
                r = run_episode(task, tok, _gen, max_turns=max_turns, max_ctx=max_ctx)
                eps.append({
                    "task": task.task_id,
                    "trial": tr,
                    "passed": bool(r.tests_passed),
                    "edited": bool(r.stats.edits_made > 0),
                    "bad_xml": int(r.stats.malformed_calls),
                    "turns": int(r.stats.turns),
                    "reward": round(float(r.reward), 3),
                })
        n = len(eps)
        summary = {
            "pass_rate": round(sum(e["passed"] for e in eps) / n, 3),
            "edit_rate": round(sum(e["edited"] for e in eps) / n, 3),
            "mean_reward": round(sum(e["reward"] for e in eps) / n, 3),
            "bad_xml": sum(e["bad_xml"] for e in eps),
            "avg_turns": round(sum(e["turns"] for e in eps) / n, 2),
            "dt_s": round(time.time() - ts, 1),
            "episodes": eps,
        }
        out[name] = summary
        print(
            f"[{name:<16s}] pass={summary['pass_rate']:.3f} ({sum(e['passed'] for e in eps)}/{n}) "
            f"edit={summary['edit_rate']:.3f} r={summary['mean_reward']:+.3f} "
            f"xml_bad={summary['bad_xml']} turns={summary['avg_turns']:.1f} dt={summary['dt_s']:.0f}s",
            flush=True,
        )

    out_path = ROOT / "results" / "swe_rl_local" / "eval_poc.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} in {(time.time()-t0)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
