---
language:
- en
license: apache-2.0
base_model: Nanbeige/Nanbeige4.3-3B
tags:
- reasoning
- long-context
- sliding-window-attention
- loop-kv-sharing
- grpo
- on-policy-distillation
- tamaki
- shima-ai
library_name: transformers
---

# Tamaki-3B v1.0 (`10G_loopshare_8KV`)

**Tamaki-3B v1.0** is an open-weight reasoning model from **Shima AI**, built by compressing the looped 44-logical-layer KV cache of [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) by **4.4×** (from **24.75 GiB → 5.68 GiB** in `q4_0` at 512K context) via hybrid sliding-window attention (`W=4096, S=256`), cross-loop KV sharing, anti-collapse on-policy distillation (Stage 3A v2), and full BF16 LoRA-GRPO trained on a single 16 GB consumer RTX 5060 Ti.

- **License:** Apache-2.0
- **Available Variants:** [`shima-ai/Tamaki-3B`](https://huggingface.co/shima-ai/Tamaki-3B) (BF16) · [`shima-ai/Tamaki-3B-FP8`](https://huggingface.co/shima-ai/Tamaki-3B-FP8) · [`shima-ai/Tamaki-3B-INT4`](https://huggingface.co/shima-ai/Tamaki-3B-INT4) · [`shima-ai/Tamaki-3B-NVFP4`](https://huggingface.co/shima-ai/Tamaki-3B-NVFP4)

## KV Cache Architecture (`10G_loopshare_8KV`)

| Config | KV Heads | Global Slots | Sliding Slots (`W=4096, S=256`) | Loop-Shared | KV @ 512K (`q4_0`) | Cut vs Stock |
|---|---:|---:|---:|---:|---:|---:|
| Stock `Nanbeige4.3-3B` | 8 | 44 | 0 | 0 | 24.75 GiB | 1.0× |
| **`Tamaki-3B v1.0` (`10G_loopshare_8KV`)** | **8** | **10** | **23** | **11** | **5.68 GiB** | **4.4×** |

- Unique global KV slots: `[1, 2, 6, 8, 9, 10, 11, 15, 38, 39]`
- Loop-KV sharing (`Loop 1 ← Loop 0`): `24←2, 26←4, 27←5, 28←6, 29←7, 30←8, 31←9, 32←10, 33←11, 34←12, 35←13`
- Fits **B=1 128K full BF16 inference** on a single **16 GB RTX 5060 Ti** (`13.26 GiB` peak VRAM).

## Benchmark Results

Comparison of **`Tamaki-3B v1.0`** (`10G_loopshare_8KV`, **4.4× KV cut**) against stock base `Nanbeige/Nanbeige4.3-3B` and published ≤4B reasoning models. `Tamaki-3B v1.0` uses thinking mode (`T=0.6`, `top_p=0.95`, `top_k=20`) with strict completion caps (**GPQA-198 `@16K`**, **AIME-30 `@48K`**); baseline scores are reported from the official [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) and [`Qwen/Qwen3-4B-Thinking-2507`](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507) model cards (full thinking budgets).

| Model | Params | KV @ 512K (`q4_0`) | GPQA-Diamond | AIME 2026 |
|---|---:|---:|---:|---:|
| **`Nanbeige4.3-3B` (Base)** | 3B | 24.75 GiB (44G) | **89.40%** | **95.08%** |
| `Spark X2.6-4B` | 4B | — | 77.10% | 89.30% |
| `MiniCPM5-2B` | 2B | — | 70.20% | 86.50% |
| `Qwen3-4B-Thinking-2507` | 4B | — | 65.80% | 81.30% *(AIME25)* |
| `LFM3-1.7B` | 1.7B | — | 63.37% | 68.33% |
| **`Tamaki-3B v1.0` (raw, capped)** | **3B** | **5.68 GiB (10G)** | **57.07%** *(113/198 @16K)* | **33.33%** *(10/30 @48K)* |
| **`Tamaki-3B v1.0` (finished only)** | **3B** | **5.68 GiB (10G)** | **69.53%** *(89/128; 35.4% trunc)* | **66.67%** *(10/15; 50.0% trunc)* |

*Note on partial AIME `@128K` follow-up:* Across 7 truncated AIME items re-tested at 128K, 1 item (`idx=5`) solved cleanly in 4,001 tokens (`11/30` = 36.67%), while 0/6 traces past 48K recovered a correct answer.

### Long-Context RULER Progression (Preview → v1.0)

Exact-length RULER across 3 tasks (`multi_needle`, `var_tracking`, `frequent_key`). Uncertainty reported as binomial standard error `± std` ($\sqrt{p(1-p)/n}$). `Tamaki-3B v1.0` 128K ran in full BF16 on a single **16 GB RTX 5060 Ti**.

| Version | 32K | 64K | 128K | Overall |
|---|---:|---:|---:|---:|
| Preview (`S1 step_1600`) | — | — | 58.3% ± 14.2% *(7/12)* | 58.3% ± 14.2% *(7/12)* |
| `S2v2` (online distill) | 100.0% ± 0.0% *(6/6)* | 83.3% ± 15.2% *(5/6)* | 100.0% ± 0.0% *(6/6)* | 94.4% ± 5.4% *(17/18)* |
| `S3v2 12M` (`step_0000458`) | 100.0% ± 0.0% *(15/15)* | 80.0% ± 10.3% *(12/15)* | — | 90.0% ± 5.5% *(27/30)* |
| **`Tamaki-3B v1.0`** | **100.0% ± 0.0% *(15/15)*** | **86.7% ± 8.8% *(13/15)*** | **100.0% ± 0.0% *(15/15)*** | **95.6% ± 3.1% *(43/45)*** |

## Training Summary

1. **Stages 1–2 (Offline & Online Self-Distillation):** Top-32 teacher-cache distillation + online A100 distillation producing `S2v2` (JSON/XML 50/50 valid, RULER 91.7%).
2. **Stage 3A v2 (On-Policy Distillation, 15M total tokens):** Anti-collapse recipe using Teacher Top-K Local Support Matching (`K=64`), hybrid rKL/fKL (`fkl_weight=0.20`), `trunc_weight=0.0`, `unclosed_weight=0.25`, repetition-tail masking, and zero-momentum Muon (`adjust_lr_fn="match_rms_adamw"`).
3. **Phase 3B (Consumer-GPU BF16 LoRA-GRPO, 144 steps / 6.01M rollout tokens):** Rank-32 LoRA (`r=32, α=64`, 47.9M trainable params, `β=0.03`, `G=8`, `B=4`, seq len 8208, `--free-engine-before-backward`, `--max-ref-sol-chars 12000`), peaking at **14.1 / 16.3 GiB** VRAM on a single RTX 5060 Ti.

## Local Decode Speed (RTX 5060 Ti 16 GB, BF16, 512p+256g)

- `B=1`: **26.8 tok/s** (8.37 GiB)
- `B=4`: **93.7 tok/s** (10.08 GiB)
- `B=8`: **163.6 tok/s** (12.39 GiB)

## Quickstart (`transformers`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "shima-ai/Tamaki-3B"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    repo,
    dtype=torch.bfloat16,
    device_map="cuda",
    trust_remote_code=True,
).eval()

messages = [{"role": "user", "content": "Prove that there are infinitely many primes."}]
inputs = tok.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt"
).to("cuda")
out = model.generate(inputs, max_new_tokens=4096, temperature=0.6, top_p=0.95, top_k=20)
print(tok.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True))
```

## Limitations & Roadmap

- Does not claim parity with full-44-layer-KV stock `Nanbeige4.3-3B`; positioned in the compact 3B–4B reasoning Pareto frontier at **4.4× smaller KV cache**.
- Truncation at `@16K` (35.4% GPQA) / `@48K` (50.0% AIME) remains the primary gap for future RL rounds.
- Planned **v1.1**: fresh LoRA + LR restart with verifiable agentic coding / tool-use rewards (OpenCode-style sandboxes) + math/QA replay.

## Acknowledgments

Supported by a compute research grant from **[Lium](https://lium.io)**. Built on top of [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) and OpenR1-Math.
