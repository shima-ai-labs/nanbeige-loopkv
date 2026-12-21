---
license: apache-2.0
base_model: Nanbeige/Nanbeige4.3-3B
library_name: transformers
pipeline_tag: text-generation
tags:
  - nanbeige
  - sliding-window-attention
  - hybrid-kv
  - kv-cache-compression
---

# Nanbeige4.3-3B-SlidingKV — 10G_loopshare_8KV

## Summary

`10G_loopshare_8KV` is a hybrid sliding-window adaptation of
[Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B)
(22 physical layers × 2 loops = 44 logical slots, 8 KV heads, head_dim 128,
hidden size 3072, vocabulary 166,144, BF16, untied embeddings).

It keeps 10 unique global-attention KV slots, 23 sliding-window slots
(window 2048, 16 sink tokens), and 11 Loop-1 layers that reuse Loop-0 K/V.
At 512K context the `q4_0` KV cache is **5.68 GiB** vs **24.75 GiB** for
stock (4.4× smaller), fitting a 12 GB GPU at 512K context.

**Status:** initial local checkpoint trained for 6.23M tokens on one
RTX 5060 Ti 16 GB. Final weights, GGUF exports, and larger-scale GPU
evaluations on Lium cloud compute are planned.

## KV layout

- Logical slots: 44 (22 physical layers × 2 loops).
- Global KV slots (10 unique): `[1, 2, 6, 8, 9, 10, 11, 15, 38, 39]`.
- Sliding slots: 23; window `W=2048`, sink tokens `S=16` (first 16 tokens
  plus the most recent 2032 tokens).
- Loop-KV shared readers (11): `24←2, 26←4, 27←5, 28←6, 29←7, 30←8,
  31←9, 32←10, 33←11, 34←12, 35←13`.
  Slot 30 shares slot 8's global KV; the other 10 shared slots attend over
  their own sliding window.
- KV heads: 8 (no GQA merging).

| Context | `q4_0` KV | `q8_0` KV | BF16 KV |
|---:|---:|---:|---:|
| 128K | 1.46 GiB | 2.75 GiB | 5.18 GiB |
| 256K | 2.86 GiB | 5.41 GiB | 10.18 GiB |
| 512K | 5.68 GiB | 10.72 GiB | 20.18 GiB |

## Training

- Teacher: frozen full-attention stock Nanbeige4.3-3B (self-distillation,
  offline teacher top-32 logprobs + tail mass).
- Student: BF16 base weights with BF16 LoRA (attention + MLP) and
  trainable norms; `AdamW8bit`.
- 6.23M tokens, `seq_len=4096`, W=2048, S=16 on one RTX 5060 Ti 16 GB.
- Data: UltraChat 200K, OpenThoughts-114k, OpenCodeReasoning, FineWeb-Edu,
  and synthetic multi-needle retrieval, with assistant/answer token
  weighting (4× assistant, 8× retrieval answers).

## Evaluation (initial local checkpoint)

Held-out coherent 16K tail-1K KL/top-1, NIAH (needles strictly outside the
2048-token window), Multi-Needle 16K, short-context schema validity, and
RULER tasks:

| Model | Coherent 16K KL / top-1 | NIAH 8K / 16K / 32K | MN-16K | JSON / XML valid | RULER 32K / 64K / 128K |
|---|---:|---|---:|---|---|
| Stock Nanbeige4.3-3B | 0.00 / 100.0% | 5/5, 5/5, 4/4 | 3/3 | 50/50, 50/50 | 83.3 / 94.4 / 100.0% |
| `10G_loopshare_8KV` | 1.19 / 70.1% | 5/5, 5/5, 4/4 | 1/3 | 50/50, 50/50 | 8.3 / 30.6 / 5.6% |

- **RULER length caveat:** the prompt builder targets 4.2 chars/token, but
  Nanbeige tokenizes the fillers at ~7.2 chars/token; nominal 32K/64K/128K
  prompts are ~16K/32K/65K actual tokens. Stock and patched rows use the
  same prompts.
- AIME is incomplete: `results/bench_8KV.json` contains partial AIME 2024
  progress (1/30, run stopped mid-suite); AIME 2025/2026 were not run.
- Raw evaluation files: `results/base_eval_3090.json`,
  `results/bench_8KV.json`, and `results/rounds/round_*.json`.

## Intended use and limitations

- Research checkpoint for reduced-KV long-context inference. It is not a
  drop-in stock Transformers model: it requires the repository's hybrid
  attention patch (`src/hybrid_kv.py`) or the reference `llama.cpp` patch
  and checkpoint config fields `sliding_window`,
  `sliding_window_pattern`, and `shared_kv_from`.
- Short-context JSON/XML formatting and single-needle NIAH across 8K–32K
  match stock, but long-context multi-hop/counting (RULER var-tracking and
  frequent-key) and Multi-Needle 16K are substantially degraded. Not
  recommended for production long-context agent workloads in this initial
  checkpoint.
- Larger full-parameter GPU training and evaluation on Lium cloud compute
  are planned to close the long-context gap.

## Acknowledgments

This work was supported by a research grant from [Lium](https://lium.io).
Lium cloud credits are used for GPU compute for the larger-scale
distillation and evaluation runs.

## License

Apache-2.0. See the repository [LICENSE](../LICENSE).
