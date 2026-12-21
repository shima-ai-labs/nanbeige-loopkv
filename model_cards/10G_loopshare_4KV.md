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
  - gqa
---

# Nanbeige4.3-3B-SlidingKV — 10G_loopshare_4KV

## Summary

`10G_loopshare_4KV` is a hybrid sliding-window adaptation of
[Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B)
with activation-clustered GQA merging from 8 to 4 KV heads, on top of the
same 44-slot hybrid layout as `10G_loopshare_8KV`.

At 512K context the `q4_0` KV cache is **2.84 GiB** vs **24.75 GiB** for
stock (8.7× smaller), fitting an 8 GB GPU at 512K context. The initial
checkpoint is highly compressed and degrades short-context schema validity
and long-context tasks; it is **not ready to ship**.

**Status:** initial local checkpoint trained for 7.54M tokens on one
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
- KV heads: 4 (activation-clustered GQA matching, 8→4).

| Context | `q4_0` KV | `q8_0` KV | BF16 KV |
|---:|---:|---:|---:|
| 128K | 0.73 GiB | 1.38 GiB | 2.59 GiB |
| 256K | 1.43 GiB | 2.70 GiB | 5.09 GiB |
| 512K | 2.84 GiB | 5.36 GiB | 10.09 GiB |

## Training

- Teacher: frozen full-attention stock Nanbeige4.3-3B (self-distillation,
  offline teacher top-32 logprobs + tail mass).
- Student: BF16 base weights with BF16 LoRA on attention/MLP, full KV
  projections, and trainable norms; `AdamW8bit`.
- 7.54M tokens, `seq_len=4096`, W=2048, S=16 on one RTX 5060 Ti 16 GB.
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
| `10G_loopshare_4KV` | 2.05 / 53.2% | 5/5, 5/5, 2/4 | 1/3 | 22/50, 0/50 | 27.8 / 36.1 / 25.0% |

- **RULER length caveat:** the prompt builder targets 4.2 chars/token, but
  Nanbeige tokenizes the fillers at ~7.2 chars/token; nominal 32K/64K/128K
  prompts are ~16K/32K/65K actual tokens. Stock and patched rows use the
  same prompts.
- AIME was not evaluated for this variant.
- Raw evaluation files: `results/base_eval_3090.json`,
  `results/bench_4KV.json`, and `results/rounds/round_*.json`.

## Intended use and limitations

- Research checkpoint for extreme KV-cache reduction. It is not a drop-in
  stock Transformers model: it requires the repository's hybrid attention
  patch (`src/hybrid_kv.py`) or the reference `llama.cpp` patch and
  checkpoint config fields `sliding_window`,
  `sliding_window_pattern`, and `shared_kv_from`.
- The initial checkpoint degrades short-context JSON/XML validity (22/50
  JSON, 0/50 XML), drops NIAH at 32K (2/4), and is weak on multi-needle and
  RULER multi-hop/counting tasks. It is not recommended for production use.
- Larger full-parameter GPU training and evaluation on Lium cloud compute
  are planned to improve capability retention at 4KV.

## Acknowledgments

This work was supported by a research grant from [Lium](https://lium.io).
Lium cloud credits are used for GPU compute for the larger-scale
distillation and evaluation runs.

## License

Apache-2.0. See the repository [LICENSE](../LICENSE).
