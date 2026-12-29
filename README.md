# Nanbeige4.3-3B-SlidingKV

[Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) is a 3B agentic model that loops 22 physical layers twice (44 logical layers, 8 KV heads, 512K context). Its KV cache is 88 GiB in BF16 and 24.75 GiB in `q4_0` at 512K context, so long-context inference does not fit consumer GPUs.

This repo patches the model with hybrid sliding-window attention (SWA), attention sinks, loop-KV sharing, and GQA KV-head merging, then self-distills from the stock model.

## Configs

| Config | KV heads | Global KV slots | Sliding slots (`W=2048`, `S=16`) | Loop-KV shared | KV @ 512K (`q4_0`) | Cut vs stock |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 8 | 44 | 0 | 0 | 24.75 GiB | 1.0x |
| `10G_loopshare_8KV` | 8 | 10 | 23 | 11 | 5.68 GiB | 4.4x |
| `10G_loopshare_4KV` | 4 (GQA 8→4) | 10 | 23 | 11 | 2.84 GiB | 8.7x |

- Unique global KV slots: `[1, 2, 6, 8, 9, 10, 11, 15, 38, 39]`; loop-KV sharing: `24←2, 26←4, 27←5, 28←6, 29←7, 30←8, 31←9, 32←10, 33←11, 34←12, 35←13`.
- Sliding layers keep the first 16 sink tokens plus the most recent 2032 tokens.
- `10G_loopshare_4KV` merges KV heads `8→4` with activation-clustered GQA matching.

## Initial Results

Measured on one RTX 5060 Ti 16 GB (local calibration, distillation, benchmark) and one RTX 3090 24 GB (stock schema + RULER via vLLM). Coherent 16K KL is on the tail 1K tokens of a held-out 16K single-document file; NIAH and MN-16K use chat-templated queries with needles strictly outside the 2048-token window.

| Config | KV @ 512K (`q4_0`) | Cut | Target GPU @ 512K | Tokens trained | Coherent 16K KL / top-1 | NIAH 8K / 16K / 32K | MN-16K | JSON / XML valid | RULER 32K / 64K / 128K |
|---|---:|---:|---|---:|---|---|---:|---|---|
| Stock | 24.75 GiB | 1.0x | 32 GB+ | none | 0.00 / 100.0% | 5/5, 5/5, 4/4 | 3/3 | 50/50, 50/50 | 83.3 / 94.4 / 100.0% |
| `10G_loopshare_8KV` | 5.68 GiB | 4.4x | 12 GB | 6.23M | 1.19 / 70.1% | 5/5, 5/5, 4/4 | 1/3 | 50/50, 50/50 | 8.3 / 30.6 / 5.6% |
| `10G_loopshare_4KV` | 2.84 GiB | 8.7x | 8 GB | 7.54M | 2.05 / 53.2% | 5/5, 5/5, 2/4 | 1/3 | 22/50, 0/50 | 27.8 / 36.1 / 25.0% |

Checkable files: `results/base_eval_3090.json` (stock), `results/bench_8KV.json` and `results/bench_4KV.json` (schema + RULER; `bench_8KV.json` also contains partial AIME 2024 progress), `results/rounds/round_*.json`, `results/state.json`, and `results/PROGRESS.md` (per-round table; includes Round 5 4KV metrics whose round JSON write was interrupted).

Model cards: [`model_cards/10G_loopshare_8KV.md`](model_cards/10G_loopshare_8KV.md) and [`model_cards/10G_loopshare_4KV.md`](model_cards/10G_loopshare_4KV.md).

Notes:
- **RULER length caveat:** the prompt builder targets 4.2 chars/token, but Nanbeige tokenizes these fillers at ~7.2 chars/token, so nominal 32K/64K/128K prompts are ~16K/32K/65K actual tokens. Stock and patched rows use the same prompts.
- `10G_loopshare_8KV` matches stock on short-context JSON/XML validity and single-needle NIAH across 8K–32K, but degrades on multi-hop/counting RULER tasks and Multi-Needle 16K.
- `10G_loopshare_4KV` also degrades JSON/XML validity; it is not ready to ship.
- AIME benchmarking on the 5060 Ti was paused: `results/bench_8KV.json` contains partial AIME 2024 progress (`1/30`, stopped mid-suite); 4KV AIME and AIME 2025/2026 were not run.

## Method

The BF16 teacher (7.77 GiB) and student (~7.6 GiB) do not both fit in 16 GB VRAM, so teacher top-32 logprobs (+ tail mass) are cached offline at `seq_len=4096`, and the student trains with BF16 LoRA (the 4KV variant also trains its full KV projections), MLP-checkpointed loop sources, chunked `lm_head` KL, and `AdamW8bit`. Data: UltraChat 200K, OpenThoughts-114k, OpenCodeReasoning, FineWeb-Edu, and synthetic multi-needle retrieval, with assistant/answer token weighting (4x assistant, 8x retrieval answers).

## Design notes

- Attention sinks (`S=16`) on sliding layers are critical; without them zero-shot KL jumps from 0.720 to 3.476 on fixed 3:1 SWA.
- Loop 0 is ~10x more sensitive to windowing than Loop 1 once sinks are kept.
- Loop-KV sharing lets 11 middle Loop-1 layers read Loop-0 K/V, giving 16 global-attending passes for 10 unique global caches.
- Activation-clustered GQA merging beats mean pooling by 100x–365x in zero-shot PPL.
- Stock `DynamicCache.get_seq_length()` defaults to layer 0 and stalls RoPE if layer 0 is windowed; `src/hybrid_kv.py` tracks true `seen_tokens`.

## Repo layout

- `src/hybrid_kv.py`: `HybridKVConfig`, `HybridSlidingCache` (bounded cache, `seen_tokens` fix, loop-KV sharing), `patch_nanbeige_hybrid_kv`, activation-clustered GQA head merging (`8->4`, `8->2`).
- `scripts/profile_kv.py`: parity check, 44-slot KL/NIAH profiling, loop-KV sharing sensitivity, zero-training config ablations.
- `scripts/distill_offline.py`: offline top-K teacher-cache self-distillation.
- `scripts/distill_chat.py`: chat-weighted distillation with UltraChat, OpenThoughts, multi-needle retrieval, warm-start support.
- `scripts/distill_continuous.py`: resumable local distillation loop (8KV + 4KV per round, fresh data, merge-per-round).
- `scripts/distill_h100.py`: DDP-ready online full-vocab KL trainer for 80 GB GPUs (`--config 10G_loopshare_8KV | 10G_loopshare_4KV | 10G_loopshare_2KV`).
- `scripts/run_offline_chat.sh`, `scripts/run_chat_distill.sh`, `scripts/run_continuous_loop.sh`: launchers.
- `scripts/bench_base_vllm.py`, `scripts/bench_patched.py`: stock vLLM benchmark and local Transformers benchmark for patched checkpoints.
- `scripts/eval_coherent_kl.py`, `scripts/eval_final.py`: coherent-16K KL and side-by-side NIAH/multi-needle/qualitative eval.
- `src/kl.py`: exact analytic full-vocab forward-KL and reverse-KL backward helpers (Stage 3 on-policy distillation).
- `src/reward.py`: Stage 3B verifiable reward (sympy math, MC letters, format, length shaping).
- `scripts/stage3_data.py`: Stage 3 prompt/replay/MMLU data builders with bounded stream scans and synthetic backfill.
- `scripts/stage3_opd.py`: Stage 3A on-policy distillation trainer (reverse KL on student rollouts + replay forward KL).
- `scripts/stage3_grpo.py`: Stage 3B gated LoRA-GRPO trainer (clipped surrogate + KL-to-reference).
- `scripts/run_stage3.sh`: Stage 3 entrypoint (local pilot gate or full gated A100 pipeline).
- `tests/test_kl.py`, `tests/test_reward.py`, `tests/test_grpo.py`: Stage 3 unit tests for analytic gradients and verifiable rewards.
- `patches/llama_cpp_nanbeige_hybrid_kv.patch`: reference `llama.cpp` patch to read `sliding_window` and `sliding_window_pattern`.
- `model_cards/`: model cards for `10G_loopshare_8KV` and `10G_loopshare_4KV` (with Lium credit and current local results; planned 2KV variant noted in `model_cards/README.md`).
- `results/`: evaluation JSONs, round reports, progress table.

## License

Apache-2.0. See [LICENSE](LICENSE).

## Acknowledgments

This project was supported by a research grant from [Lium](https://lium.io). Lium cloud credits are used for GPU compute for the larger-scale distillation and evaluation runs.
