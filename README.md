# Nanbeige4.3-3B-SlidingKV

[Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) is a small agentic model (3B non-embedding, looped 22x2 for 44 logical layers, 8 KV heads, 512K context). The main problem with running it locally is the KV cache: 88 GiB in BF16 and 24.75 GiB in `q4_0` at 512K context. Even on a 16 GB GPU, long context runs out of VRAM long before the weights do.

This repo patches the model with hybrid sliding-window attention (SWA), attention sinks, loop-KV sharing, and optional GQA head merging (8->4 and 8->2) to bring KV down to fit 12 GB, 8 GB, and eventually 4 GB laptop GPUs.

## What we found (Stage 1)

1. **Attention sinks (`S=16`) matter a lot.** Turning off sinks on sliding layers (`W=2048`) wrecked logits. Keeping the first 16 tokens dropped zero-shot KL vs. stock from `3.476` to `0.720` on fixed 3:1 SWA (and `3.626` to `0.537` on profiled top-11), raising top-1 agreement from `31.6%` to `71.6%`.
2. **Loop 0 is way more sensitive than Loop 1.** Once sinks are kept, single-slot sliding-window KL on Loop 0 (`slots 0-15`) is roughly 10x higher (`0.02-0.098`) than on Loop 1 (`slots 22-43`, mostly `0.002-0.009`). Middle Loop-1 layers (`L04-L13`) also tolerate reusing Loop 0's K/V with only `0.046-0.093` single-layer KL.
3. **Sharing Loop-0 global KV with Loop 1 works.** Letting 11 middle Loop-1 layers (`24:2, 26:4, 27:5, 28:6, 29:7, 30:8, 31:9, 32:10, 33:11, 34:12, 35:13`) read Loop 0's K/V gives 16 global-attending passes for the cache cost of 10 unique global layers (`5.68 GiB` at 512K `q4_0`). Zero-training 16K NIAH went from `0/5` to `3/5` while using less KV than standard 3:1 SWA.
4. **Activation-clustered GQA merging beats mean pooling.** Exhaustively checking all 105 pair matchings (`8->4`) and 35 bipartitions (`8->2`) across both loops cut zero-shot PPL by 100x-365x vs. plain mean pooling (`2.42M -> 6.6K` for `4KV`, `19.2M -> 192K` for `2KV`).
5. **Bug in stock `modeling_nanbeige.py`:** `DynamicCache.get_seq_length()` defaults to layer 0. If layer 0 is truncated to a sliding window, `position_ids` and RoPE stall at `W` and break the global layers. `src/hybrid_kv.py` tracks true `seen_tokens` separately.

## Stage 1 zero-training ablations

Measured on one RTX 5060 Ti 16 GB. Eval uses the tail 1K tokens of the first 16,384 tokens of `Salesforce/wikitext` (`wikitext-2-raw-v1`, test split), plus chat-templated NIAH (`enable_thinking=False`) with all 5 depths strictly outside `W=2048` (`[0.05, 0.20, 0.40, 0.55, 0.70]`).

*Note on PPL: `wikitext-2` concatenates unrelated Wikipedia articles, so tokens `0-13K` are off-topic noise for the last 1K tokens. Even zero-shot all-sliding `0G_all_SWA` scores lower PPL (`25.21`) than stock (`33.46`). Treat KL vs. stock, NIAH, and coherent single-document KL (`scripts/eval_coherent_kl.py`) as the real fidelity metrics, not WikiText PPL.*

| Config | KV @ 512K (`q4_0`) | 16K PPL | KL vs stock | Top-1 | NIAH 8K | NIAH 16K |
|---|---:|---:|---:|---:|---:|---:|
| Stock (44G, 8KV) | 24.75 GiB | 33.46 | 0.000 | 100.0% | 5/5 | 5/5 |
| `0G_all_SWA_W2048_S16` | 0.10 GiB | 25.21 | 0.860 | 69.0% | 0/5 | 0/5 |
| `A_fixed_3to1_W2048_S0` | 6.26 GiB | 154.05 | 3.476 | 31.6% | 0/5 | 0/5 |
| `A_fixed_3to1_W2048_S16` | 6.26 GiB | 27.14 | 0.720 | 71.6% | 0/5 | 0/5 |
| `A_top11_KL_W2048_S16` | 6.26 GiB | 33.76 | 0.537 | 74.8% | 0/5 | 0/5 |
| `A_top11_comb_W2048_S16` | 6.26 GiB | 33.44 | 0.548 | 74.6% | 1/5 | 0/5 |
| `A_top11_comb_W4096_S16` | 6.33 GiB | 32.60 | 0.433 | 78.8% | 4/5 | 0/5 |
| `L0_11G_indep_W4096_S16` | 6.33 GiB | 35.94 | 0.400 | 78.8% | 2/5 | 0/5 |
| `B_top6_KL_W2048_S16` | 3.46 GiB | 32.55 | 0.620 | 73.3% | 0/5 | 0/5 |
| `C_top11comb_S16_loopshare11` | 5.68 GiB | 62.20 | 1.811 | 51.7% | 3/5 | 3/5 |
| `GQA_44G_4KV_mean` | 12.38 GiB | 2,424,112 | 13.37 | 3.2% | 0/5 | 0/5 |
| `GQA_44G_4KV_cluster` | 12.38 GiB | 6,643 | 7.15 | 4.1% | 0/5 | 0/5 |
| `GQA_44G_2KV_mean` | 6.19 GiB | 19,229,626 | 15.27 | 0.1% | 0/5 | 0/5 |
| `GQA_44G_2KV_cluster` | 6.19 GiB | 191,938 | 10.83 | 0.2% | 0/5 | 0/5 |

## Stage 2 & Stage 3 distillation (single RTX 5060 Ti 16 GB)

Because teacher (7.77 GiB) and student (~7.6 GiB) do not both fit in 16 GB VRAM during training, local runs cache top-32 teacher logprobs (+ tail probability mass) offline at `seq_len=4096`, then train with BF16 LoRA, MLP-checkpointed loop sources, chunked `lm_head` backward, and `AdamW8bit`. Stage 3 adds UltraChat 200K, OpenThoughts-114k, varied multi-needle retrieval, and assistant/answer token weighting (`4x` on assistant turns, `8x` on retrieval answers).

| Run | KV @ 512K (`q4_0`) | Steps / Data | Train KL | 16K PPL | NIAH 8K | NIAH 16K | NIAH 32K | Chat OK? |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `tierC_10G_loopshare_8KV_chat` (S2) | 5.68 GiB (4.4x cut) | 30 / 491K tok | 3.05 -> 0.30 | 20.76 | 4/5 | 2/5* | 2/4* | Yes |
| **`tierC_8KV_v2` (S3)** | **5.68 GiB (4.4x cut)** | +50 / +819K tok (chat+ret) | 0.25 -> 0.13 | 19.08 | **5/5** | **4/5** | **3/4** | Yes |
| `tierA_11G_W2048_8KV` (S2) | 6.26 GiB (4.0x cut) | 80 / 1.3M tok | 0.21 -> 0.08-0.12 | 22.50 | 1/5 | 0/5 | 0/4 | Yes |
| `tierA_11G_W2048_8KV_chat` (S2) | 6.26 GiB (4.0x cut) | 30 / 491K tok | 0.15 -> 0.09-0.14 | 25.74 | 1/5 | 0/5 | 0/4 | Yes |
| `tierD_11G_4KV` (S2, 8->4 KV) | 3.13 GiB (7.9x cut) | 80 / 1.3M tok | 6.71 -> 0.34-0.78 | 25.93 | 0/5 | 0/5 | 0/4 | `<think>` loop |
| `tierC_10G_loopshare_4KV_chat` (S2) | 2.84 GiB (8.7x cut) | 60 / 983K tok | 9.71 -> 0.55-0.91 | 37.13 | 0/5 | 0/5 | 0/4 | `<think>` loop |
| `tierD_11G_2KV` (S2, 8->2 KV) | 1.57 GiB (15.8x cut) | 80 / 1.3M tok | 11.8 -> 4.78-5.10 | 1,410 | 0/5 | 0/5 | 0/4 | No |

*\*In Stage 2 `tierC_10G_loopshare_8KV_chat`, 13/14 needles matched at least the first 3-4 digits (all 5 misses at 16K/32K got the right passkey prefix). Stage 3 `tierC_8KV_v2` moved exact 6/6 retrieval from 8/14 to 12/14.*

## Exported checkpoints

- `checkpoints/tierC_8KV_v2/` (`7.77 GiB` `model.safetensors`, `5.68 GiB` KV @ 512K `q4_0`). Fits 12 GB laptops at 512K (or 8 GB at ~400K).
- `checkpoints/tierC_10G_loopshare_8KV_chat/` (`7.77 GiB`, Stage 2 checkpoint, verified clean reload and coding output).
- `checkpoints/tierC_10G_loopshare_4KV_chat/` (`7.64 GiB`, `num_key_value_heads=4`, `2.84 GiB` KV @ 512K `q4_0`, 701 MiB BF16 measured at 32K). Reloads cleanly, but still needs more chat/reasoning distillation to fix `<think></think>` collapse. `tierC_4KV_v2` is currently running on Stage 3 data.

## Repo layout

- `src/hybrid_kv.py`: `HybridKVConfig`, `HybridSlidingCache` (bounded cache, `seen_tokens` fix, loop-KV sharing), `patch_nanbeige_hybrid_kv`, and exact activation-clustered GQA merging (`8->4` and `8->2`).
- `scripts/profile_stage1.py`: parity check, 44-slot KL/NIAH sensitivity profiling, loop-KV sharing sensitivity, Tier A-E benchmarks.
- `scripts/distill_stage2.py`: offline top-K teacher cache self-distillation (Stage 2).
- `scripts/distill_stage3.py`: chat-weighted distillation with UltraChat, OpenThoughts, multi-needle retrieval, and warm-start support (Stage 3).
- `scripts/distill_h100.py`: DDP-ready H100 online full-vocab KL trainer for 50M-500M token runs (`--tier 8kv | 4kv | 2kv`).
- `scripts/eval_final.py` & `scripts/eval_coherent_kl.py`: side-by-side NIAH/multi-needle/qualitative eval and single-file held-out KL eval.
- `patches/llama_cpp_nanbeige_hybrid_kv.patch`: reference patch for `llama.cpp` `src/models/nanbeige.cpp` to read `sliding_window` and `sliding_window_pattern` (GQA 4/2 already works in stock `llama.cpp`).
- `results/`: JSON reports and logs.
