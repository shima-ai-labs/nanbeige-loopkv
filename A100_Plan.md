# A100 250M Online Self-Distillation Run Plan

Status: prepared and locally smoke-tested; **not launched yet**.
Goal: run 250M tokens of full-parameter online self-distillation on the `10G_loopshare_8KV` config first, compare against the local 1.57M-token research run, then decide whether to continue toward 500M.

Lium: $100 account credit, valid on any GPU until **2027-03-21**.

## Run spec

- **Config:** `10G_loopshare_8KV` — 10 unique global KV slots, 23 sliding slots (`W=4096`, `S=16`), 11 loop-KV shared readers; 5.68 GiB KV at 512K `q4_0`.
- **Teacher:** frozen stock `Nanbeige/Nanbeige4.3-3B` (full attention, BF16).
- **Student:** fresh from stock (or auto-resume), full-parameter trunk, embeddings + `lm_head` frozen.
- **Loss:** exact online full-vocab KL, chunked `lm_chunk=256`; `ce_weight=0.10`; `hidden_cos_weight=0.10`.
- **Sequence:** `seq_len=8192`, `grad_accum=8` → 65,536 tokens/step.
- **Target:** 250,000,000 tokens → **3,815 optimizer steps**.
- **Optimizer:** PyTorch 2.11 `torch.optim.Muon` (FP32 master weights + FP32 momentum, `adjust_lr_fn="match_rms_adamw"`, `momentum=0.95`, `ns_steps=5`, `weight_decay=0.01`) on all 2D trunk params + FP32-master `AdamW` (`weight_decay=0.0`) on RMSNorms; `lr=5e-5`, warmup 5% of steps, cosine to 0.1× peak, clip norm 1.0 (in FP32). (Avoids BF16 AdamW zero-rounding where 63.1% of trunk weights lose `5e-5` updates.)
- **Data mix (research v2):** 20% packed short docs (UltraChat / OpenThoughts / OpenCodeReasoning), 15% packed FineWeb-Edu, 20% multi-needle retrieval, 25% variable-tracking chains, 20% frequent-key counting. Prefetched in chunks of 32 sequences (background thread, resumable offsets).
- **Attention:** compiled block-sparse `flex_attention` for sliding+sink layers with preflight check (dense fallback if unavailable); GQA causal SDPA for global layers; source-layer checkpointing.
- **Checkpoints:** every 100 steps (~1h) to `checkpoints/step_XXXXXXX/` with BF16 model, CPU optimizer state, data state; `max_to_keep=2`; auto-resume via `--resume`.
- **Final output:** full evaluation (`coherent_16k` KL/top-1, NIAH 8/16/32K, Multi-Needle 16K, var-tracking 16K, frequent-key 16K, qualitative) + clean HF-format `final_model/`.

Estimated VRAM: ~44.9 GiB static (teacher BF16 7.8 + student BF16 7.8 + BF16 grads 5.9 + FP32 master 11.7 + FP32 Muon momentum 11.7) + activations/flex/lm_chunk → fits A100 80GB comfortably.
Estimated time/cost: ~35–50h depending on A100 throughput and data/prefetch overlap; ~$23–33 at $0.65/h secure (`noble-raven-f2` A100-SXM4-80GB), well inside the $100 credit.

## Lium setup

- **GPU:** 1× A100 80GB **secure** (avoid spot for a 2-day run). Good nodes from `lium ls`:
  - `noble-matrix-94` — $0.87/GPU·h, 80GB, 118GB RAM, 887GB disk, ~5 Gbps, US secure
  - `noble-eagle-eb` — $0.87/GPU·h, same class
  - `cosmic-lion-08` — $0.81/GPU·h, 216GB RAM, 135GB disk (disk is tighter with 2 checkpoints + HF cache)
  - `eager-lion-4c` — $0.70/GPU·h, Germany, 63GB RAM, 208GB disk (cheapest secure; RAM tighter for optimizer save)
- **Image/template:** PyTorch 2.11 / CUDA 12.8 (Lium template `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel`, needs `flex_attention`); install `transformers datasets safetensors accelerate huggingface_hub` if missing.
- **Local API key:** not configured yet (`lium balance` fails). Run:
  ```bash
  lium init --api-key <your_lium_api_key>
  ```
- **Before rent:** push `main` (code includes `scripts/distill_a100.py`, `scripts/run_a100.sh`, flex attention patches, research data builders).
- **Pod command idea** (bounded job via SDK/CLI or `lium up --no-ssh`):
  ```bash
  git clone https://github.com/shima-ai-labs/nanbeige-loopkv.git /workspace/repo
  cd /workspace/repo
  bash scripts/run_a100.sh /workspace/nanbeige_a100_250M
  ```
  Use Lium `min_ram_gb>=100`, `min_disk_gb>=500`, `min_download_mbps>=500`, `max_price_per_gpu_hour<=1.0`, a secure A100 node, budget ~$40-45, deadline ~55-60h.
- **Copy back:** `scripts/run_a100.sh` creates `/workspace/a100_results.tar` containing `final_model/`, `eval_final.json`, `train.log`, `trainer_state.json` (~8.4GB). Set Lium download limit ≥9GB; also copy `eval_final.json` and `train.log` separately as small files.

## Verification done locally

- Tiny reference + synthetic data end-to-end smoke:
  - fresh 4-step run with `flex` attention preflight OK;
  - stop at step 2, resume from step 2 to step 4: steps 3–4 losses identical to uninterrupted run and final weights **max diff 0.0**;
  - `max_to_keep=2` retained step 2 and step 4;
  - `final_model/` exported and reloadable.
- Research v2 offline round 0–1 data/recipe tested on the 5060 Ti (1.57M tokens: coherent 16K KL 1.0717, NIAH 14/14, var 4/4, freq 0/4).
- 3B teacher/student components validated on the 5060 Ti for flex attention, source-layer checkpointing, and memory probes; A100 memory estimated from those measurements.

## Still to verify locally before renting

1. `ResearchSource` prefetcher with real tokenizer for one chunk at `seq_len=8192` (and snapshot/resume at a chunk boundary).
2. Final evaluation path (`eval_round` + teacher coherent logprobs) on a real checkpoint shape if time permits.
3. `scripts/run_a100.sh` tar/output path dry-run.
4. Confirm Lium template image imports `torch 2.11` + `transformers/datasets/safetensors`; script's flex preflight will abort/fallback if flex fails on A100.
5. Push `main` and obtain Lium API key.

## Evaluation baseline / success criteria

Compare 250M A100 run against:
- research v2 local round 1 (1.57M tokens): coherent 16K KL **1.0717**, top-1 71.5%, NIAH 5/5, 5/5, 4/4, MN 3/3, var 4/4, freq 0/4.
- old `10G_loopshare_8KV` (6.23M tokens, W=2048): KL **1.19**, top-1 70.1%, RULER 8.3 / 30.6 / 5.6%.

Success: coherent KL clearly below 1.0, freq-key > 0/4, var-tracking and NIAH/MN retained, JSON/XML still valid. If the curve improves through 250M, consider a 500M continuation using the remaining credit.
