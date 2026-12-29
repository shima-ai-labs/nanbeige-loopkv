#!/usr/bin/env bash
# Unified post-OPD pipeline for Tamaki-3B v1.1 on zesty-hawk-fd (A100 80GB).
# Run ORDER (locked in 2026-12-29):
#   1. ~6.4M tok (2 ep) agentic_fix_sft.jsonl LoRA r=32, W=4096, sink=2048 -> merge
#      (fixes XML tool calls + noisy-dump loops BEFORE GRPO re-calibrates closing/boxing)
#   2. 15M generated tok stage3_grpo.py termination polish, LoRA r=32, W=4096, sink=2048 -> merge
#   3. Full eval suite (GPQA-198 @16K, AIME-30 @48K, RULER 32K/64K/128K) if balance permits
#
# Usage (on pod, inside repo root):
#   DRY_RUN=1 bash scripts/run_v11_post_opd.sh     # print commands only
#   bash scripts/run_v11_post_opd.sh               # execute pipeline
#
# IMPORTANT: After launching on zesty-hawk-fd, reprompt opencode pane
# (block:01a2bda6-c3d6-74fc-83c4-678f2be3063c) to watch the active stage
# and reset /tmp/watch_dual_runs_state.sh so it does not fire false PROC_DEAD alerts.

set -euo pipefail

DRY_RUN="${DRY_RUN:-0}"
OPD_FINAL="${OPD_FINAL:-/root/opd_v11/final_model}"
AGENTIC_DATA="${AGENTIC_DATA:-data/agentic_fix_sft.jsonl}"
AGENTIC_OUT="${AGENTIC_OUT:-/root/v11_agentic_sft}"
AGENTIC_EPOCHS="${AGENTIC_EPOCHS:-2}"         # 2 ep * 3.21M = ~6.4M tok (~$0.40 on A100)
GRPO_OUT="${GRPO_OUT:-/root/v11_grpo_15m}"
GRPO_TOKENS="${GRPO_TOKENS:-15000000}"        # ~$4.50-$6.00 (~8-11h on A100)
EVAL_OUT="${EVAL_OUT:-/root/v11_eval}"
HF_REPO="${HF_REPO:-alfiwillianz/KVLoop}"
REFERENCE="${REFERENCE:-/workspace/teacher}"

run_cmd() {
  echo "[v11-post] $*"
  if [ "$DRY_RUN" = "1" ]; then
    return 0
  fi
  "$@"
}

if [ "$DRY_RUN" != "1" ] && [ ! -d "$OPD_FINAL" ]; then
  echo "ERROR: OPD_FINAL not found: $OPD_FINAL" >&2
  exit 1
fi
if [ "$DRY_RUN" != "1" ] && [ ! -f "$AGENTIC_DATA" ]; then
  echo "ERROR: AGENTIC_DATA not found: $AGENTIC_DATA (scp data/agentic_fix_sft.jsonl first)" >&2
  exit 1
fi

echo "=== STEP 1: Agentic XML Tool-Use SFT (${AGENTIC_EPOCHS} ep, W=4096, sink=2048) ==="
run_cmd env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 -u scripts/train_agentic_lora_local.py \
    --init-model "$OPD_FINAL" \
    --data "$AGENTIC_DATA" \
    --out-dir "$AGENTIC_OUT" \
    --kv-preset 10G_loopshare_8KV \
    --seq-len 12288 \
    --window-size 4096 \
    --sink-tokens 2048 \
    --lora-rank 32 \
    --lora-alpha 64.0 \
    --epochs "$AGENTIC_EPOCHS" \
    --grad-accum 4 \
    --lr 3e-5 \
    --weight-decay 0.01 \
    --warmup-frac 0.08 \
    --lm-chunk 512 \
    --ckpt-every 1 \
    --save-every-steps 50 \
    --seed 2028

echo "=== STEP 2: GRPO Termination Polish (${GRPO_TOKENS} tok, W=4096, sink=2048) ==="
run_cmd env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 -u scripts/stage3_grpo.py \
    --reference "$REFERENCE" \
    --init-model "${AGENTIC_OUT}/final_model" \
    --out-dir "$GRPO_OUT" \
    --results-dir "${GRPO_OUT}/results" \
    --kv-preset 10G_loopshare_8KV \
    --window-size 4096 \
    --sink-tokens 2048 \
    --prompt-max 1024 \
    --train-seq-len 13312 \
    --max-new-tokens 12000 \
    --group-size 8 \
    --rollout-batch-size 8 \
    --temperature 0.8 \
    --top-p 0.95 \
    --top-k 20 \
    --lora-rank 32 \
    --lora-alpha 64.0 \
    --beta 0.03 \
    --clip-eps 0.2 \
    --lr 2e-5 \
    --weight-decay 0.0 \
    --inner-epochs 1 \
    --ckpt-every 1 \
    --lm-chunk 1024 \
    --grad-clip 1.0 \
    --target-rollout-tokens "$GRPO_TOKENS" \
    --warmup-steps 5 \
    --max-minutes 720 \
    --save-every-steps 20 \
    --max-to-keep 2 \
    --max-scanned 5000 \
    --merge-final \
    --hf-repo "$HF_REPO" \
    --hf-path-prefix Tamaki-3B-v1.1-GRPO \
    --seed 2026

echo "=== STEP 3: Cloud Eval Suite (run on pod if Lium balance >= \$3.50, else pull locally) ==="
echo "[v11-post] Ready: ${GRPO_OUT}/final_model"
echo "[v11-post] Run GPQA-198 @16K, AIME-30 @48K, RULER 32K/64K/128K -> ${EVAL_OUT}"
echo "[v11-post] DONE."
