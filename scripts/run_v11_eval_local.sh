#!/usr/bin/env bash
# Local $0 eval suite for Tamaki-3B v1.1 (OPD step1400 -> 2ep agentic SFT -> GRPO step80, W=4096, sink=2048).
# Runs sequentially on local RTX 5060 Ti (16GB):
#   1. RULER 32K / 64K / 128K (dynamic cache -> WITH expandable_segments:True)
#   2. GPQA-Diamond 198 @16K  (CUDA graphs   -> WITHOUT expandable_segments)
#   3. AIME-2026 30 @48K      (CUDA graphs   -> WITHOUT expandable_segments, resumable)

set -euo pipefail

REPO_DIR="/home/alfi/Active/Nanbeige4.3-3B-SlidingKV"
CKPT="${CKPT:-$REPO_DIR/results/v11_final_step80/Tamaki-3B-v1.1-GRPO-step80/final_model}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/results/v11_eval}"
HF_TOK_FILE="${HF_TOK_FILE:-$HOME/.cache/huggingface/token}"
WAKE_BLOCK="${WAKE_BLOCK:-block:01a2abd3-1d78-76a2-8800-7da0cc9fd8a1}"

cd "$REPO_DIR"
mkdir -p "$OUT_DIR"

on_exit() {
  local rc=$?
  local ts
  ts="$(TZ=Asia/Jakarta date '+%Y-%m-%d %H:%M:%S WIB')"
  if [ "$rc" -eq 0 ]; then
    echo "[$ts] === v11 LOCAL EVAL ALL DONE (rc=0) ==="
    rex send -b "$WAKE_BLOCK" "Tamaki-3B v1.1 local eval suite (RULER 32/64/128K, GPQA-198 @16K, AIME-30 @48K) finished cleanly at $ts. Inspect results/v11_eval/." >/dev/null 2>&1 || true
  else
    echo "[$ts] === v11 LOCAL EVAL FAILED (rc=$rc) ==="
    rex send -b "$WAKE_BLOCK" "ALERT: Tamaki-3B v1.1 local eval exited with rc=$rc at $ts. Check results/v11_eval/eval.log." >/dev/null 2>&1 || true
  fi
  sleep 0.4
  rex send-key -b "$WAKE_BLOCK" enter >/dev/null 2>&1 || true
}
trap on_exit EXIT

echo "[$(TZ=Asia/Jakarta date '+%Y-%m-%d %H:%M:%S WIB')] === v1.1 LOCAL EVAL START ==="
echo "CKPT=$CKPT"
echo "OUT_DIR=$OUT_DIR"

echo "[$(TZ=Asia/Jakarta date '+%Y-%m-%d %H:%M:%S WIB')] --- 1/3: RULER 32K / 64K / 128K ---"
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 -u scripts/stage2_longcot_diag.py \
    --model-dir "$CKPT" \
    --out "$OUT_DIR/ruler_32_64_128k.json" \
    --hf-token-file "$HF_TOK_FILE" \
    --ruler-lens 32768,65536,131072 \
    --ruler-trials 2 \
    --skip-gpqa

echo "[$(TZ=Asia/Jakarta date '+%Y-%m-%d %H:%M:%S WIB')] --- 2/3: GPQA-198 @16K (B=4) ---"
env -u PYTORCH_CUDA_ALLOC_CONF \
  python3 -u scripts/eval_gpqa_local.py \
    --ckpt "$CKPT" \
    --out "$OUT_DIR/gpqa198_16k.json" \
    --hf-token-file "$HF_TOK_FILE" \
    --batch-size 4 \
    --max-tokens 16384 \
    --enable-thinking \
    --temperature 0.6 \
    --top-p 0.95 \
    --top-k 20

echo "[$(TZ=Asia/Jakarta date '+%Y-%m-%d %H:%M:%S WIB')] --- 3/3: AIME-30 @48K (B=2) ---"
env -u PYTORCH_CUDA_ALLOC_CONF \
  python3 -u scripts/eval_aime_local.py \
    --ckpt "$CKPT" \
    --out "$OUT_DIR/aime30_48k.json" \
    --batch-size 2 \
    --max-tokens 49152 \
    --temperature 0.6 \
    --top-p 0.95 \
    --top-k 20 \
    --resume
