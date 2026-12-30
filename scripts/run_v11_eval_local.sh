#!/usr/bin/env bash
# Local $0 eval suite for Tamaki-3B v1.1 (OPD step1400 -> 2ep agentic SFT -> GRPO step80, W=4096, sink=2048).
# Runs sequentially on local RTX 5060 Ti (16GB), WITHOUT expandable_segments (CUDA-graph safe):
#   1. RULER 32K / 64K / 128K
#   2. GPQA-Diamond 198 @16K (B=4, temp=0.6, top_p=0.95, top_k=20)
#   3. AIME-2026 30 @48K (B=2, temp=0.6, top_p=0.95, top_k=20, resumable)

set -euo pipefail
unset PYTORCH_CUDA_ALLOC_CONF

REPO_DIR="/home/alfi/Active/Nanbeige4.3-3B-SlidingKV"
CKPT="${CKPT:-$REPO_DIR/results/v11_final_step80/Tamaki-3B-v1.1-GRPO-step80/final_model}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/results/v11_eval}"
HF_TOK_FILE="${HF_TOK_FILE:-$HOME/.cache/huggingface/token}"
WAKE_BLOCK="${WAKE_BLOCK:-block:01a2abd3-1d78-76a2-8800-7da0cc9fd8a1}"

cd "$REPO_DIR"
mkdir -p "$OUT_DIR"

echo "[$(TZ=Asia/Jakarta date '+%Y-%m-%d %H:%M:%S WIB')] === v1.1 LOCAL EVAL START ==="
echo "CKPT=$CKPT"
echo "OUT_DIR=$OUT_DIR"

echo "[$(TZ=Asia/Jakarta date '+%Y-%m-%d %H:%M:%S WIB')] --- 1/3: RULER 32K / 64K / 128K ---"
python3 -u scripts/stage2_longcot_diag.py \
  --model-dir "$CKPT" \
  --out "$OUT_DIR/ruler_32_64_128k.json" \
  --hf-token-file "$HF_TOK_FILE" \
  --ruler-lens 32768,65536,131072 \
  --ruler-trials 2 \
  --skip-gpqa

echo "[$(TZ=Asia/Jakarta date '+%Y-%m-%d %H:%M:%S WIB')] --- 2/3: GPQA-198 @16K (B=4) ---"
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
python3 -u scripts/eval_aime_local.py \
  --ckpt "$CKPT" \
  --out "$OUT_DIR/aime30_48k.json" \
  --batch-size 2 \
  --max-tokens 49152 \
  --temperature 0.6 \
  --top-p 0.95 \
  --top-k 20 \
  --resume

TS="$(TZ=Asia/Jakarta date '+%Y-%m-%d %H:%M:%S WIB')"
echo "[$TS] === v1.1 LOCAL EVAL ALL DONE ==="
rex send -b "$WAKE_BLOCK" "Tamaki-3B v1.1 local eval suite (RULER 32/64/128K, GPQA-198 @16K, AIME-30 @48K) finished at $TS. Please inspect results/v11_eval/ and summarize." >/dev/null 2>&1 || true
sleep 0.4
rex send-key -b "$WAKE_BLOCK" enter >/dev/null 2>&1 || true
