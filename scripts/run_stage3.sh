#!/usr/bin/env bash
set -uo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ROOT="/home/alfi/Active/Nanbeige4.3-3B-SlidingKV"
PY="conda run --no-capture-output -n mle-corpus python3 -u"
SCRIPT="$ROOT/scripts/distill_stage3.py"
LOGS="$ROOT/results"

echo "=== [0/3] Build Stage 3 chat+reasoning+retrieval teacher cache (200x4096) ==="
$PY "$SCRIPT" --name cache --n-train-seqs 200 --seq-len 4096 --topk 32 --cache-only \
  2>&1 | tee "$LOGS/stage3_cache.log"

echo "=== [1/3] tierC_8KV_v2 (warm-start from tierC_10G_loopshare_8KV_chat, 50 steps) ==="
$PY "$SCRIPT" \
  --name tierC_8KV_v2 \
  --init-checkpoint "$ROOT/checkpoints/tierC_10G_loopshare_8KV_chat" \
  --gqa-kv 8 \
  --n-train-seqs 200 \
  --seq-len 4096 \
  --topk 32 \
  --epochs 1 \
  --grad-accum 4 \
  --lr 6.0e-5 \
  --lora-r 32 \
  --ce-weight 0.12 \
  2>&1 | tee "$LOGS/stage3_tierC_8KV_v2.log" || echo "[WARN] 3a failed"

echo "=== [2/3] tierC_4KV_v2 (warm-start from tierC_10G_loopshare_4KV_chat, 100 steps) ==="
$PY "$SCRIPT" \
  --name tierC_4KV_v2 \
  --init-checkpoint "$ROOT/checkpoints/tierC_10G_loopshare_4KV_chat" \
  --gqa-kv 4 \
  --train-kv-full \
  --n-train-seqs 200 \
  --seq-len 4096 \
  --topk 32 \
  --epochs 2 \
  --grad-accum 4 \
  --lr 1.5e-4 \
  --lora-r 32 \
  --ce-weight 0.15 \
  2>&1 | tee "$LOGS/stage3_tierC_4KV_v2.log" || echo "[WARN] 3b failed"

echo "=== [3/3] Final side-by-side eval ==="
$PY "$ROOT/scripts/eval_final.py" \
  2>&1 | tee "$LOGS/stage3_eval_final.log" || echo "[WARN] eval_final failed"

echo "=== ALL STAGE 3 RUNS COMPLETE ==="
