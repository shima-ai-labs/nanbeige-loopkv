#!/usr/bin/env bash
set -uo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ROOT="/home/alfi/Active/Nanbeige4.3-3B-SlidingKV"
PY="conda run --no-capture-output -n mle-corpus python3 -u"
SCRIPT="$ROOT/scripts/distill_chat.py"
LOGS="$ROOT/results"

echo "=== [0/2] Build chat+reasoning+retrieval teacher cache (200x4096) ==="
$PY "$SCRIPT" --name cache --n-train-seqs 200 --seq-len 4096 --topk 32 --cache-only \
  2>&1 | tee "$LOGS/chat_cache.log"

echo "=== [1/2] 10G_loopshare_8KV_v2 (warm-start from 10G_loopshare_8KV_chat) ==="
$PY "$SCRIPT" \
  --name 10G_loopshare_8KV_v2 \
  --init-checkpoint "$ROOT/checkpoints/10G_loopshare_8KV_chat" \
  --gqa-kv 8 \
  --n-train-seqs 200 \
  --seq-len 4096 \
  --topk 32 \
  --epochs 1 \
  --grad-accum 4 \
  --lr 6.0e-5 \
  --lora-r 32 \
  --ce-weight 0.12 \
  2>&1 | tee "$LOGS/chat_distill_8KV.log" || echo "[WARN] 8KV failed"

echo "=== [2/2] 10G_loopshare_4KV_v2 (warm-start from 10G_loopshare_4KV_chat, full KV) ==="
$PY "$SCRIPT" \
  --name 10G_loopshare_4KV_v2 \
  --init-checkpoint "$ROOT/checkpoints/10G_loopshare_4KV_chat" \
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
  2>&1 | tee "$LOGS/chat_distill_4KV.log" || echo "[WARN] 4KV failed"

echo "=== Chat distillation runs complete ==="
