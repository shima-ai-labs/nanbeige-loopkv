#!/usr/bin/env bash
set -uo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ROOT="/home/alfi/Active/Nanbeige4.3-3B-SlidingKV"
PY="conda run --no-capture-output -n mle-corpus python3 -u"
SCRIPT="$ROOT/scripts/distill_stage2.py"
LOGS="$ROOT/results"

TOP11_COMB="1,2,6,8,9,10,11,15,30,38,39"
BEST_LOOPSHARE="24:2,26:4,27:5,28:6,29:7,30:8,31:9,32:10,33:11,34:12,35:13"

echo "=== [1/3] tierC_10G_loopshare_8KV (chat-aware, 5.68G@512K, 16 global passes) ==="
$PY "$SCRIPT" \
  --name tierC_10G_loopshare_8KV_chat \
  --global-slots "$TOP11_COMB" \
  --shared-kv "$BEST_LOOPSHARE" \
  --window-size 2048 \
  --sink-tokens 16 \
  --gqa-kv 8 \
  --seq-len 4096 \
  --n-train-seqs 120 \
  --topk 32 \
  --epochs 1 \
  --grad-accum 4 \
  --lr 1.0e-4 \
  --lora-r 32 \
  --lora-mlp \
  --ce-weight 0.05 \
  --long-range-weight 1.5 \
  --eval-32k \
  --skip-before-eval \
  --save-checkpoint \
  2>&1 | tee "$LOGS/stage2b_tierC_8KV.log" || echo "[WARN] 2b-1 failed"

echo "=== [2/3] tierA_11G_W2048_8KV_chat (standard SWA, 6.26G@512K, drop-in GGUF) ==="
$PY "$SCRIPT" \
  --name tierA_11G_W2048_8KV_chat \
  --global-slots "$TOP11_COMB" \
  --window-size 2048 \
  --sink-tokens 16 \
  --gqa-kv 8 \
  --seq-len 4096 \
  --n-train-seqs 120 \
  --topk 32 \
  --epochs 1 \
  --grad-accum 4 \
  --lr 1.0e-4 \
  --lora-r 32 \
  --lora-mlp \
  --ce-weight 0.05 \
  --long-range-weight 1.5 \
  --eval-32k \
  --skip-before-eval \
  --save-checkpoint \
  2>&1 | tee "$LOGS/stage2b_tierA_8KV.log" || echo "[WARN] 2b-2 failed"

echo "=== [3/3] tierC_10G_loopshare_4KV_chat (2.88G@512K — 8GB laptop @ FULL 512K!) ==="
$PY "$SCRIPT" \
  --name tierC_10G_loopshare_4KV_chat \
  --global-slots "$TOP11_COMB" \
  --shared-kv "$BEST_LOOPSHARE" \
  --window-size 2048 \
  --sink-tokens 16 \
  --gqa-kv 4 \
  --gqa-method cluster_act \
  --seq-len 4096 \
  --n-train-seqs 120 \
  --topk 32 \
  --epochs 2 \
  --grad-accum 4 \
  --lr 2.0e-4 \
  --lora-r 32 \
  --lora-mlp \
  --ce-weight 0.08 \
  --long-range-weight 1.5 \
  --eval-32k \
  --skip-before-eval \
  --save-checkpoint \
  2>&1 | tee "$LOGS/stage2b_tierC_4KV.log" || echo "[WARN] 2b-3 failed"

echo "=== ALL STAGE 2b RUNS COMPLETE ==="
