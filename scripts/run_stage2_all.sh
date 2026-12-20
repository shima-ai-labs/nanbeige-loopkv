#!/usr/bin/env bash
set -uo pipefail

ROOT="/home/alfi/Active/Nanbeige4.3-3B-SlidingKV"
PY="conda run --no-capture-output -n mle-corpus python3 -u"
SCRIPT="$ROOT/scripts/distill_stage2.py"
LOGS="$ROOT/results"

TOP11_COMB="1,2,6,8,9,10,11,15,30,38,39"
BEST_LOOPSHARE="24:2,26:4,27:5,28:6,29:7,30:8,31:9,32:10,33:11,34:12,35:13"

echo "=== [1/4] tierA_11G_W2048_8KV (standard SWA, 12GB@512K / 8GB@384K) ==="
$PY "$SCRIPT" \
  --name tierA_11G_W2048_8KV \
  --global-slots "$TOP11_COMB" \
  --window-size 2048 \
  --sink-tokens 16 \
  --gqa-kv 8 \
  --seq-len 4096 \
  --n-train-seqs 160 \
  --topk 32 \
  --epochs 2 \
  --grad-accum 4 \
  --lr 1.5e-4 \
  --lora-r 32 \
  --lora-mlp \
  --ce-weight 0.05 \
  --long-range-weight 1.5 \
  --eval-32k \
  --skip-before-eval \
  --save-checkpoint \
  2>&1 | tee "$LOGS/stage2_tierA_11G_W2048_8KV.log" || echo "[WARN] Run 1 failed"

echo "=== [2/4] tierC_10G_loopshare_8KV (loop-KV sharing breakthrough, 5.68G@512K) ==="
$PY "$SCRIPT" \
  --name tierC_10G_loopshare_8KV \
  --global-slots "$TOP11_COMB" \
  --shared-kv "$BEST_LOOPSHARE" \
  --window-size 2048 \
  --sink-tokens 16 \
  --gqa-kv 8 \
  --seq-len 4096 \
  --n-train-seqs 160 \
  --topk 32 \
  --epochs 2 \
  --grad-accum 4 \
  --lr 1.5e-4 \
  --lora-r 32 \
  --lora-mlp \
  --ce-weight 0.05 \
  --long-range-weight 1.5 \
  --eval-32k \
  --skip-before-eval \
  --save-checkpoint \
  2>&1 | tee "$LOGS/stage2_tierC_10G_loopshare_8KV.log" || echo "[WARN] Run 2 failed"

echo "=== [3/4] tierD_11G_4KV (8GB@512K standard GGUF-native, 3.13G@512K) ==="
$PY "$SCRIPT" \
  --name tierD_11G_4KV \
  --global-slots "$TOP11_COMB" \
  --window-size 2048 \
  --sink-tokens 16 \
  --gqa-kv 4 \
  --gqa-method cluster_act \
  --seq-len 4096 \
  --n-train-seqs 160 \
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
  2>&1 | tee "$LOGS/stage2_tierD_11G_4KV.log" || echo "[WARN] Run 3 failed"

echo "=== [4/4] tierD_11G_2KV (4GB laptop moonshot, 1.57G@512K — smaller than Glimmer!) ==="
$PY "$SCRIPT" \
  --name tierD_11G_2KV \
  --global-slots "$TOP11_COMB" \
  --window-size 2048 \
  --sink-tokens 16 \
  --gqa-kv 2 \
  --gqa-method cluster_act \
  --seq-len 4096 \
  --n-train-seqs 160 \
  --topk 32 \
  --epochs 2 \
  --grad-accum 4 \
  --lr 2.5e-4 \
  --lora-r 32 \
  --lora-mlp \
  --ce-weight 0.10 \
  --long-range-weight 1.5 \
  --eval-32k \
  --skip-before-eval \
  --save-checkpoint \
  2>&1 | tee "$LOGS/stage2_tierD_11G_2KV.log" || echo "[WARN] Run 4 failed"

echo "=== ALL STAGE 2 RUNS COMPLETE ==="
