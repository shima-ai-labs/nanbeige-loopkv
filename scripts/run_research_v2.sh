#!/usr/bin/env bash
set -uo pipefail
source /home/alfi/miniforge3/etc/profile.d/conda.sh 2>/dev/null || true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
ROOT="/mnt/active/Nanbeige4.3-3B-SlidingKV"
cd "$ROOT" || exit 1
mkdir -p results/research_v2
LOG="results/research_v2/run.log"
exec >> "$LOG" 2>&1
echo "=== [research_v2] start $(date -u) ==="
PY="/home/alfi/miniforge3/envs/mle-corpus/bin/python"
"$PY" -u scripts/distill_research_v2.py \
  --n-seqs 128 --seq-len 6144 --window-size 4096 --sink-tokens 16 \
  --topk 32 --grad-accum 4 \
  --lora-attn-r 160 --lora-mlp-r 48 \
  --lr-base 6e-5 --lr-lora 1.5e-4 --round-decay 0.92 --ce-weight 0.10 \
  --eval-every 1 --rounds 0 \
  --tag research_8KV_W4096 "$@"
