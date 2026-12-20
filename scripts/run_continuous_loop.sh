#!/usr/bin/env bash
set -uo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ROOT="/home/alfi/Active/Nanbeige4.3-3B-SlidingKV"
PY="conda run --no-capture-output -n mle-corpus python3 -u"
MAX_ROUNDS="${1:-40}"

cd "$ROOT"

for ((i=0; i<MAX_ROUNDS; i++)); do
  echo "========================================================"
  echo "  Continuous distillation loop iteration $((i+1)) / $MAX_ROUNDS  ($(date -u))"
  echo "========================================================"

  $PY "$ROOT/scripts/distill_continuous.py" --n-seqs 200 --seq-len 4096 --topk 32 --grad-accum 4 \
    2>&1 | tee -a "$ROOT/results/run.log"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    echo "[WARN] Round failed with rc=$rc; sleeping 60s before retry..."
    sleep 60
    continue
  fi

  # Commit and push metrics/progress after every completed iteration!
  git add results/state.json results/PROGRESS.md results/rounds/ 2>/dev/null || true
  if ! git diff --cached --quiet; then
    RNUM=$(python3 -c 'import json; print(json.load(open("results/state.json"))["next_round"] - 1)')
    git commit -m "Distillation round ${RNUM}: local continuous distillation metrics"
    git push origin main || echo "[WARN] git push failed; will retry next round"
  fi
done

echo "=== Continuous distillation loop finished ($MAX_ROUNDS iterations) ==="
