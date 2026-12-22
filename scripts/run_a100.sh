#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-/workspace/nanbeige_a100_250M}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p "$OUT"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-/workspace/hf}"
export HF_HUB_ENABLE_HF_TRANSFER=0

PY="${PYTHON:-python3}"

# Install missing runtime deps if the pod image does not ship them.
"$PY" - <<'PY'
import importlib.util as u, subprocess, sys
need = [("transformers", "transformers"), ("datasets", "datasets"),
        ("safetensors", "safetensors"), ("accelerate", "accelerate"),
        ("huggingface_hub", "huggingface_hub")]
missing = [pkg for mod, pkg in need if u.find_spec(mod) is None]
if missing:
    print("installing missing:", missing, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, flush=True)
PY

HF_ARGS=()
if [ -n "${HF_REPO:-}" ]; then
  HF_ARGS+=(--hf-repo "$HF_REPO")
  if [ -n "${HF_PATH_PREFIX:-}" ]; then
    HF_ARGS+=(--hf-path-prefix "$HF_PATH_PREFIX")
  fi
fi

echo "=== [a100] start $(date -u) ==="
"$PY" -u scripts/distill_a100.py \
  --reference Nanbeige/Nanbeige4.3-3B \
  --data research \
  --kv-preset 10G_loopshare_8KV \
  --seq-len 8192 \
  --window-size 4096 \
  --sink-tokens 16 \
  --target-tokens 250000000 \
  --grad-accum 8 \
  --optimizer muon \
  --lr 5e-5 \
  --weight-decay 0.01 \
  --warmup-frac 0.05 \
  --ce-weight 0.10 \
  --hidden-cos-weight 0.10 \
  --lm-chunk 1024 \
  --ckpt-every 2 \
  --analytic-kl \
  --compile-mlp-norm \
  --teacher-micro-batch 4 \
  --save-every-steps 100 \
  --max-to-keep 2 \
  --log-every-steps 1 \
  --chunk-seqs 32 \
  --attn-mode auto \
  --resume \
  "${HF_ARGS[@]}" \
  --tag a100_8KV_W4096_250M \
  --out-dir "$OUT" 2>&1 | tee -a "$OUT/train.log"

if [ -f "$OUT/eval_final.json" ] && [ -d "$OUT/final_model" ]; then
  tar -C "$OUT" -cf /workspace/a100_results.tar final_model eval_final.json train.log trainer_state.json
  ls -lh /workspace/a100_results.tar
fi
echo "=== [a100] done $(date -u) ==="
