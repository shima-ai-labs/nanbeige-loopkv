#!/usr/bin/env bash
# Stage 3 entrypoint: local smoke gate first, then the gated A100 pipeline.
#
# Usage:
#   STAGE3_MODE=local  bash scripts/run_stage3.sh [OUT_DIR]     # local 5060 Ti pilot
#   STAGE3_MODE=a100   bash scripts/run_stage3.sh [OUT_DIR]     # rented A100 80GB
#
# Environment:
#   HF_REPO       (optional) Hugging Face repo for rolling/final uploads.
#   HF_PATH_PREFIX (optional) path prefix inside HF_REPO.
#   STAGE3_INIT   (optional) local/HF init model path; defaults to the S2 v2 final model.
#   STAGE3_SKIP_EVAL=1 to skip the expensive benchmark legs.
#   STAGE3_SKIP_3B=1 to skip Phase 3B.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="${STAGE3_MODE:-a100}"
OUT="${1:-/workspace/nanbeige_s3}"
LOCAL_OUT="${STAGE3_OUT:-/tmp/nanbeige_s3_local}"
export STAGE3_OUT="$OUT"
PY="${PYTHON:-python3}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export HF_HUB_ENABLE_HF_TRANSFER=0
if [[ -z "${HF_TOKEN:-}" && -f /root/.hf_token ]]; then
  export HF_TOKEN="$(cat /root/.hf_token)"
fi

mkdir -p "$OUT" "$OUT/results/stage3"

# ---------------------------------------------------------------------------
# Dependency preflight (fails fast on missing modules)
# ---------------------------------------------------------------------------
"$PY" - <<'PYCODE'
import importlib.util, subprocess, sys
need = [
    ("transformers", "transformers"), ("datasets", "datasets"),
    ("safetensors", "safetensors"), ("accelerate", "accelerate"),
    ("huggingface_hub", "huggingface_hub"), ("sympy", "sympy"),
]
missing = [pkg for mod, pkg in need if importlib.util.find_spec(mod) is None]
if missing:
    print("installing missing:", missing, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
PYCODE

if [[ "$MODE" != "local" ]]; then
  export HF_HUB_ENABLE_HF_TRANSFER=1
  export HF_HUB_DISABLE_XET=1
  "$PY" - <<'PYCODE'
import importlib.util, subprocess, sys
for mod, pkg in (("bitsandbytes", "bitsandbytes"), ("hf_transfer", "hf_transfer")):
    if importlib.util.find_spec(mod) is None:
        print(f"installing missing: {pkg}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
PYCODE
fi

# ---------------------------------------------------------------------------
# Local pilot gate (must pass before renting)
# ---------------------------------------------------------------------------
if [[ "$MODE" == "local" ]]; then
  echo "=== [stage3-local] unit tests + dry data + tiny OPD smoke ==="
  "$PY" -u tests/test_kl.py || exit 1
  "$PY" -u tests/test_reward.py || exit 1
  "$PY" -u tests/test_grpo.py || exit 1

  "$PY" -u scripts/stage3_data.py \
    --reference checkpoints/Tamaki-3B-preview \
    --synthetic-only --n-prompts 4 --n-replay 2 --n-mmlu 2 \
    --out "$LOCAL_OUT/data_dry.json" || exit 1

  # Tiny synthetic Nanbeige model (2 layers x 2 loops) for end-to-end OPD smoke.
  "$PY" - <<'PYCODE'
from pathlib import Path
import shutil, sys, torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

root = Path("checkpoints/Tamaki-3B-preview")
out = Path("/tmp/nanbeige_s3_tiny")
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
cfg = AutoConfig.from_pretrained(root, trust_remote_code=True)
cfg.num_hidden_layers = 2
cfg.num_loops = 2
cfg.hidden_size = 128
cfg.intermediate_size = 256
cfg.num_attention_heads = 4
cfg.num_key_value_heads = 2
cfg.head_dim = 32
cfg.max_position_embeddings = 4096
cfg.sliding_window = 512
cfg.sliding_window_sink_tokens = 16
cfg.skip_loop_final_norm = False
cfg.torch_dtype = torch.float32
model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
model = model.to("cpu", torch.float32)
cfg.save_pretrained(out)
tok = AutoTokenizer.from_pretrained(root, use_fast=False, trust_remote_code=True)
tok.save_pretrained(out)
save_file(model.state_dict(), str(out / "model.safetensors"), metadata={"format": "pt"})
for name in ("modeling_nanbeige.py", "configuration_nanbeige.py", "chat_template.jinja"):
    src = root / name
    if src.exists():
        shutil.copy2(src, out / name)
print("tiny model saved to", out)
PYCODE
  if [[ $? -ne 0 ]]; then
    echo "tiny model build failed" >&2
    exit 1
  fi

  # OPD smoke: 4 steps, synthetic data only, tiny model, seq_len 512, 4K is not
  # feasible on a 5060 Ti with a 3B teacher+student pair.
  "$PY" -u scripts/stage3_opd.py \
    --reference /tmp/nanbeige_s3_tiny \
    --init-model /tmp/nanbeige_s3_tiny \
    --out-dir "$LOCAL_OUT/opd_smoke" \
    --kv-preset tiny \
    --seq-len 512 --window-size 256 --sink-tokens 16 \
    --target-onpolicy-tokens 4096 --stop-at-onpolicy-tokens 4096 \
    --steps-per-cycle 2 --prompts-per-cycle 2 --samples-per-prompt 2 \
    --grad-accum 2 --teacher-micro-batch 1 --ckpt-every 1 \
    --lm-chunk 128 --save-every-steps 2 --max-to-keep 1 \
    --synthetic-only --no-hf-upload --no-save-optimizer \
    --max-minutes 10 --allow-dense-fallback \
    --prompt-min 16 --prompt-max 64 --replay-min-tok 32 --replay-max-tok 256 \
    --max-rollouts 4 --gate-onpolicy-tokens 999999 \
    --no-abort-high-trunc --no-abort-on-kl-gate \
    || exit 1

  # GRPO smoke: 1 step, tiny model, group size 2, LoRA r=4, max_new 32.
  "$PY" -u scripts/stage3_grpo.py \
    --reference /tmp/nanbeige_s3_tiny \
    --init-model /tmp/nanbeige_s3_tiny \
    --out-dir "$LOCAL_OUT/grpo_smoke" \
    --results-dir "$LOCAL_OUT/grpo_smoke/results" \
    --kv-preset tiny --window-size 256 --sink-tokens 16 \
    --prompt-max 64 --train-seq-len 512 --max-new-tokens 32 \
    --group-size 2 --lora-rank 4 --lora-alpha 8 --lr 3e-5 \
    --max-steps 1 --target-rollout-tokens 0 --synthetic-only --math-ratio 0.5 \
    --max-minutes 10 --save-every-steps 1 --max-to-keep 1 \
    --no-merge-final --no-hf-upload --allow-dense-fallback \
    || exit 1

  echo "=== [stage3-local] pilot gate PASSED ==="
  exit 0
fi

# ---------------------------------------------------------------------------
# A100 mode
# ---------------------------------------------------------------------------
if [[ "$MODE" != "a100" ]]; then
  echo "unknown STAGE3_MODE=$MODE" >&2
  exit 1
fi

echo "=== [stage3-a100] start $(date -u) ==="
mkdir -p "$OUT"

# 1) Resolve the S2 v2 init model (local path or HF snapshot).
HF_PATH_PREFIX="${HF_PATH_PREFIX:-10G_loopshare_8KV_S2v2}"
INIT_DIR="${STAGE3_INIT:-}"
if [[ -z "$INIT_DIR" ]]; then
  "$PY" - <<'PYCODE'
from pathlib import Path
import os, sys
from huggingface_hub import snapshot_download

repo = os.environ.get("HF_REPO", "alfiwillianz/KVLoop")
prefix = os.environ.get("HF_PATH_PREFIX", "10G_loopshare_8KV_S2v2")
out = Path(os.environ.get("STAGE3_OUT", "/workspace/nanbeige_s3")) / "init"
out.mkdir(parents=True, exist_ok=True)
path = snapshot_download(
    repo_id=repo,
    allow_patterns=[f"{prefix}/final_model/*"],
    local_dir=str(out),
)
print("init_model_dir:", path, flush=True)
PYCODE
  INIT_DIR="$OUT/init/$HF_PATH_PREFIX/final_model"
fi
if [[ ! -d "$INIT_DIR" ]]; then
  echo "init model dir not found: $INIT_DIR" >&2
  exit 1
fi
echo "init model: $INIT_DIR"

# 2) Phase 3A chunk to 6M on-policy tokens; 2M is a health/trend gate only.
"$PY" -u scripts/stage3_opd.py \
  --reference "${STAGE3_REFERENCE:-Nanbeige/Nanbeige4.3-3B}" \
  --init-model "$INIT_DIR" \
  --out-dir "$OUT" \
  --kv-preset 10G_loopshare_8KV \
  --seq-len 16384 --window-size 4096 --sink-tokens 256 \
  --response-max 8192 \
  --target-onpolicy-tokens 12000000 --stop-at-onpolicy-tokens 6000000 \
  --replay-ratio 0.20 \
  --steps-per-cycle 6 --prompts-per-cycle 16 --samples-per-prompt 1 --rollout-batch-size 16 \
  --grad-accum 2 --teacher-micro-batch 2 --ckpt-every 1 --lm-chunk 1024 \
  --lr 2e-6 --warmup-frac 0.10 --weight-decay 0.01 --muon-momentum 0.0 --ce-weight 0.10 \
  --rkl-top-k 64 --rkl-fkl-weight 0.20 \
  --answer-weight 2.0 --trunc-weight 0.0 --unclosed-weight 0.25 \
  --mask-term-tokens --mask-rep-tails \
  --temperature 0.8 --top-p 0.95 --top-k 20 \
  --save-every-steps 50 --max-to-keep 2 \
  --max-minutes 660 --max-scanned 2500 \
  --gate-onpolicy-tokens 2000000 --gate-kl-min-improvement 0.08 --gate-name 2m_health \
  --abort-high-trunc --no-abort-on-kl-gate \
  --hf-repo "${HF_REPO:-alfiwillianz/KVLoop}" \
  --hf-path-prefix 10G_loopshare_8KV_S3 \
  --results-dir "$OUT/results/stage3" \
  2>&1 | tee -a "$OUT/train.log"
OPD2M_RC=${PIPESTATUS[0]}
if [[ "$OPD2M_RC" -eq 3 ]]; then
  echo "=== [stage3-a100] 2M health gate ABORTED (trainer gate) ==="
  exit 3
elif [[ "$OPD2M_RC" -ne 0 ]]; then
  echo "=== [stage3-a100] Phase 3A 2M health chunk failed rc=$OPD2M_RC ==="
  exit "$OPD2M_RC"
fi

# Resolve the latest checkpoint (Phase 3A 6M chunk does not export final_model).
EVAL_CKPT="$("$PY" - "$OUT" <<'PYCODE'
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
from distill_a100 import find_latest_checkpoint
out = Path(sys.argv[1])
ck = find_latest_checkpoint(out)
print(ck if ck else "")
PYCODE
)"
if [[ -z "$EVAL_CKPT" || ! -d "$EVAL_CKPT" ]]; then
  echo "could not resolve latest 2M checkpoint under $OUT/checkpoints" >&2
  exit 1
fi
echo "6M eval checkpoint: $EVAL_CKPT"

# 3) GPQA-32 eval at 6M for the real gate.
if [[ -z "${STAGE3_SKIP_EVAL:-}" ]]; then
  "$PY" -u scripts/stage2_longcot_diag.py \
    --model-dir "$EVAL_CKPT" \
    --out "$OUT/results/stage3/gpqa32_6m.json" \
    --hf-token-file /root/.hf_token \
    --gpqa-limit 32 --gpqa-max-tokens 16384 --ruler-lens "" --ruler-trials 1 \
    2>&1 | tee -a "$OUT/results/stage3/gpqa32_6m.log"
fi
# Gate decision (finished accuracy <= 68% AND truncation down < 5 points => abort).
"$PY" - "$OUT/results/stage3/gpqa32_6m.json" <<'PYCODE'
import json, sys
from pathlib import Path

cur = json.loads(Path(sys.argv[1]).read_text())
gpqa = cur.get("gpqa", {})
fin = gpqa.get("finished_acc", 0.0)
trunc = gpqa.get("trunc_rate", 1.0)
base_path = Path("results/a100_s2v2/diag_after_s2v2.json")
if base_path.exists():
    base = json.loads(base_path.read_text()).get("gpqa", {})
    base_trunc = base.get("trunc_rate", 0.34375)
else:
    # Fallback baseline from STAGE3_PLAN.md (S2 v2 GPQA-32 diag).
    base_trunc = 0.34375
if fin <= 0.68 and (base_trunc - trunc) < 0.05:
    print(f"GATE FAIL: finished_acc={fin:.3f} trunc_delta={base_trunc-trunc:.3f}")
    sys.exit(3)
print(f"GATE PASS: finished_acc={fin:.3f} trunc_delta={base_trunc-trunc:.3f}")
PYCODE
GATE_RC=$?
if [[ "$GATE_RC" -ne 0 ]]; then
  echo "=== [stage3-a100] 6M GPQA gate FAILED ==="
  exit 3
fi

# 4) Resume Phase 3A to 12M on-policy tokens.
"$PY" -u scripts/stage3_opd.py \
  --reference "${STAGE3_REFERENCE:-Nanbeige/Nanbeige4.3-3B}" \
  --init-model "$INIT_DIR" \
  --out-dir "$OUT" \
  --kv-preset 10G_loopshare_8KV \
  --seq-len 16384 --window-size 4096 --sink-tokens 256 \
  --response-max 14272 \
  --target-onpolicy-tokens 12000000 --stop-at-onpolicy-tokens 0 \
  --replay-ratio 0.20 \
  --steps-per-cycle 6 --prompts-per-cycle 16 --samples-per-prompt 1 --rollout-batch-size 16 \
  --grad-accum 2 --teacher-micro-batch 2 --ckpt-every 1 --lm-chunk 1024 \
  --lr 2e-6 --warmup-frac 0.10 --weight-decay 0.01 --muon-momentum 0.0 --ce-weight 0.10 \
  --rkl-top-k 64 --rkl-fkl-weight 0.20 \
  --answer-weight 2.0 --trunc-weight 0.0 --unclosed-weight 0.25 \
  --mask-term-tokens --mask-rep-tails \
  --temperature 0.8 --top-p 0.95 --top-k 20 \
  --save-every-steps 50 --max-to-keep 2 \
  --max-minutes 660 --max-scanned 2500 \
  --gate-onpolicy-tokens 2000000 --gate-kl-min-improvement 0.08 --gate-name 2m_health \
  --abort-high-trunc --no-abort-on-kl-gate \
  --resume \
  --hf-repo "${HF_REPO:-alfiwillianz/KVLoop}" \
  --hf-path-prefix 10G_loopshare_8KV_S3 \
  --results-dir "$OUT/results/stage3" \
  2>&1 | tee -a "$OUT/train.log"
OPD12M_RC=${PIPESTATUS[0]}
if [[ "$OPD12M_RC" -eq 3 ]]; then
  echo "=== [stage3-a100] 12M gate ABORTED (trainer gate) ==="
  exit 3
elif [[ "$OPD12M_RC" -ne 0 ]]; then
  echo "=== [stage3-a100] Phase 3A 12M run failed rc=$OPD12M_RC ==="
  exit "$OPD12M_RC"
fi

# 5) Milestone evals: GPQA-198 @16K + AIME-30 @48K + RULER diag.
MILESTONE_CKPT="$OUT/final_model"
if [[ ! -d "$MILESTONE_CKPT" ]]; then
  MILESTONE_CKPT="$("$PY" - "$OUT" <<'PYCODE'
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
from distill_a100 import find_latest_checkpoint
out = Path(sys.argv[1])
ck = find_latest_checkpoint(out)
print(ck if ck else "")
PYCODE
)"
fi
if [[ -z "$MILESTONE_CKPT" || ! -d "$MILESTONE_CKPT" ]]; then
  echo "could not resolve milestone checkpoint (final_model or latest step)" >&2
  exit 1
fi
echo "milestone eval checkpoint: $MILESTONE_CKPT"
if [[ -z "${STAGE3_SKIP_EVAL:-}" ]]; then
  "$PY" -u scripts/eval_full_card.py \
    --ckpt "$MILESTONE_CKPT" \
    --out-dir "$OUT/results/stage3/milestone" \
    --benches gpqa_diamond,aime_2026 \
    --temperature 0.6 --top-p 0.95 --top-k 20 \
    --gpqa-max-tokens 16384 --gpqa-batch-size 24 \
    --aime-max-tokens 49152 --aime-batch-size 8 \
    2>&1 | tee -a "$OUT/results/stage3/milestone.log"

  "$PY" -u scripts/stage2_longcot_diag.py \
    --model-dir "$MILESTONE_CKPT" \
    --out "$OUT/results/stage3/ruler_diag.json" \
    --hf-token-file /root/.hf_token \
    --gpqa-limit 0 --ruler-lens "32768,65536" --ruler-trials 5 --skip-gpqa \
    2>&1 | tee -a "$OUT/results/stage3/ruler_diag.log"
fi

# Milestone gate: GPQA finished >= 72% OR AIME finished >= 75%, RULER not regressed.
"$PY" - "$OUT/results/stage3/milestone/summary.json" "$OUT/results/stage3/ruler_diag.json" <<'PYCODE'
import json, sys
from pathlib import Path

s = json.loads(Path(sys.argv[1]).read_text())
r = json.loads(Path(sys.argv[2]).read_text())
gpqa_fin = (s.get("gpqa_diamond", {}).get("finished_correct", 0) /
            max(1, s.get("gpqa_diamond", {}).get("finished", 1)))
aime_fin = (s.get("aime_2026", {}).get("finished_correct", 0) /
            max(1, s.get("aime_2026", {}).get("finished", 1)))
base_ruler_path = Path("results/a100_s2v2/diag_after_s2v2.json")
if base_ruler_path.exists():
    base_ruler = json.loads(base_ruler_path.read_text())
    base_ruler_avg = sum(
        base_ruler.get("ruler_exact", {}).get(str(k), {}).get("avg", 0)
        for k in (32768, 65536)
    ) / 2.0
else:
    # Fallback baseline from STAGE3_PLAN.md (S2 v2 RULER diag @32K/64K).
    base_ruler_avg = (1.0 + 0.8333333333333334) / 2.0
cur_ruler_avg = sum(
    r.get("ruler_exact", {}).get(str(k), {}).get("avg", 0)
    for k in (32768, 65536)
) / 2.0
ok = (gpqa_fin >= 0.72 or aime_fin >= 0.75) and cur_ruler_avg >= base_ruler_avg - 0.05
print(
    f"gpqa_fin={gpqa_fin:.3f} aime_fin={aime_fin:.3f} "
    f"ruler_avg={cur_ruler_avg:.3f} (baseline={base_ruler_avg:.3f}) gate={'PASS' if ok else 'FAIL'}"
)
sys.exit(0 if ok else 3)
PYCODE
MILESTONE_RC=$?
if [[ "$MILESTONE_RC" -ne 0 ]]; then
  echo "=== [stage3-a100] 12M milestone gate FAILED ==="
  exit 3
fi

# 6) Phase 3B (gated LoRA-GRPO) only if the milestone gate passed.
if [[ -z "${STAGE3_SKIP_3B:-}" ]]; then
  "$PY" -u scripts/stage3_grpo.py \
    --reference "${STAGE3_REFERENCE:-Nanbeige/Nanbeige4.3-3B}" \
    --init-model "$MILESTONE_CKPT" \
    --out-dir "$OUT/grpo" \
    --results-dir "$OUT/results/stage3/grpo" \
    --kv-preset 10G_loopshare_8KV \
    --window-size 4096 --sink-tokens 256 \
    --prompt-max 1024 --train-seq-len 13312 --max-new-tokens 12000 \
    --group-size 8 --temperature 0.8 --top-p 0.95 --top-k 20 \
    --lora-rank 32 --lora-alpha 64 --beta 0.03 --clip-eps 0.2 \
    --lr 3e-5 --weight-decay 0.0 --inner-epochs 1 \
    --ckpt-every 1 --lm-chunk 512 --grad-clip 1.0 \
    --target-rollout-tokens 6000000 \
    --max-steps 0 --warmup-steps 5 --max-minutes 420 \
    --save-every-steps 20 --max-to-keep 2 \
    --max-scanned 2000 --mmlu-rows 300 --math-ratio 0.70 \
    --hf-repo "${HF_REPO:-alfiwillianz/KVLoop}" \
    --hf-path-prefix 10G_loopshare_8KV_S3_GRPO \
    2>&1 | tee -a "$OUT/results/stage3/grpo/train.log"
  GRPO_RC=${PIPESTATUS[0]}
  if [[ "$GRPO_RC" -ne 0 ]]; then
    echo "=== [stage3-a100] Phase 3B failed rc=$GRPO_RC ==="
    exit "$GRPO_RC"
  fi
fi

# 7) Final results bundle.
tar -C "$OUT" -cf "$OUT/stage3_results.tar" \
  results/stage3 train.log
ls -lh "$OUT/stage3_results.tar"
echo "=== [stage3-a100] DONE $(date -u) ==="