#!/usr/bin/env bash
set -euo pipefail
unset PYTORCH_CUDA_ALLOC_CONF
export TOKENIZERS_PARALLELISM=false

OUT_DIR=/home/alfi/Active/Nanbeige4.3-3B-SlidingKV/results/tamaki_v1_eval
MODEL=/home/alfi/Active/Nanbeige4.3-3B-SlidingKV/results/stage3b_local/grpo/final_model
TRUNC70="5,8,12,18,24,25,27,31,32,36,41,42,45,47,48,50,55,56,59,61,63,64,67,69,72,76,79,82,85,88,89,90,91,93,95,97,98,103,108,110,112,115,119,121,126,127,128,130,132,139,142,143,145,147,152,155,159,162,163,166,173,175,178,179,183,185,187,190,196,197"

echo "[queue] waiting for AIME PID=449509 to finish..."
while kill -0 "449509" 2>/dev/null; do
  sleep 60
done

echo "[queue] Pass 1/2: GPQA @64K B=2 (70 items) at $(date '+%Y-%m-%d %H:%M:%S %Z')"
python3 -u /home/alfi/Active/Nanbeige4.3-3B-SlidingKV/scripts/eval_gpqa_rescue.py \
  --ckpt "$MODEL" \
  --out "$OUT_DIR/gpqa_rescue_64k_local.json" \
  --hf-token-file /home/alfi/.cache/huggingface/token \
  --batch-size 2 \
  --max-tokens 65536 \
  --enable-thinking \
  --temperature 0.6 \
  --top-p 0.95 \
  --top-k 20 \
  --seed 202601 \
  --only-idxs "$TRUNC70"

REM128=$(python3 -c "import json; d=json.load(open('$OUT_DIR/gpqa_rescue_64k_local.json')); print(','.join(str(r['idx']) for r in d['details'] if r['truncated']))")
echo "[queue] Pass 2/2: GPQA @128K B=1 on remaining truncated idxs=[$REM128] at $(date '+%Y-%m-%d %H:%M:%S %Z')"
if [ -n "$REM128" ]; then
  python3 -u /home/alfi/Active/Nanbeige4.3-3B-SlidingKV/scripts/eval_gpqa_rescue.py \
    --ckpt "$MODEL" \
    --out "$OUT_DIR/gpqa_rescue_128k_local.json" \
    --hf-token-file /home/alfi/.cache/huggingface/token \
    --batch-size 1 \
    --max-tokens 131072 \
    --enable-thinking \
    --temperature 0.6 \
    --top-p 0.95 \
    --top-k 20 \
    --seed 202601 \
    --only-idxs "$REM128"
fi

python3 - <<'PY'
import json
from pathlib import Path
out_dir = Path("/home/alfi/Active/Nanbeige4.3-3B-SlidingKV/results/tamaki_v1_eval")
base = json.loads((out_dir / "gpqa198_16k_merged.json").read_text())
by_idx = {r["idx"]: r for r in base["details"]}
for fn in ("gpqa_rescue_64k_local.json", "gpqa_rescue_128k_local.json"):
    p = out_dir / fn
    if p.exists():
        for r in json.loads(p.read_text())["details"]:
            by_idx[r["idx"]] = r
det = [by_idx[i] for i in sorted(by_idx)]
c = sum(r["ok"] for r in det)
tr = sum(r["truncated"] for r in det)
fin = [r for r in det if not r["truncated"]]
fo = sum(r["ok"] for r in fin)
out = dict(base)
out.update({"max_tokens": 131072, "done": len(det), "total": 198, "correct": c, "acc": c/len(det), "truncated": tr, "details": det})
(out_dir / "gpqa198_128k_final.json").write_text(json.dumps(out, indent=2))
print(f"[queue] FINAL GPQA-198 @128K: raw={c}/198 ({100*c/198:.2f}%) | fin={fo}/{len(fin)} ({100*fo/max(1,len(fin)):.2f}%) | trunc={tr}/198 ({100*tr/198:.1f}%)")
PY
echo "[queue] ALL GPQA 2-PASS DONE at $(date '+%Y-%m-%d %H:%M:%S %Z')"
