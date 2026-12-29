#!/usr/bin/env bash
# Zero-token watcher for BOTH runs:
#   1. Cloud A100 zesty-hawk-fd (Tamaki-3B v1.1 OPD)
#   2. Local RTX 5060 Ti (PID in results/swe_rl_local/train.pid, SWE GRPO)
# Logs a compact WIB status every 15 minutes and wakes the parent Rex pane
# ONLY when either run finishes, exits/crashes, or Lium balance < $5.00.

set -u

REPO_DIR="/home/alfi/Active/Nanbeige4.3-3B-SlidingKV"
WAKE_BLOCK="${WAKE_BLOCK:-block:01a2abd3-1d78-76a2-8800-7da0cc9fd8a1}"
INTERVAL="${INTERVAL:-900}"
LOG="/tmp/watch_dual_runs.log"

NOTIFIED_LOCAL=0
NOTIFIED_CLOUD=0
NOTIFIED_LOWBAL=0

wake_agy() {
  local msg="$1"
  echo "[$(TZ=Asia/Jakarta date '+%Y-%m-%d %H:%M:%S WIB')] WAKE -> $msg" >> "$LOG"
  rex send -b "$WAKE_BLOCK" "$msg" >/dev/null 2>&1 || true
  sleep 0.4
  rex send-key -b "$WAKE_BLOCK" enter >/dev/null 2>&1 || true
}

cd "$REPO_DIR" || exit 1
echo "[$(TZ=Asia/Jakarta date '+%Y-%m-%d %H:%M:%S WIB')] watcher started (wake_block=$WAKE_BLOCK, interval=${INTERVAL}s)" >> "$LOG"

while true; do
  TS="$(TZ=Asia/Jakarta date '+%Y-%m-%d %H:%M:%S WIB')"

  # --- Check Local SWE GRPO ---
  LOCAL_PID="$(cat results/swe_rl_local/train.pid 2>/dev/null || echo "")"
  LOCAL_LAST="$(grep -E '^\[swe-rl\]\s+[0-9]+/' results/swe_rl_local/train.log 2>/dev/null | tail -n 1 || echo "starting")"
  LOCAL_ALIVE=0
  if [ -n "$LOCAL_PID" ] && kill -0 "$LOCAL_PID" 2>/dev/null; then
    LOCAL_ALIVE=1
  fi

  # --- Check Cloud A100 + Balance ---
  BAL_RAW="$(lium balance 2>/dev/null | grep -oE '[0-9]+\.[0-9]+' | head -n 1 || echo "")"
  POD_LINE="$(lium ps 2>/dev/null | grep 'zesty-hawk-fd' || echo "")"
  CLOUD_LINE="$(lium exec zesty-hawk-fd 'bash -lc "pgrep -af stage3_opd >/dev/null && echo ALIVE || echo DEAD; grep -E \"\[s3\] step\" /root/opd_v11/train.log | tail -n 1"' 2>/dev/null | tr '\n' ' ' || echo "SSH_ERR")"

  echo "[$TS] bal=\$${BAL_RAW:-?} | local_alive=$LOCAL_ALIVE ($LOCAL_LAST) | cloud=$POD_LINE | $CLOUD_LINE" >> "$LOG"

  # Wake triggers
  if [ "$LOCAL_ALIVE" -eq 0 ] && [ "$NOTIFIED_LOCAL" -eq 0 ]; then
    NOTIFIED_LOCAL=1
    wake_agy "Local SWE GRPO (PID ${LOCAL_PID:-?}) has finished or exited at $TS. Last line: $LOCAL_LAST. Please inspect results/swe_rl_local/train.log and run eval on data/swe_rl_tasks/eval_tasks.jsonl."
  fi

  if [ -z "$POD_LINE" ] && [ "$NOTIFIED_CLOUD" -eq 0 ]; then
    NOTIFIED_CLOUD=1
    wake_agy "ALERT: Cloud pod zesty-hawk-fd is no longer RUNNING in lium ps at $TS (possible preemption or finish). Balance: \$${BAL_RAW:-?}. Please check lium ps and HF rolling backup."
  elif echo "$CLOUD_LINE" | grep -q "DEAD" && [ "$NOTIFIED_CLOUD" -eq 0 ]; then
    NOTIFIED_CLOUD=1
    wake_agy "Cloud stage3_opd.py on zesty-hawk-fd has finished or exited at $TS. Balance: \$${BAL_RAW:-?}. Please inspect /root/opd_v11/train.log."
  fi

  if [ -n "$BAL_RAW" ] && [ "$NOTIFIED_LOWBAL" -eq 0 ]; then
    LOW="$(python3 -c "print(1 if float('$BAL_RAW') < 5.0 else 0)" 2>/dev/null || echo 0)"
    if [ "$LOW" -eq 1 ]; then
      NOTIFIED_LOWBAL=1
      wake_agy "ALERT: Lium balance dropped below \$5.00 (\$${BAL_RAW}) at $TS. Please check zesty-hawk-fd spend and decide whether to stop for final evals."
    fi
  fi

  # Exit cleanly once both jobs have been reported done
  if [ "$NOTIFIED_LOCAL" -eq 1 ] && [ "$NOTIFIED_CLOUD" -eq 1 ]; then
    echo "[$TS] both jobs finished/reported; watcher exiting." >> "$LOG"
    exit 0
  fi

  sleep "$INTERVAL"
done
