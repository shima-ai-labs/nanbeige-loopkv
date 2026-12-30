#!/usr/bin/env bash
# One-shot 15-minute check for BOTH runs:
#   1. Cloud A100 zesty-hawk-fd (Tamaki-3B v1.1 OPD)
#   2. Local RTX 5060 Ti (PID in results/swe_rl_local/train.pid, SWE GRPO)
# Appends a compact WIB status to /tmp/watch_dual_runs.log and wakes the main
# Rex pane ONLY when either run finishes/exits/preempts or balance < $5.00.

set -u

REPO_DIR="/home/alfi/Active/Nanbeige4.3-3B-SlidingKV"
WAKE_BLOCK="${WAKE_BLOCK:-block:01a2abd3-1d78-76a2-8800-7da0cc9fd8a1}"
LOG="/tmp/watch_dual_runs.log"
STATE_FILE="/tmp/watch_dual_runs_state.sh"
LOCK_FILE="/tmp/watch_dual_runs.lock"

LOCK_FD=9
exec 9>"$LOCK_FILE"
flock -n "$LOCK_FD" || exit 0

cd "$REPO_DIR" || exit 1

NOTIFIED_LOCAL=0
NOTIFIED_CLOUD=0
NOTIFIED_LOWBAL=0
if [ -f "$STATE_FILE" ]; then
  # shellcheck disable=SC1090
  . "$STATE_FILE"
fi

save_state() {
  local tmp="${STATE_FILE}.tmp.$$"
  printf 'NOTIFIED_LOCAL=%s\nNOTIFIED_CLOUD=%s\nNOTIFIED_LOWBAL=%s\n' \
    "$NOTIFIED_LOCAL" "$NOTIFIED_CLOUD" "$NOTIFIED_LOWBAL" > "$tmp"
  mv -f "$tmp" "$STATE_FILE"
}

wake_rex() {
  local msg="$1"
  if rex send -b "$WAKE_BLOCK" "$msg" >> "$LOG" 2>&1 \
      && sleep 0.4 \
      && rex send-key -b "$WAKE_BLOCK" enter >> "$LOG" 2>&1; then
    echo "[$TS] WAKE -> $msg" >> "$LOG"
    return 0
  fi
  echo "[$TS] WAKE FAILED -> $msg" >> "$LOG"
  return 1
}

TS="$(TZ=Asia/Jakarta date '+%Y-%m-%d %H:%M:%S WIB')"

# Confirm the shared watch log is readable.
if [ -r "$LOG" ]; then
  WATCH_LOG_STATUS="readable"
elif [ -e "$LOG" ]; then
  WATCH_LOG_STATUS="unreadable"
else
  WATCH_LOG_STATUS="missing"
fi

# --- Local SWE GRPO ---
LOCAL_PID="$(cat results/swe_rl_local/train.pid 2>/dev/null || echo "")"
LOCAL_LAST="$(grep -E '^\[swe-rl\]\s+[0-9]+/' results/swe_rl_local/train.log 2>/dev/null | tail -n 1 || echo "starting")"
LOCAL_ALIVE=0
if [ -n "$LOCAL_PID" ] && kill -0 "$LOCAL_PID" 2>/dev/null; then
  LOCAL_STATE="$(ps -p "$LOCAL_PID" -o stat= 2>/dev/null | tr -d ' ' || true)"
  LOCAL_CMD="$(tr '\0' ' ' < "/proc/$LOCAL_PID/cmdline" 2>/dev/null || true)"
  if [ -n "$LOCAL_STATE" ] && [ "${LOCAL_STATE#Z}" = "$LOCAL_STATE" ] \
      && printf '%s' "$LOCAL_CMD" | grep -q 'train_swe_rl.py'; then
    LOCAL_ALIVE=1
  fi
fi

# --- Cloud A100 + balance ---
BAL_OUT="$(lium balance 2>&1)"
BAL_RC=$?
BAL_RAW="$(printf '%s\n' "$BAL_OUT" | grep -oE '[0-9]+\.[0-9]+' | head -n 1 || true)"
if [ "$BAL_RC" -ne 0 ] || [ -z "$BAL_RAW" ]; then
  BAL_RAW=""
fi

PS_OUT="$(lium ps 2>&1)"
PS_RC=$?
POD_LINE="$(printf '%s\n' "$PS_OUT" | grep 'zesty-hawk-fd' || true)"
CLOUD_STATE="UNKNOWN"
CLOUD_LAST=""
if [ "$PS_RC" -ne 0 ]; then
  CLOUD_STATE="LIUM_PS_ERROR"
elif [ -z "$POD_LINE" ]; then
  CLOUD_STATE="PREEMPTED_OR_MISSING"
elif ! printf '%s\n' "$POD_LINE" | grep -q 'RUNNING'; then
  CLOUD_STATE="NOT_RUNNING"
else
  CLOUD_OUT="$(lium exec zesty-hawk-fd 'bash -lc "if ps -eo args= | grep -E \"^python3.*(stage3_opd|stage3_grpo|train_agentic_lora|eval_full_card)\" >/dev/null; then echo PROC_ALIVE; else echo PROC_DEAD; fi; grep -E \"\[s3b\] step|\[sft\] step|\[s3\] step|STEP |DONE\" /root/v11_post_opd.log 2>/dev/null | tail -n 1 || true"' 2>&1)"
  CLOUD_RC=$?
  CLOUD_LAST="$(printf '%s\n' "$CLOUD_OUT" | grep -E '\[s3b\] step|\[sft\] step|\[s3\] step|STEP |DONE' | tail -n 1 || true)"
  if [ "$CLOUD_RC" -ne 0 ]; then
    CLOUD_STATE="SSH_ERROR"
  elif printf '%s\n' "$CLOUD_OUT" | grep -q 'PROC_ALIVE'; then
    CLOUD_STATE="ALIVE"
  elif printf '%s\n' "$CLOUD_OUT" | grep -q 'PROC_DEAD'; then
    CLOUD_STATE="DEAD"
  else
    CLOUD_STATE="SSH_ERROR"
  fi
fi

STATUS_MSG="[$TS] STATUS | bal=\$${BAL_RAW:-?} | local_alive=$LOCAL_ALIVE ($LOCAL_LAST) | cloud=$POD_LINE | $CLOUD_STATE $CLOUD_LAST"
echo "[$TS] watch_log=$WATCH_LOG_STATUS | bal=\$${BAL_RAW:-?} | local_alive=$LOCAL_ALIVE ($LOCAL_LAST) | cloud=$POD_LINE | $CLOUD_STATE $CLOUD_LAST" >> "$LOG"

ALERT_MSGS=()
ALERT_FLAGS=()

# Re-arm job alerts when a restarted/new process or pod is observed alive.
if [ "$LOCAL_ALIVE" -eq 1 ]; then
  NOTIFIED_LOCAL=0
fi
if [ "$CLOUD_STATE" = "ALIVE" ]; then
  NOTIFIED_CLOUD=0
fi

if [ "$LOCAL_ALIVE" -eq 0 ] && [ "$NOTIFIED_LOCAL" -eq 0 ]; then
  ALERT_MSGS+=("Local SWE GRPO (PID ${LOCAL_PID:-?}) finished/exited at $TS. Last: $LOCAL_LAST")
  ALERT_FLAGS+=("LOCAL")
fi

if [ "$CLOUD_STATE" = "PREEMPTED_OR_MISSING" ] || [ "$CLOUD_STATE" = "NOT_RUNNING" ] || [ "$CLOUD_STATE" = "DEAD" ]; then
  if [ "$NOTIFIED_CLOUD" -eq 0 ]; then
    if [ "$CLOUD_STATE" = "DEAD" ]; then
      ALERT_MSGS+=("Cloud v1.1 pipeline on zesty-hawk-fd finished/exited at $TS. Balance: \$${BAL_RAW:-?}. Last: $CLOUD_LAST")
    else
      ALERT_MSGS+=("ALERT: Cloud pod zesty-hawk-fd is no longer RUNNING in lium ps at $TS ($CLOUD_STATE; possible preemption/finish). Balance: \$${BAL_RAW:-?}.")
    fi
    ALERT_FLAGS+=("CLOUD")
  fi
fi

# Re-arm the low-balance alert if funds were topped back up to >= $5.
if [ -n "$BAL_RAW" ] && [ "$NOTIFIED_LOWBAL" -eq 1 ]; then
  if python3 -c "import sys; sys.exit(0 if float('$BAL_RAW') >= 5.0 else 1)" 2>/dev/null; then
    NOTIFIED_LOWBAL=0
  fi
fi

if [ -n "$BAL_RAW" ] && [ "$NOTIFIED_LOWBAL" -eq 0 ]; then
  if python3 -c "import sys; sys.exit(0 if float('$BAL_RAW') < 5.0 else 1)" 2>/dev/null; then
    ALERT_MSGS+=("ALERT: Lium balance dropped below \$5.00 (\$${BAL_RAW}) at $TS. Check zesty-hawk-fd spend and decide whether to stop for final evals.")
    ALERT_FLAGS+=("LOWBAL")
  fi
fi

if [ "${#ALERT_MSGS[@]}" -gt 0 ]; then
  MSG="${ALERT_MSGS[0]}"
  for ((i = 1; i < ${#ALERT_MSGS[@]}; i++)); do
    MSG+=" | ${ALERT_MSGS[$i]}"
  done
  MSG="ALERT: $MSG || $STATUS_MSG"
  # Wake the pane only on actual alerts/completions to save AGY usage.
  if wake_rex "$MSG"; then
    for flag in "${ALERT_FLAGS[@]}"; do
      case "$flag" in
        LOCAL) NOTIFIED_LOCAL=1 ;;
        CLOUD) NOTIFIED_CLOUD=1 ;;
        LOWBAL) NOTIFIED_LOWBAL=1 ;;
      esac
    done
  fi
fi

save_state
exit 0
