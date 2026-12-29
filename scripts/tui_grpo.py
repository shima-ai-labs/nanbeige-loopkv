#!/usr/bin/env python3
"""Minimal zero-dep live TUI monitor for local Stage 3B LoRA-GRPO."""
import json
import subprocess
import sys
import time
from pathlib import Path

STATE_PATH = Path("/home/alfi/Active/Nanbeige4.3-3B-SlidingKV/results/stage3b_local/grpo/state.json")
TRACES_DIR = Path("/home/alfi/Active/Nanbeige4.3-3B-SlidingKV/results/stage3b_local/grpo/rollout_traces")
LOG_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else None

RESET = "\033[0m"
BOLD = "\033[1m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
DIM = "\033[2m"


def gpu_line() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
             "--format=csv,noheader"],
            text=True, timeout=3,
        ).strip()
        return out
    except Exception as e:
        return f"nvidia-smi error: {e}"


def render() -> str:
    lines = [
        f"{BOLD}{CYAN}╔══ Tamaki-3B Phase 3B LoRA-GRPO (Local BF16) ══╗{RESET}",
        f"{BOLD}GPU:{RESET} {gpu_line()}",
        "",
    ]
    if STATE_PATH.exists():
        try:
            st = json.loads(STATE_PATH.read_text())
            step = st.get("step", 0)
            tok = st.get("rollout_tokens", 0)
            tgt = st.get("target_rollout_tokens", 6_000_000)
            pct = 100.0 * tok / max(1, tgt)
            bar_w = 28
            filled = int(bar_w * min(1.0, tok / max(1, tgt)))
            bar = "█" * filled + "░" * (bar_w - filled)
            lines.append(
                f"{BOLD}Step:{RESET} {GREEN}{step}{RESET}  "
                f"{BOLD}Tokens:{RESET} {tok/1e6:.2f}M / {tgt/1e6:.2f}M  "
                f"[{CYAN}{bar}{RESET}] {pct:.1f}%"
            )
            hist = st.get("history", [])[-4:]
            if hist:
                lines.append("")
                lines.append(f"{BOLD}{'step':>4}  {'kind':<4}  {'tok':>7}  {'reward':>11}  {'corr':>4}  {'fmt':>4}  {'KL':>6}  {'tok/s':>5}  {'peak':>5}{RESET}")
                for h in hist:
                    lines.append(
                        f"{h.get('step',0):>4}  {str(h.get('kind','?')):<4}  "
                        f"+{h.get('step_rollout_tokens', h.get('gen_tokens', 0))/1000:>5.1f}K  "
                        f"{h.get('avg_reward', h.get('reward_mean', 0)):>+5.2f}±{h.get('reward_std', 0):.2f}  "
                        f"{100*h.get('correct_rate', 0):>3.0f}%  "
                        f"{100*h.get('format_rate', 0):>3.0f}%  "
                        f"{h.get('kl', 0):>6.4f}  "
                        f"{h.get('gen_tok_s', h.get('tok_s', 0)):>5.0f}  "
                        f"{h.get('peak_gib', 0):>4.1f}G"
                    )
        except Exception as e:
            lines.append(f"{YELLOW}state.json read warning: {e}{RESET}")
    else:
        lines.append(f"{DIM}waiting for state.json...{RESET}")

    if TRACES_DIR.exists():
        try:
            tfiles = sorted(TRACES_DIR.glob("step_*.jsonl"))
            if tfiles:
                latest_t = tfiles[-1]
                rows = [json.loads(l) for l in latest_t.read_text(errors="replace").splitlines() if l.strip()]
                if rows:
                    best = max(rows, key=lambda r: float(r.get("reward", -9.0)))
                    tail_txt = " ".join(str(best.get("text_tail", "")).replace("\n", " ").split())[-140:]
                    q_txt = " ".join(str(best.get("prompt_preview", "")).replace("\n", " ").split())[:90]
                    ok_s = f"{GREEN}OK{RESET}" if best.get("correct") else f"{YELLOW}MISS{RESET}"
                    lines.append("")
                    lines.append(
                        f"{BOLD}{CYAN}── latest rollout ({latest_t.stem}, g={best.get('g')}, "
                        f"{best.get('response_tokens')} tok, r={best.get('reward',0):+.2f}, {ok_s}) ──{RESET}"
                    )
                    lines.append(f"{DIM}Q: {q_txt}{RESET}")
                    lines.append(f"A: …{tail_txt}")
        except Exception:
            pass

    if LOG_PATH and LOG_PATH.exists():
        try:
            tail = LOG_PATH.read_text(errors="replace").splitlines()[-4:]
            lines.append("")
            lines.append(f"{BOLD}{DIM}── log tail ──{RESET}")
            for ln in tail:
                lines.append(ln[:110])
        except Exception:
            pass
    lines.append("")
    lines.append(f"{DIM}refresh 2s · {time.strftime('%H:%M:%S %Z', time.localtime())} · ctrl+c to close{RESET}")
    return "\n".join(lines)


def main() -> None:
    try:
        while True:
            sys.stdout.write("\033[H\033[2J" + render() + "\n")
            sys.stdout.flush()
            time.sleep(2.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
