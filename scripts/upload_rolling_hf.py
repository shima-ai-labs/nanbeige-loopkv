#!/usr/bin/env python3
"""Companion rolling HF checkpoint backup watcher for Stage 1 (or any run).

Watches `<out-dir>/checkpoints/step_*` and replaces a SINGLE HF subfolder
(`<prefix>/rolling_ckpt`) whenever a newer completed checkpoint appears.
Does not touch or interrupt the training process.

Features:
  - Hardlink-stages the latest completed checkpoint (0 extra disk bytes;
    safe even if the trainer prunes that checkpoint mid-upload).
  - Always skips intermediate steps if multiple accumulated, uploading only
    the newest completed step.
  - Excludes `optimizer.pt` by default (7.8G weights + trainer_state.json +
    train_tail.log) to keep uploads fast and repo history lean; pass
    --include-optimizer to also back up the full optimizer state.
  - Exits cleanly after `--target-pid` exits and the newest checkpoint is synced.
  - Never prints or logs the HF token.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Optional


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def find_latest_checkpoint(ckpt_root: Path) -> Optional[tuple[int, Path]]:
    if not ckpt_root.exists():
        return None
    best: Optional[tuple[int, Path]] = None
    for d in ckpt_root.iterdir():
        if not (d.is_dir() and re.fullmatch(r"step_\d+", d.name)):
            continue
        if (d / "model.safetensors").exists() and (d / "trainer_state.json").exists():
            st = int(d.name.split("_")[1])
            if best is None or st > best[0]:
                best = (st, d)
    return best


def stage_checkpoint(src: Path, stage_dir: Path, include_optimizer: bool, train_log: Path, tail_lines: int) -> None:
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if not item.is_file():
            continue
        if not include_optimizer and item.name == "optimizer.pt":
            continue
        os.link(item, stage_dir / item.name)
    if train_log.exists():
        try:
            lines = train_log.read_text(errors="replace").splitlines()
            (stage_dir / "train_tail.log").write_text("\n".join(lines[-tail_lines:]) + "\n")
        except Exception as e:
            print(f"[rolling-hf] WARNING: failed to snapshot train.log tail: {e}", flush=True)


def resolve_token(token_file: str) -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok and token_file and Path(token_file).exists():
        tok = Path(token_file).read_text().strip()
    if not tok:
        raise RuntimeError(f"No HF_TOKEN env var or readable token at {token_file!r}")
    return tok


def load_state(status_path: Path) -> tuple[int, int]:
    if not status_path.exists():
        return -1, 0
    try:
        d = json.loads(status_path.read_text())
        last_step = int(d["step"]) if (d.get("ok") and isinstance(d.get("step"), int)) else -1
        since_sq = int(d.get("uploads_since_squash", 0)) if isinstance(d.get("uploads_since_squash"), int) else 0
        return last_step, max(0, since_sq)
    except Exception:
        return -1, 0


def maybe_squash(api, repo: str, step: int, status_path: Path, payload: dict) -> int:
    t0 = time.perf_counter()
    try:
        print(f"[rolling-hf] squashing HF history for {repo} (step {step}) ...", flush=True)
        api.super_squash_history(
            repo_id=repo,
            repo_type="model",
            commit_message=f"Squash rolling backup history (step {step})",
        )
        dt = round(time.perf_counter() - t0, 1)
        payload["last_squashed_step"] = step
        payload["last_squash_sec"] = dt
        payload["uploads_since_squash"] = 0
        status_path.write_text(json.dumps(payload, indent=2))
        print(f"[rolling-hf] squash DONE in {dt}s", flush=True)
        return 0
    except Exception as e:
        payload["last_squash_error"] = str(e)
        status_path.write_text(json.dumps(payload, indent=2))
        print(f"[rolling-hf] WARNING: squash FAILED (backup still OK): {e}", flush=True)
        return int(payload.get("uploads_since_squash", 0))


def upload_once(api, repo: str, prefix: str, step: int, ckpt_dir: Path,
                stage_dir: Path, status_path: Path, include_optimizer: bool,
                train_log: Path, tail_lines: int,
                uploads_since_squash: int = 0, squash_every: int = 3,
                allow_squash: bool = True) -> tuple[bool, int]:
    t0 = time.perf_counter()
    try:
        stage_checkpoint(ckpt_dir, stage_dir, include_optimizer, train_log, tail_lines)
        total_bytes = sum(f.stat().st_size for f in stage_dir.iterdir() if f.is_file())
        print(
            f"[rolling-hf] uploading step_{step:07d} ({total_bytes/2**30:.2f} GiB) "
            f"-> {repo}/{prefix} ...",
            flush=True,
        )
        api.upload_folder(
            repo_id=repo,
            repo_type="model",
            folder_path=str(stage_dir),
            path_in_repo=prefix,
            commit_message=f"Rolling backup step {step}",
        )
        dt = round(time.perf_counter() - t0, 1)
        uploads_since_squash += 1
        payload = {
            "ok": True,
            "step": step,
            "repo": repo,
            "path_in_repo": prefix,
            "include_optimizer": include_optimizer,
            "size_gib": round(total_bytes / 2**30, 2),
            "upload_sec": dt,
            "uploads_since_squash": uploads_since_squash,
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        status_path.write_text(json.dumps(payload, indent=2))
        print(f"[rolling-hf] step_{step:07d} backup DONE in {dt}s", flush=True)
        if allow_squash and squash_every > 0 and uploads_since_squash >= squash_every:
            uploads_since_squash = maybe_squash(api, repo, step, status_path, payload)
        return True, uploads_since_squash
    except Exception as e:
        payload = {
            "ok": False,
            "step": step,
            "repo": repo,
            "path_in_repo": prefix,
            "error": str(e),
            "uploads_since_squash": uploads_since_squash,
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        status_path.write_text(json.dumps(payload, indent=2))
        print(f"[rolling-hf] WARNING: step_{step:07d} backup FAILED: {e}", flush=True)
        return False, uploads_since_squash
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hf-repo", default="alfiwillianz/KVLoop")
    ap.add_argument("--hf-path-in-repo", default="10G_loopshare_8KV_250M/rolling_ckpt")
    ap.add_argument("--token-file", default="/root/.hf_token")
    ap.add_argument("--target-pid", type=int, default=0, help="Stop watcher after this PID exits (0 = run forever)")
    ap.add_argument("--poll-seconds", type=int, default=60)
    ap.add_argument("--tail-lines", type=int, default=500)
    ap.add_argument("--squash-every", type=int, default=3, help="Run super_squash_history every N rolling uploads (0 disables)")
    ap.add_argument("--include-optimizer", action="store_true", help="Also upload optimizer.pt (24G extra)")
    ap.add_argument("--once", action="store_true", help="Upload latest checkpoint once and exit")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ckpt_root = out_dir / "checkpoints"
    stage_dir = ckpt_root / ".hf_rolling_stage"
    status_path = out_dir / "hf_rolling_status.json"
    train_log = out_dir / "train.log"
    prefix = args.hf_path_in_repo.strip("/")

    tok = resolve_token(args.token_file)
    from huggingface_hub import HfApi
    api = HfApi(token=tok)

    last_step, uploads_since_squash = load_state(status_path)
    print(
        f"[rolling-hf] watching {ckpt_root} -> {args.hf_repo}/{prefix} "
        f"| target_pid={args.target_pid} poll={args.poll_seconds}s "
        f"include_opt={args.include_optimizer} squash_every={args.squash_every} "
        f"last_step={last_step} since_sq={uploads_since_squash}",
        flush=True,
    )

    while True:
        latest = find_latest_checkpoint(ckpt_root)
        if latest is not None and latest[0] > last_step:
            st, d = latest
            # Never squash if target_pid already exited so we don't race upload_when_done.py.
            allow_sq = (args.target_pid <= 0) or pid_alive(args.target_pid)
            ok, uploads_since_squash = upload_once(
                api, args.hf_repo, prefix, st, d, stage_dir, status_path,
                args.include_optimizer, train_log, args.tail_lines,
                uploads_since_squash=uploads_since_squash,
                squash_every=args.squash_every,
                allow_squash=allow_sq,
            )
            if ok:
                last_step = st
        if args.once:
            break
        if args.target_pid > 0 and not pid_alive(args.target_pid):
            # One last check in case a checkpoint landed right before exit (no squash to avoid racing upload_when_done.py).
            latest = find_latest_checkpoint(ckpt_root)
            if latest is not None and latest[0] > last_step:
                upload_once(
                    api, args.hf_repo, prefix, latest[0], latest[1], stage_dir, status_path,
                    args.include_optimizer, train_log, args.tail_lines,
                    uploads_since_squash=uploads_since_squash,
                    squash_every=args.squash_every,
                    allow_squash=False,
                )
            print(f"[rolling-hf] target PID {args.target_pid} exited; shutting down cleanly.", flush=True)
            break
        time.sleep(max(5, args.poll_seconds))


if __name__ == "__main__":
    main()
