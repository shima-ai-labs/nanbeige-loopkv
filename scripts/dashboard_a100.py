#!/usr/bin/env python3
"""Zero-dependency live web dashboard for A100 online self-distillation runs.

Polls train.log, nvidia-smi, RAM/disk, checkpoints, and (optionally) `lium ps`
spend data either over SSH (default, zero pod changes needed) or directly on
the pod (`--local`).

Usage:
  # Local machine polling the rented Lium pod over SSH:
  python3 scripts/dashboard_a100.py \
    --host root@216.81.248.107 --port 40310 \
    --known-hosts /home/alfi/.lium/known_hosts/0bca83c8-45fb-427a-aa17-55bf448c6f37 \
    --pod-id 0bca83c8-45fb-427a-aa17-55bf448c6f37

  # Then open http://127.0.0.1:8787
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

STEP_RE = re.compile(
    r"step\s+(?P<step>\d+)/(?P<total>\d+)\s*\|\s*"
    r"tok=\s*(?P<tok>[0-9.]+)M\s*\(\s*(?P<tps>[0-9.]+)\s*tok/s\)\s*\|\s*"
    r"KL=(?P<kl>[0-9.]+)\s+CE=(?P<ce>[0-9.]+)\s+cos=(?P<cos>[0-9.]+)\s+"
    r"lr=(?P<lr>[0-9.eE+-]+)\s+peak=(?P<peak>[0-9.]+)GiB"
)
CKPT_RE = re.compile(r"\[(?:s2-)?ckpt\] saved (?:rolling checkpoint )?(\S+) \(([0-9.]+)s\)")
META_RE = re.compile(r"trainable=([^|]+)\|\s*opt=([^\n]+)")
ATTN_RE = re.compile(r"attention:\s*([^\n]+)")
WARMUP_RE = re.compile(r"tokens/step=([0-9,]+)\s*\|\s*warmup=(\d+)")

REMOTE_SCRIPT = r"""
OUT=__OUT__
echo "@@PROC@@"
ps -eo pid,etime,cmd | grep -E "run_a100\.sh|distill_a100\.py|stage2_longcot\.py" | grep -v grep || true
echo "@@GPU@@"
nvidia-smi --query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit,temperature.gpu --format=csv,noheader,nounits 2>/dev/null || true
echo "@@MEM@@"
free -m | awk 'NR==2{print $2,$3,$7}'
echo "@@DISK@@"
df -BG / | awk 'NR==2{print $2,$3,$4,$5}'
echo "@@CKPT@@"
ls -1dt "$OUT"/checkpoints/step_* 2>/dev/null | head -n 10 || true
echo "@@DONE@@"
[ -f "$OUT/eval_final.json" ] || [ -f "$OUT/stage2_state.json" ] && echo "EVAL=1" || echo "EVAL=0"
[ -f "$OUT/final_model/model.safetensors" ] && ls -lh "$OUT/final_model/model.safetensors" | awk '{print "TAR="$5}' || echo "TAR=0"
echo "@@METRICS@@"
if [ -f "$OUT/train.log" ]; then
  grep -E "trainable=|attention:|tokens/step=|\[(?:s2-)?ckpt\] saved|step\s+[0-9]+/[0-9]+" "$OUT/train.log" || true
fi
echo "@@TAIL@@"
if [ -f "$OUT/train.log" ]; then
  tail -n 45 "$OUT/train.log" | tr '\r' '\n' | tail -n 45 || true
fi
echo "@@EVAL@@"
if [ -f "$OUT/eval_final.json" ]; then
  cat "$OUT/eval_final.json"
fi
echo "@@END@@"
"""


def parse_snapshot(raw: str) -> Dict[str, Any]:
    sections: Dict[str, List[str]] = {}
    cur = None
    for line in raw.splitlines():
        if line.startswith("@@") and line.endswith("@@"):
            cur = line[2:-2]
            sections[cur] = []
            continue
        if cur is not None:
            sections[cur].append(line)

    procs = [l.strip() for l in sections.get("PROC", []) if l.strip()]
    running = any(("distill_a100.py" in p or "stage2_longcot.py" in p) for p in procs)

    gpu: Dict[str, Any] = {}
    gpu_lines = [l.strip() for l in sections.get("GPU", []) if l.strip()]
    if gpu_lines:
        parts = [p.strip() for p in gpu_lines[0].split(",")]
        if len(parts) >= 8:
            try:
                gpu = {
                    "name": parts[0],
                    "util_pct": float(parts[1]),
                    "mem_util_pct": float(parts[2]),
                    "mem_used_mib": float(parts[3]),
                    "mem_total_mib": float(parts[4]),
                    "power_w": float(parts[5]),
                    "power_limit_w": float(parts[6]),
                    "temp_c": float(parts[7]),
                }
            except ValueError:
                pass

    mem: Dict[str, Any] = {}
    mem_lines = [l.strip() for l in sections.get("MEM", []) if l.strip()]
    if mem_lines:
        parts = mem_lines[0].split()
        if len(parts) >= 3:
            mem = {
                "total_gib": round(int(parts[0]) / 1024, 1),
                "used_gib": round(int(parts[1]) / 1024, 1),
                "avail_gib": round(int(parts[2]) / 1024, 1),
            }

    disk: Dict[str, Any] = {}
    disk_lines = [l.strip() for l in sections.get("DISK", []) if l.strip()]
    if disk_lines:
        parts = disk_lines[0].split()
        if len(parts) >= 4:
            disk = {
                "total": parts[0],
                "used": parts[1],
                "avail": parts[2],
                "use_pct": parts[3],
            }

    checkpoints = [l.strip() for l in sections.get("CKPT", []) if l.strip()]

    done_info: Dict[str, Any] = {"has_eval": False, "tar_size": None}
    for l in sections.get("DONE", []):
        if l.startswith("EVAL=1"):
            done_info["has_eval"] = True
        elif l.startswith("TAR=") and l != "TAR=0":
            done_info["tar_size"] = l.split("=", 1)[1]

    steps: List[Dict[str, Any]] = []
    ckpt_events: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {}
    for l in sections.get("METRICS", []):
        m = STEP_RE.search(l)
        if m:
            steps.append({
                "step": int(m.group("step")),
                "total": int(m.group("total")),
                "tok_m": float(m.group("tok")),
                "tps": float(m.group("tps")),
                "kl": float(m.group("kl")),
                "ce": float(m.group("ce")),
                "cos": float(m.group("cos")),
                "lr": float(m.group("lr")),
                "peak_gib": float(m.group("peak")),
            })
            continue
        mc = CKPT_RE.search(l)
        if mc:
            ckpt_events.append({"path": mc.group(1), "save_s": float(mc.group(2))})
            continue
        mm = META_RE.search(l)
        if mm:
            meta["trainable"] = mm.group(1).strip()
            meta["optimizer"] = mm.group(2).strip()
            continue
        ma = ATTN_RE.search(l)
        if ma:
            meta["attention"] = ma.group(1).strip()
            continue
        mw = WARMUP_RE.search(l)
        if mw:
            meta["tokens_per_step"] = int(mw.group(1).replace(",", ""))
            meta["warmup_steps"] = int(mw.group(2))

    # Deduplicate by step in case of resume overlaps, keeping latest occurrence.
    by_step = {s["step"]: s for s in steps}
    steps = [by_step[k] for k in sorted(by_step)]

    eval_json = None
    eval_raw = "\n".join(sections.get("EVAL", [])).strip()
    if eval_raw:
        try:
            eval_json = json.loads(eval_raw)
        except json.JSONDecodeError:
            pass

    state = "running" if running else ("done" if done_info["tar_size"] else "stopped")
    eta_s = None
    tps_recent = None
    if steps:
        last = steps[-1]
        window = steps[-20:]
        tps_recent = sum(x["tps"] for x in window) / len(window)
        rem_steps = max(0, last["total"] - last["step"])
        tok_per_step = meta.get("tokens_per_step", 65536)
        if tps_recent > 0:
            eta_s = (rem_steps * tok_per_step) / tps_recent

    return {
        "state": state,
        "running": running,
        "procs": procs,
        "gpu": gpu,
        "mem": mem,
        "disk": disk,
        "meta": meta,
        "checkpoints": checkpoints,
        "ckpt_events": ckpt_events,
        "done": done_info,
        "steps": steps,
        "tps_recent": round(tps_recent, 1) if tps_recent is not None else None,
        "eta_s": round(eta_s) if eta_s is not None else None,
        "tail": sections.get("TAIL", []),
        "eval": eval_json,
    }


def fetch_lium_pod(pod_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if not pod_id:
        return None
    try:
        out = subprocess.check_output(
            ["lium", "ps", "--format", "json"],
            stderr=subprocess.DEVNULL, timeout=12, text=True,
        )
        pods = json.loads(out)
        for p in pods:
            if p.get("id") == pod_id or p.get("huid") == pod_id or p.get("name") == pod_id:
                return {
                    "huid": p.get("huid"),
                    "name": p.get("name"),
                    "status": p.get("status"),
                    "price_per_hour": p.get("price_per_hour"),
                    "spent_usd": p.get("spent_usd"),
                    "spent_cap_usd": p.get("spend_cap_usd"),
                    "uptime": p.get("uptime"),
                    "removal_scheduled_at": p.get("removal_scheduled_at"),
                }
    except Exception:
        return None
    return None


class Collector:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.lock = threading.Lock()
        self.data: Dict[str, Any] = {
            "state": "loading",
            "steps": [],
            "tail": [],
            "updated_at": None,
            "error": None,
            "lium": None,
        }
        self._last_lium = 0.0
        self.stop_evt = threading.Event()
        self.wake_evt = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _run_probe(self) -> str:
        script = REMOTE_SCRIPT.replace("__OUT__", shlex.quote(self.args.out_dir))
        if self.args.local:
            return subprocess.check_output(
                ["bash", "-c", script], timeout=20, text=True, stderr=subprocess.PIPE
            )
        cmd = [
            "ssh", "-p", str(self.args.port),
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=10",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ForwardAgent=no",
            "-o", "ForwardX11=no",
            "-o", "ForwardX11Trusted=no",
        ]
        if self.args.known_hosts:
            cmd += ["-o", f"UserKnownHostsFile={self.args.known_hosts}"]
        cmd += [self.args.host, "bash -s"]
        return subprocess.check_output(
            cmd, input=script, timeout=25, text=True, stderr=subprocess.PIPE
        )

    def poll_once(self) -> None:
        try:
            raw = self._run_probe()
            snap = parse_snapshot(raw)
            now = time.time()
            lium_info = self.data.get("lium")
            if self.args.pod_id and (now - self._last_lium >= 60 or lium_info is None):
                fresh = fetch_lium_pod(self.args.pod_id)
                if fresh is not None:
                    lium_info = fresh
                self._last_lium = now
            snap["lium"] = lium_info
            snap["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(now))
            snap["poll_interval_s"] = self.args.interval
            snap["error"] = None
            with self.lock:
                self.data = snap
        except Exception as e:
            with self.lock:
                self.data = {
                    **self.data,
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                    "error": str(e),
                }

    def _loop(self) -> None:
        while not self.stop_evt.is_set():
            self.poll_once()
            self.wake_evt.wait(timeout=self.args.interval)
            self.wake_evt.clear()

    def trigger_refresh(self) -> None:
        self.poll_once()

    def get(self) -> Dict[str, Any]:
        with self.lock:
            return dict(self.data)


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Nanbeige A100 Distill Dashboard</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #121722;
    --panel2: #171d2b;
    --border: #242d40;
    --text: #e6ebf5;
    --muted: #8b96ad;
    --accent: #58a6ff;
    --green: #3fb950;
    --amber: #d29922;
    --red: #f85149;
    --purple: #bc8cff;
    --cyan: #39c5cf;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--bg); color: var(--text); font-size: 14px; line-height: 1.4;
  }
  .wrap { max-width: 1440px; margin: 0 auto; padding: 18px 20px 36px; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 16px;
  }
  .title { display: flex; align-items: center; gap: 12px; }
  .title h1 { margin: 0; font-size: 19px; font-weight: 650; letter-spacing: -0.01em; }
  .badge {
    padding: 3px 10px; border-radius: 999px; font-size: 11px; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.05em; border: 1px solid transparent;
  }
  .b-running { color: var(--green); background: rgba(63,185,80,.12); border-color: rgba(63,185,80,.35); }
  .b-done { color: var(--accent); background: rgba(88,166,255,.12); border-color: rgba(88,166,255,.35); }
  .b-stopped, .b-loading { color: var(--amber); background: rgba(210,153,34,.12); border-color: rgba(210,153,34,.35); }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; color: var(--muted); font-size: 12px; }
  button, select {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 5px 10px; font-size: 12px; cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  .err {
    background: rgba(248,81,73,.12); border: 1px solid rgba(248,81,73,.4);
    color: #ff9c97; padding: 8px 12px; border-radius: 8px; margin-bottom: 14px; display: none;
  }
  .progress-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px; margin-bottom: 14px;
  }
  .prog-top { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; margin-bottom: 8px; }
  .prog-bar { height: 10px; background: #1e2636; border-radius: 999px; overflow: hidden; }
  .prog-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--purple)); transition: width .35s; }
  .meta-line { margin-top: 8px; color: var(--muted); font-size: 12px; display: flex; flex-wrap: wrap; gap: 16px; }
  .kpis {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
    gap: 10px; margin-bottom: 14px;
  }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px;
  }
  .kpi .lbl { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi .val { font-size: 20px; font-weight: 650; margin-top: 3px; font-variant-numeric: tabular-nums; }
  .kpi .sub { color: var(--muted); font-size: 11px; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .charts {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px;
  }
  @media (max-width: 960px) { .charts { grid-template-columns: 1fr; } }
  .chart-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px;
    position: relative;
  }
  .chart-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px; }
  .chart-head h3 { margin: 0; font-size: 13px; font-weight: 600; }
  .chart-head span { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
  svg.plot { width: 100%; height: 220px; display: block; overflow: visible; }
  .bottom {
    display: grid; grid-template-columns: 1fr 2fr; gap: 12px;
  }
  @media (max-width: 960px) { .bottom { grid-template-columns: 1fr; } }
  .panel {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px;
  }
  .panel h3 { margin: 0 0 8px; font-size: 13px; font-weight: 600; }
  .logbox {
    background: #080b10; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px; line-height: 1.45; white-space: pre-wrap; word-break: break-word;
    max-height: 290px; overflow: auto; color: #c7d1e3;
  }
  .list { margin: 0; padding: 0; list-style: none; font-family: ui-monospace, monospace; font-size: 12px; }
  .list li { padding: 4px 0; border-bottom: 1px solid rgba(255,255,255,.05); color: #cdd6e6; }
  .list li:last-child { border-bottom: 0; }
  #tip {
    position: fixed; pointer-events: none; background: #0d111a; border: 1px solid var(--accent);
    border-radius: 6px; padding: 6px 9px; font-size: 11.5px; color: var(--text);
    display: none; z-index: 50; font-family: ui-monospace, monospace; box-shadow: 0 6px 20px rgba(0,0,0,.45);
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="title">
      <h1>Nanbeige 4.3-3B · A100 Muon Distill</h1>
      <span id="stateBadge" class="badge b-loading">loading</span>
    </div>
    <div class="controls">
      <label>Window:
        <select id="winMode">
          <option value="all">All steps</option>
          <option value="last50">Last 50</option>
          <option value="last100">Last 100</option>
          <option value="last250">Last 250</option>
          <option value="last500">Last 500</option>
          <option value="afterWarmup">Post-warmup</option>
          <option value="skip20">Skip first 20</option>
        </select>
      </label>
      <label>X:
        <select id="xMode">
          <option value="step">Steps</option>
          <option value="tok_m">Tokens (M)</option>
        </select>
      </label>
      <label>EMA:
        <select id="emaMode">
          <option value="0.9">0.90 (smooth)</option>
          <option value="0.7">0.70 (medium)</option>
          <option value="0">Raw</option>
        </select>
      </label>
      <label><input type="checkbox" id="logScale" /> Log KL/CE</label>
      <button id="refreshBtn">Refresh now</button>
      <span id="updatedAt">—</span>
    </div>
  </header>

  <div id="errBox" class="err"></div>

  <div class="progress-card">
    <div class="prog-top">
      <div id="progTitle" style="font-weight:600;font-variant-numeric:tabular-nums">Waiting for pod data…</div>
      <div id="progRight" style="color:var(--muted);font-variant-numeric:tabular-nums"></div>
    </div>
    <div class="prog-bar"><div id="progFill" class="prog-fill" style="width:0%"></div></div>
    <div id="metaLine" class="meta-line"></div>
  </div>

  <div id="kpis" class="kpis"></div>

  <div class="charts">
    <div class="chart-card">
      <div class="chart-head"><h3>Exact Full-Vocab KL (lower is better)</h3><span id="klStat">—</span></div>
      <svg id="klChart" class="plot" viewBox="0 0 600 220"></svg>
    </div>
    <div class="chart-card">
      <div class="chart-head"><h3>Cross-Entropy Loss</h3><span id="ceStat">—</span></div>
      <svg id="ceChart" class="plot" viewBox="0 0 600 220"></svg>
    </div>
    <div class="chart-card">
      <div class="chart-head"><h3>Hidden Cosine Distance (1 − cos)</h3><span id="cosStat">—</span></div>
      <svg id="cosChart" class="plot" viewBox="0 0 600 220"></svg>
    </div>
    <div class="chart-card">
      <div class="chart-head"><h3>Learning Rate &amp; Throughput (tok/s)</h3><span id="lrStat">—</span></div>
      <svg id="lrChart" class="plot" viewBox="0 0 600 220"></svg>
    </div>
  </div>

  <div class="bottom">
    <div class="panel">
      <h3>Checkpoints &amp; Pod</h3>
      <ul id="ckptList" class="list"></ul>
      <div id="evalBox" style="margin-top:10px;font-size:12px;color:var(--muted)"></div>
    </div>
    <div class="panel">
      <h3>Recent train.log</h3>
      <div id="logBox" class="logbox">Waiting…</div>
    </div>
  </div>
</div>
<div id="tip"></div>

<script>
let LAST = null;

function fmtDur(s) {
  if (s == null || !isFinite(s)) return "—";
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h > 0 ? `${h}h ${m}m` : `${m}m`;
}
function fmtNum(v, d=4) { return (v == null || !isFinite(v)) ? "—" : Number(v).toFixed(d); }
function ema(vals, alpha) {
  if (!alpha || vals.length === 0) return vals.slice();
  const out = [vals[0]];
  for (let i = 1; i < vals.length; i++) out.push(alpha * out[i-1] + (1 - alpha) * vals[i]);
  return out;
}

function drawChart(svgId, steps, key, color, opts={}) {
  const svg = document.getElementById(svgId);
  const W = 600, H = 220, pad = {l: 52, r: opts.secondKey ? 52 : 14, t: 10, b: 26};
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  if (!steps || steps.length === 0) {
    svg.innerHTML = `<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="#6f7a92" font-size="12">No step data yet</text>`;
    return;
  }
  const xMode = document.getElementById("xMode").value;
  const alpha = parseFloat(document.getElementById("emaMode").value);
  const useLog = opts.allowLog && document.getElementById("logScale").checked;

  const xs = steps.map(s => xMode === "tok_m" ? s.tok_m : s.step);
  const xMin = xs[0], xMax = Math.max(xs[xs.length-1], xMin + 1e-6);

  const rawY = steps.map(s => s[key]);
  const smY = opts.noEma ? rawY : ema(rawY, alpha);
  const mapYVal = v => useLog ? Math.log10(Math.max(v, 1e-5)) : v;

  const allY = useLog ? rawY.concat(smY).map(mapYVal) : rawY.concat(smY);
  let yMin = Math.min(...allY), yMax = Math.max(...allY);
  if (yMax - yMin < 1e-9) { yMin -= 0.1; yMax += 0.1; }
  const yPad = (yMax - yMin) * 0.08;
  yMin -= yPad; yMax += yPad;
  if (!useLog && opts.zeroMin) yMin = Math.max(0, yMin);

  const sx = x => pad.l + ((x - xMin) / (xMax - xMin)) * iw;
  const sy = v => pad.t + (1 - (mapYVal(v) - yMin) / (yMax - yMin)) * ih;

  let g = "";
  for (let i = 0; i <= 4; i++) {
    const t = i / 4;
    const yy = pad.t + t * ih;
    const val = yMax - t * (yMax - yMin);
    const label = useLog ? Math.pow(10, val).toPrecision(2) : (opts.yFmt ? opts.yFmt(val) : val.toFixed(val < 0.01 ? 5 : 2));
    g += `<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#1f2737" stroke-width="1"/>`;
    g += `<text x="${pad.l-6}" y="${yy+4}" text-anchor="end" fill="#7c879f" font-size="10.5">${label}</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const t = i / 4;
    const xx = pad.l + t * iw;
    const xv = xMin + t * (xMax - xMin);
    g += `<text x="${xx}" y="${H-6}" text-anchor="middle" fill="#7c879f" font-size="10.5">${xMode === "tok_m" ? xv.toFixed(1)+"M" : Math.round(xv)}</text>`;
  }

  const rawPath = steps.map((s, i) => `${i===0?"M":"L"}${sx(xs[i]).toFixed(1)},${sy(rawY[i]).toFixed(1)}`).join(" ");
  if (!opts.noEma && alpha > 0) {
    g += `<path d="${rawPath}" fill="none" stroke="${color}" stroke-opacity="0.28" stroke-width="1.2"/>`;
  }
  const smPath = steps.map((s, i) => `${i===0?"M":"L"}${sx(xs[i]).toFixed(1)},${sy(smY[i]).toFixed(1)}`).join(" ");
  g += `<path d="${smPath}" fill="none" stroke="${color}" stroke-width="2.2" stroke-linejoin="round"/>`;

  if (opts.secondKey) {
    const y2 = steps.map(s => s[opts.secondKey]);
    let y2Min = Math.min(...y2), y2Max = Math.max(...y2);
    if (y2Max - y2Min < 1) { y2Min = Math.max(0, y2Min - 50); y2Max += 50; }
    const pad2 = (y2Max - y2Min) * 0.1;
    y2Min = Math.max(0, y2Min - pad2); y2Max += pad2;
    const sy2 = v => pad.t + (1 - (v - y2Min) / (y2Max - y2Min)) * ih;
    const p2 = steps.map((s, i) => `${i===0?"M":"L"}${sx(xs[i]).toFixed(1)},${sy2(y2[i]).toFixed(1)}`).join(" ");
    g += `<path d="${p2}" fill="none" stroke="${opts.secondColor}" stroke-width="1.8" stroke-dasharray="4 2"/>`;
    for (let i = 0; i <= 2; i++) {
      const t = i / 2;
      const yy = pad.t + t * ih;
      const val = y2Max - t * (y2Max - y2Min);
      g += `<text x="${W-pad.r+6}" y="${yy+4}" text-anchor="start" fill="${opts.secondColor}" font-size="10">${Math.round(val)}</text>`;
    }
  }

  g += `<rect x="${pad.l}" y="${pad.t}" width="${iw}" height="${ih}" fill="transparent" class="hit"/>`;
  svg.innerHTML = g;

  const hit = svg.querySelector(".hit");
  const tip = document.getElementById("tip");
  hit.onmousemove = ev => {
    const rect = svg.getBoundingClientRect();
    const mx = ((ev.clientX - rect.left) / rect.width) * W;
    const frac = Math.max(0, Math.min(1, (mx - pad.l) / iw));
    const idx = Math.round(frac * (steps.length - 1));
    const st = steps[idx];
    let html = `step <b>${st.step}</b> (${st.tok_m.toFixed(2)}M tok)<br/>`
      + `${opts.label || key}: <b>${opts.yFmt ? opts.yFmt(rawY[idx]) : fmtNum(rawY[idx], 4)}</b>`;
    if (!opts.noEma && alpha > 0) html += ` (ema ${opts.yFmt ? opts.yFmt(smY[idx]) : fmtNum(smY[idx], 4)})`;
    if (opts.secondKey) html += `<br/>${opts.secondLabel}: <b>${Math.round(st[opts.secondKey])}</b>`;
    tip.innerHTML = html;
    tip.style.display = "block";
    tip.style.left = Math.min(window.innerWidth - 220, ev.clientX + 14) + "px";
    tip.style.top = (ev.clientY - 12) + "px";
  };
  hit.onmouseleave = () => { tip.style.display = "none"; };
}

function render(d) {
  LAST = d;
  const badge = document.getElementById("stateBadge");
  badge.textContent = d.state;
  badge.className = "badge b-" + (d.state === "running" ? "running" : d.state === "done" ? "done" : "stopped");
  document.getElementById("updatedAt").textContent = d.updated_at ? `Updated ${d.updated_at}` : "—";

  const errBox = document.getElementById("errBox");
  if (d.error) { errBox.style.display = "block"; errBox.textContent = "Poll error: " + d.error; }
  else { errBox.style.display = "none"; }

  const steps = d.steps || [];
  const last = steps[steps.length - 1];
  const warmup = d.meta?.warmup_steps || 190;
  const winMode = document.getElementById("winMode").value;
  let view = steps;
  if (winMode === "last50") view = steps.slice(-50);
  else if (winMode === "last100") view = steps.slice(-100);
  else if (winMode === "last250") view = steps.slice(-250);
  else if (winMode === "last500") view = steps.slice(-500);
  else if (winMode === "afterWarmup") view = steps.filter(s => s.step >= warmup);
  else if (winMode === "skip20") view = steps.filter(s => s.step > 20);
  if (!view.length && steps.length) view = steps;
  const pct = last ? (100 * last.step / last.total) : 0;
  document.getElementById("progFill").style.width = `${Math.min(100, pct).toFixed(2)}%`;
  if (last) {
    document.getElementById("progTitle").textContent =
      `Step ${last.step.toLocaleString()} / ${last.total.toLocaleString()}  (${pct.toFixed(2)}%)  ·  ${last.tok_m.toFixed(2)}M / 250.0M tokens`;
    const price = d.lium?.price_per_hour || 0.65;
    const estRem = d.eta_s != null ? `~$${((d.eta_s/3600)*price).toFixed(2)} left` : "";
    document.getElementById("progRight").textContent = `ETA ${fmtDur(d.eta_s)} ${estRem ? "· " + estRem : ""}`;
  }

  const metaParts = [];
  if (d.meta?.trainable) metaParts.push(`trainable: ${d.meta.trainable}`);
  if (d.meta?.optimizer) metaParts.push(`opt: ${d.meta.optimizer}`);
  if (d.meta?.attention) metaParts.push(`attn: ${d.meta.attention}`);
  if (d.meta?.warmup_steps) metaParts.push(`warmup: ${d.meta.warmup_steps} steps`);
  if (d.lium?.huid) metaParts.push(`pod: ${d.lium.huid} ($${d.lium.price_per_hour}/h)`);
  if (d.lium?.spent_usd != null) metaParts.push(`spend: $${Number(d.lium.spent_usd).toFixed(2)} / $${d.lium.spend_cap_usd}`);
  if (d.lium?.removal_scheduled_at) metaParts.push(`auto-rm: ${d.lium.removal_scheduled_at.replace("T"," ").slice(0,16)} UTC`);
  document.getElementById("metaLine").innerHTML = metaParts.map(x => `<span>${x}</span>`).join("");

  const alpha = parseFloat(document.getElementById("emaMode").value);
  const klEma = steps.length ? ema(steps.map(s=>s.kl), alpha).slice(-1)[0] : null;
  const ceEma = steps.length ? ema(steps.map(s=>s.ce), alpha).slice(-1)[0] : null;
  const cosEma = steps.length ? ema(steps.map(s=>s.cos), alpha).slice(-1)[0] : null;
  const gpu = d.gpu || {};
  const mem = d.mem || {};
  const disk = d.disk || {};

  const kpiData = [
    ["KL (last / EMA)", last ? fmtNum(last.kl,4) : "—", klEma != null ? `EMA ${fmtNum(klEma,4)}` : ""],
    ["CE (last / EMA)", last ? fmtNum(last.ce,4) : "—", ceEma != null ? `EMA ${fmtNum(ceEma,4)}` : ""],
    ["1−cos (last / EMA)", last ? fmtNum(last.cos,4) : "—", cosEma != null ? `EMA ${fmtNum(cosEma,4)}` : ""],
    ["Learning Rate", last ? last.lr.toExponential(2) : "—", d.meta?.warmup_steps && last ? (last.step < d.meta.warmup_steps ? `warmup ${Math.round(100*last.step/d.meta.warmup_steps)}%` : "cosine decay") : ""],
    ["Throughput", d.tps_recent ? `${Math.round(d.tps_recent)} tok/s` : "—", last ? `last ${Math.round(last.tps)} tok/s` : ""],
    ["Peak VRAM", last ? `${last.peak_gib.toFixed(1)} GiB` : "—", gpu.mem_total_mib ? `${(gpu.mem_used_mib/1024).toFixed(1)} / ${(gpu.mem_total_mib/1024).toFixed(0)} GiB` : ""],
    ["GPU Load", gpu.util_pct != null ? `${Math.round(gpu.util_pct)}%` : "—", gpu.power_w != null ? `${Math.round(gpu.power_w)}W · ${Math.round(gpu.temp_c)}°C` : ""],
    ["RAM / Disk", mem.used_gib != null ? `${mem.used_gib}/${mem.total_gib}G` : "—", disk.avail ? `disk ${disk.avail} free (${disk.use_pct})` : ""],
  ];
  document.getElementById("kpis").innerHTML = kpiData.map(
    ([l,v,s]) => `<div class="kpi"><div class="lbl">${l}</div><div class="val">${v}</div><div class="sub">${s}</div></div>`
  ).join("");

  document.getElementById("klStat").textContent = view.length ? `min ${fmtNum(Math.min(...view.map(s=>s.kl)),4)} · last ${fmtNum(last.kl,4)} (n=${view.length})` : "—";
  document.getElementById("ceStat").textContent = view.length ? `min ${fmtNum(Math.min(...view.map(s=>s.ce)),4)} · last ${fmtNum(last.ce,4)} (n=${view.length})` : "—";
  document.getElementById("cosStat").textContent = view.length ? `min ${fmtNum(Math.min(...view.map(s=>s.cos)),4)} · last ${fmtNum(last.cos,4)} (n=${view.length})` : "—";
  document.getElementById("lrStat").textContent = view.length ? `LR ${last.lr.toExponential(2)} · avg ${Math.round(d.tps_recent||0)} tok/s` : "—";

  drawChart("klChart", view, "kl", "#58a6ff", {label:"KL", zeroMin:true, allowLog:true});
  drawChart("ceChart", view, "ce", "#bc8cff", {label:"CE", zeroMin:true, allowLog:true});
  drawChart("cosChart", view, "cos", "#39c5cf", {label:"1−cos", zeroMin:true, allowLog:true});
  drawChart("lrChart", view, "lr", "#3fb950", {
    label:"LR", noEma:true, yFmt:v=>v.toExponential(1),
    secondKey:"tps", secondColor:"#d29922", secondLabel:"tok/s"
  });

  const cItems = [];
  if (d.done?.tar_size) cItems.push(`RESULTS TAR: /workspace/a100_results.tar (${d.done.tar_size})`);
  if (d.checkpoints?.length) d.checkpoints.forEach(c => cItems.push(c));
  else cItems.push("No checkpoints saved yet (first at step 100)");
  if (d.lium?.uptime) cItems.push(`pod uptime: ${d.lium.uptime}`);
  document.getElementById("ckptList").innerHTML = cItems.map(x => `<li>${x}</li>`).join("");

  const evalBox = document.getElementById("evalBox");
  if (d.eval) {
    const ev = d.eval.eval || d.eval;
    evalBox.innerHTML = `<b>eval_final.json</b>: KL=${fmtNum(ev.coherent_16k?.kl,4)}, top1=${ev.coherent_16k?.top1_agree!=null?(ev.coherent_16k.top1_agree*100).toFixed(1)+"%":"—"}, NIAH=${ev.niah_total_exact??"—"}/14, var=${ev.var_tracking_16k?.hits??"—"}/${ev.var_tracking_16k?.total??"—"}, freq=${ev.frequent_key_16k?.hits??"—"}/${ev.frequent_key_16k?.total??"—"}`;
  } else {
    evalBox.textContent = "Final export runs automatically after step " + (latest ? latest.total : "?") + ".";
  }

  const lb = document.getElementById("logBox");
  const atBottom = lb.scrollHeight - lb.scrollTop - lb.clientHeight < 40;
  lb.textContent = (d.tail || []).join("\n") || "No log output yet.";
  if (atBottom) lb.scrollTop = lb.scrollHeight;
}

async function poll(force=false) {
  try {
    const r = await fetch(force ? "/api/status?refresh=1" : "/api/status", {cache:"no-store"});
    const d = await r.json();
    render(d);
  } catch (e) {
    const errBox = document.getElementById("errBox");
    errBox.style.display = "block";
    errBox.textContent = "Dashboard fetch error: " + e;
  }
}

document.getElementById("winMode").onchange = () => LAST && render(LAST);
document.getElementById("xMode").onchange = () => LAST && render(LAST);
document.getElementById("emaMode").onchange = () => LAST && render(LAST);
document.getElementById("logScale").onchange = () => LAST && render(LAST);
document.getElementById("refreshBtn").onclick = () => poll(true);

poll();
setInterval(() => poll(false), 10000);
</script>
</body>
</html>
"""


def make_handler(collector: Collector):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/status":
                if "refresh=1" in self.path:
                    collector.trigger_refresh()
                body = json.dumps(collector.get()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path in ("/", "/index.html"):
                body = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="root@216.81.248.107")
    ap.add_argument("--port", type=int, default=40310)
    ap.add_argument("--known-hosts", default="")
    ap.add_argument("--out-dir", default="/workspace/nanbeige_a100_250M")
    ap.add_argument("--pod-id", default="")
    ap.add_argument("--local", action="store_true", help="read directly from local filesystem instead of SSH")
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--listen", type=int, default=8787)
    ap.add_argument("--interval", type=int, default=15)
    args = ap.parse_args()

    collector = Collector(args)
    server = ThreadingHTTPServer((args.bind, args.listen), make_handler(collector))
    print(f"Dashboard listening on http://{args.bind}:{args.listen} (poll={args.interval}s, mode={'local' if args.local else args.host + ':' + str(args.port)})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        collector.stop_evt.set()


if __name__ == "__main__":
    main()
