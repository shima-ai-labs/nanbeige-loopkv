#!/usr/bin/env python3
"""Companion dashboard for Stage 3 (OPD + gated GRPO) on port 8787.

Zero dependencies (stdlib HTTP server). Polls the running pod over SSH or,
with --local, the local filesystem. Reads:
  * OPD/GRPO state.json + gates.json
  * train.log / bench.log / prep logs
  * milestone eval JSONs (GPQA-32 @2M, GPQA-198/AIME-30, RULER diag)
  * checkpoints, rollout traces, HF upload status
  * GPU / RAM / disk / process list and optional `lium ps` spend info

Usage:
  python3 scripts/dashboard_stage3.py \
    --host root@54.250.75.99 --port 41300 \
    --known-hosts /home/alfi/.lium/known_hosts/<pod-id> \
    --pod-id stage3a-pro6000 \
    --out-dir /workspace/nanbeige_s3 \
    --listen 8787

Then open http://127.0.0.1:8787
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

REMOTE_SCRIPT = r"""
OUT=__OUT__
echo "@@PROC@@"
ps -eo pid,etime,cmd | grep -E "run_stage3\.sh|stage3_opd\.py|stage3_grpo\.py|eval_full_card\.py|stage2_longcot_diag\.py|bench_stage3\.py|pod_prep\.py|teacher_prep\.py" | grep -v grep || true
echo "@@GPU@@"
nvidia-smi --query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit,temperature.gpu --format=csv,noheader,nounits 2>/dev/null || true
echo "@@MEM@@"
free -m | awk 'NR==2{print $2,$3,$7}' 2>/dev/null || true
echo "@@DISK@@"
df -BG "$OUT" 2>/dev/null | awk 'NR==2{print $2,$3,$4,$5}' || df -BG / 2>/dev/null | awk 'NR==2{print $2,$3,$4,$5}' || true
echo "@@CKPTS_OPD@@"
ls -1dt "$OUT"/checkpoints/step_* 2>/dev/null | head -n 10 || true
echo "@@CKPTS_GRPO@@"
ls -1dt "$OUT"/grpo/checkpoints/step_* 2>/dev/null | head -n 10 || true
echo "@@TRACES@@"
printf "opd=%s\n" "$(ls -1 "$OUT"/rollout_traces/cycle_*.jsonl 2>/dev/null | wc -l)"
printf "grpo=%s\n" "$(ls -1 "$OUT"/grpo/rollout_traces/step_*.jsonl 2>/dev/null | wc -l)"
echo "@@TAIL@@"
for f in "$OUT/train_12m.log" "$OUT/train_resume200.log" "$OUT/train_resume50.log" "$OUT/train.log" "$OUT/results/stage3/grpo/train.log" "$OUT/grpo/train.log" "$OUT/bench.log" "$OUT/prep2.log" "$OUT/teacher_prep.log"; do
  if [ -f "$f" ]; then
    echo "###LOG:$f"
    tail -n 90 "$f" | tr '\r' '\n' | tail -n 90
    echo
    break
  fi
done
echo "@@LOGFILES@@"
find "$OUT" -maxdepth 4 -name "*.log" -printf "%p %s\n" 2>/dev/null | sort || true
echo "@@JSONFILES@@"
for rel in \
  state.json gates.json hf_upload_done.json hf_rolling_status.json \
  results/stage3/state.json results/stage3/gates.json \
  grpo/state.json results/stage3/grpo/state.json \
  results/stage3/gpqa32_6m.json \
  results/stage3/gpqa32_2m.json \
  results/stage3/milestone/summary.json \
  results/stage3/ruler_diag.json; do
  if [ -f "$OUT/$rel" ]; then
    echo "@@JSON:$rel@@"
    cat "$OUT/$rel"
    echo
  fi
done
echo "@@END@@"
"""


def _sections(raw: str) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    cur: Optional[str] = None
    for line in raw.splitlines():
        if line.startswith("@@") and line.endswith("@@"):
            cur = line[2:-2]
            out.setdefault(cur, [])
            continue
        if cur is not None:
            out[cur].append(line)
    return out


def _json_section(sections: Dict[str, List[str]], key: str) -> Optional[Dict[str, Any]]:
    txt = "\n".join(sections.get(key, [])).strip()
    if not txt:
        return None
    try:
        return json.loads(txt)
    except Exception:
        return None


def _metric_json(rel: str, state_json: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {}


def fetch_lium_pod(pod_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if not pod_id:
        return None
    try:
        out = subprocess.check_output(
            ["lium", "ps", "--format", "json"], stderr=subprocess.DEVNULL, timeout=12, text=True
        )
        pods = json.loads(out)
        if isinstance(pods, dict):
            pods = pods.get("pods", [])
        for p in pods:
            if pod_id in (p.get("id"), p.get("huid"), p.get("name")):
                return {
                    "huid": p.get("huid"),
                    "name": p.get("name"),
                    "status": p.get("status"),
                    "price_per_hour": p.get("price_per_hour"),
                    "spent_usd": p.get("spent_usd"),
                    "spend_cap_usd": p.get("spend_cap_usd"),
                    "uptime": p.get("uptime"),
                    "removal_scheduled_at": p.get("removal_scheduled_at"),
                }
    except Exception:
        return None
    return None


def parse_probe(raw: str) -> Dict[str, Any]:
    sec = _sections(raw)
    procs = [l.strip() for l in sec.get("PROC", []) if l.strip()]
    gpu: Dict[str, Any] = {}
    gl = [l.strip() for l in sec.get("GPU", []) if l.strip()]
    if gl:
        parts = [x.strip() for x in gl[0].split(",")]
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
    ml = [l.strip() for l in sec.get("MEM", []) if l.strip()]
    if ml:
        p = ml[0].split()
        if len(p) >= 3:
            mem = {
                "total_gib": round(int(p[0]) / 1024, 1),
                "used_gib": round(int(p[1]) / 1024, 1),
                "avail_gib": round(int(p[2]) / 1024, 1),
            }

    disk: Dict[str, Any] = {}
    dl = [l.strip() for l in sec.get("DISK", []) if l.strip()]
    if dl:
        p = dl[0].split()
        if len(p) >= 4:
            disk = {"total": p[0], "used": p[1], "avail": p[2], "use_pct": p[3]}

    ck_opd = [l.strip() for l in sec.get("CKPTS_OPD", []) if l.strip()]
    ck_grpo = [l.strip() for l in sec.get("CKPTS_GRPO", []) if l.strip()]
    traces = {"opd": 0, "grpo": 0}
    for l in sec.get("TRACES", []):
        if l.startswith("opd="):
            try:
                traces["opd"] = int(l.split("=", 1)[1])
            except ValueError:
                pass
        if l.startswith("grpo="):
            try:
                traces["grpo"] = int(l.split("=", 1)[1])
            except ValueError:
                pass

    jsons: Dict[str, Dict[str, Any]] = {}
    for k in sec:
        if k.startswith("JSON:"):
            rel = k.split("JSON:", 1)[1]
            v = _json_section(sec, k)
            if isinstance(v, dict):
                jsons[rel] = v

    def state_for(a: str, b: str) -> Optional[Dict[str, Any]]:
        x, y = jsons.get(a), jsons.get(b)
        if x and y:
            return x if int(x.get("step", -1)) >= int(y.get("step", -1)) else y
        return y or x

    opd = state_for("state.json", "results/stage3/state.json")
    grpo = state_for("grpo/state.json", "results/stage3/grpo/state.json")
    gates = jsons.get("results/stage3/gates.json") or jsons.get("gates.json") or {}
    if opd and opd.get("gates"):
        merged = dict(gates)
        merged.update(opd.get("gates", {}))
        gates = merged

    any_opd_proc = any("stage3_opd.py" in p or "run_stage3.sh" in p for p in procs)
    any_grpo_proc = any("stage3_grpo.py" in p for p in procs)
    any_prep_proc = any(("bench_stage3.py" in p or "pod_prep.py" in p or "teacher_prep.py" in p) for p in procs)

    phase = "idle"
    if any_grpo_proc:
        phase = "3B"
    elif any_opd_proc:
        phase = "3A"
    elif any_prep_proc:
        phase = "prep"
    elif grpo and int(grpo.get("step", 0)) > 0:
        phase = "3B"
    elif opd and int(opd.get("step", 0)) > 0:
        phase = "3A"

    running = bool(any_opd_proc or any_grpo_proc or any_prep_proc)
    tail = sec.get("TAIL", [])
    # If a JSON file is missing, state is empty.
    return {
        "running": running,
        "state": "running" if running else "stopped",
        "phase": phase,
        "procs": procs,
        "gpu": gpu,
        "mem": mem,
        "disk": disk,
        "checkpoints": {"opd": ck_opd, "grpo": ck_grpo},
        "traces": traces,
        "logs": [l.strip() for l in sec.get("LOGFILES", []) if l.strip()],
        "tail": tail,
        "opd": opd,
        "grpo": grpo,
        "gates": gates,
        "evals": {
            "gpqa32": jsons.get("results/stage3/gpqa32_2m.json"),
            "milestone": jsons.get("results/stage3/milestone/summary.json"),
            "ruler": jsons.get("results/stage3/ruler_diag.json"),
        },
        "uploads": {
            "opd": jsons.get("hf_upload_done.json"),
            "opd_rolling": jsons.get("hf_rolling_status.json"),
        },
    }


class Collector:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.lock = threading.Lock()
        self.data: Dict[str, Any] = {"state": "loading", "updated_at": None, "error": None}
        self.stop_evt = threading.Event()
        self.wake_evt = threading.Event()
        self._last_lium = 0.0
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _run_probe(self) -> str:
        script = REMOTE_SCRIPT.replace("__OUT__", shlex.quote(self.args.out_dir))
        if self.args.local:
            return subprocess.check_output(
                ["bash", "-c", script], timeout=25, text=True, stderr=subprocess.PIPE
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
            cmd, input=script, timeout=30, text=True, stderr=subprocess.PIPE
        )

    def poll_once(self) -> None:
        try:
            raw = self._run_probe()
            snap = parse_probe(raw)
            now = time.time()
            lium_info = self.data.get("lium")
            if self.args.pod_id and (now - self._last_lium >= 60 or lium_info is None):
                fr = fetch_lium_pod(self.args.pod_id)
                if fr is not None:
                    lium_info = fr
                self._last_lium = now
            snap["lium"] = lium_info
            snap["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S WIB", time.gmtime(now + 7 * 3600))
            snap["poll_interval_s"] = self.args.interval
            snap["error"] = None
            with self.lock:
                self.data = snap
        except Exception as e:
            with self.lock:
                self.data = {
                    **self.data,
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S WIB", time.gmtime(time.time() + 7 * 3600)),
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
<title>Stage 3 Companion — OPD + GRPO</title>
<style>
:root{
  --bg:#0b1020; --panel:#121a30; --panel2:#18223d; --line:#263257;
  --txt:#e7edf8; --muted:#8ea0c2; --dim:#657699;
  --green:#35d07f; --blue:#5aa9ff; --purple:#b18cff; --amber:#ffb454; --red:#ff6b7a; --cyan:#58d6e8;
}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(1200px 700px at 15% -10%,#17234a 0%,var(--bg) 55%);color:var(--txt);
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px;line-height:1.45}
.wrap{max-width:1480px;margin:0 auto;padding:18px 20px 50px}
header{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;margin-bottom:16px}
h1{font-size:19px;margin:0;letter-spacing:.2px}
.badge{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--line);border-radius:999px;padding:4px 10px;background:var(--panel);color:var(--muted)}
.badge.live{color:var(--green);border-color:#1f6b48}.badge.warn{color:var(--amber);border-color:#6b4e1f}
.badge.fail{color:var(--red);border-color:#6b2530}.badge.info{color:var(--blue);border-color:#24456f}
.dot{width:8px;height:8px;border-radius:50%;background:currentColor;box-shadow:0 0 10px currentColor}
button{background:var(--panel2);color:var(--txt);border:1px solid var(--line);border-radius:8px;padding:7px 11px;cursor:pointer;font-family:inherit;font-size:12px}
button:hover{border-color:var(--blue);color:var(--blue)}
.grid{display:grid;gap:14px}
.cols4{grid-template-columns:repeat(4,minmax(0,1fr))}
.cols3{grid-template-columns:repeat(3,minmax(0,1fr))}
.cols2{grid-template-columns:repeat(2,minmax(0,1fr))}
.card{background:linear-gradient(180deg,var(--panel) 0%,#0f172b 100%);border:1px solid var(--line);border-radius:14px;padding:14px 15px;overflow:hidden}
.card h3{margin:0 0 10px;font-size:12px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.7px}
.big{font-size:24px;font-weight:700;letter-spacing:-.3px}
.sub{color:var(--muted);font-size:12px}
.tiny{color:var(--dim);font-size:11px}
.row{display:flex;justify-content:space-between;gap:10px;padding:3px 0}
.row b{font-weight:600}
.progress{height:9px;background:#0a1224;border:1px solid var(--line);border-radius:999px;overflow:hidden;margin:7px 0 4px}
.progress > i{display:block;height:100%;background:linear-gradient(90deg,var(--blue),var(--purple));width:0%}
.progress.green > i{background:linear-gradient(90deg,#20b56b,var(--green))}
.kv{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;font-size:12px}
.kv span{color:var(--muted)}
.kv b{text-align:right;font-weight:600}
canvas{width:100%;height:210px;display:block}
.legend{display:flex;gap:14px;font-size:11px;color:var(--muted);margin-top:4px;flex-wrap:wrap}
.legend i{display:inline-block;width:10px;height:3px;vertical-align:middle;margin-right:5px;border-radius:2px}
.gate{border:1px solid var(--line);border-radius:10px;padding:10px 12px;background:#0d1529;margin-bottom:8px}
.gate.pass{border-color:#1f6b48}.gate.fail{border-color:#6b2530}.gate.warn{border-color:#6b4e1f}
pre{margin:0;background:#080e1c;border:1px solid var(--line);border-radius:10px;padding:10px;overflow:auto;max-height:380px;font-size:11px;line-height:1.5;color:#cfe0ff}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{text-align:left;padding:5px 7px;border-bottom:1px solid #1c2744}
th{color:var(--muted);font-weight:600}
td.r,th.r{text-align:right}
.err{background:#2a1118;border:1px solid #6b2530;color:#ffb3bc;padding:9px 12px;border-radius:10px;margin-bottom:12px;white-space:pre-wrap}
.tag{display:inline-block;border:1px solid var(--line);border-radius:6px;padding:1px 6px;color:var(--muted);font-size:11px;margin-right:4px}
@media(max-width:1100px){.cols4{grid-template-columns:repeat(2,1fr)}.cols3{grid-template-columns:1fr}.cols2{grid-template-columns:1fr}}
@media(max-width:640px){.cols4{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Stage 3 Companion <span class="tiny">· on-policy OPD + gated GRPO</span></h1>
      <div class="tiny" id="updated">connecting...</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
      <span class="badge" id="phaseBadge"><span class="dot"></span><span>phase</span></span>
      <span class="badge" id="stateBadge"><span class="dot"></span><span>state</span></span>
      <button onclick="refresh()">Refresh now</button>
    </div>
  </header>

  <div id="errBox"></div>

  <div class="grid cols4" id="topCards"></div>

  <div class="grid cols2" style="margin-top:14px">
    <div class="card"><h3>On-policy reverse KL + replay KL</h3><canvas id="klChart"></canvas><div class="legend" id="klLegend"></div></div>
    <div class="card"><h3>Rollout cycles (truncation / throughput)</h3><canvas id="rollChart"></canvas><div class="legend" id="rollLegend"></div></div>
  </div>

  <div class="grid cols2" style="margin-top:14px">
    <div class="card"><h3>Gates &amp; checkpoints</h3><div id="gatesBox"></div></div>
    <div class="card"><h3>Milestone evaluations</h3><div id="evalBox"></div></div>
  </div>

  <div class="grid cols2" style="margin-top:14px">
    <div class="card"><h3>Phase 3B · GRPO</h3><div id="grpoBox"></div><canvas id="grpoChart" style="height:170px;margin-top:8px"></canvas></div>
    <div class="card"><h3>Processes / pod</h3><div id="procBox"></div></div>
  </div>

  <div class="card" style="margin-top:14px"><h3>Live log tail</h3><pre id="tailBox">loading...</pre></div>
</div>

<script>
let snapshot = null;
const $ = id => document.getElementById(id);
const fmt = (x, d=1) => (x===null || x===undefined || Number.isNaN(x)) ? '—' : Number(x).toFixed(d);
const fmtM = x => (x===null || x===undefined) ? '—' : (Number(x)/1e6).toFixed(2)+'M';
const pct = x => (x===null || x===undefined) ? '—' : (100*Number(x)).toFixed(1)+'%';
const dur = s => { if(s===null || s===undefined) return '—'; s=Math.max(0,Math.round(s)); if(s<3600) return Math.round(s/60)+'m'; return (s/3600).toFixed(1)+'h'; };

function esc(s){ return String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }

function kv(rows) {
  return `<div class="kv">` + rows.map(([k,v]) => `<span>${esc(k)}</span><b>${v}</b>`).join('') + `</div>`;
}

function render(d) {
  snapshot = d;
  $('updated').textContent = `last update: ${d.updated_at || '—'} · poll ${d.poll_interval_s || '?'}s`;
  $('errBox').innerHTML = d.error ? `<div class="err">${esc(d.error)}</div>` : '';

  const phase = d.phase || 'idle';
  $('phaseBadge').className = 'badge ' + (phase==='3A'?'info':phase==='3B'?'live':phase==='prep'?'warn':'');
  $('phaseBadge').innerHTML = `<span class="dot"></span><span>phase ${esc(phase)}</span>`;
  const running = !!d.running;
  $('stateBadge').className = 'badge ' + (running ? 'live' : 'warn');
  $('stateBadge').innerHTML = `<span class="dot"></span><span>${running ? 'running' : 'stopped'}</span>`;

  const opd = d.opd || {};
  const hist = opd.history || [];
  const cycles = opd.cycles || [];
  const last = hist[hist.length-1] || {};
  const cyc = cycles[cycles.length-1] || {};
  const target = opd.target_onpolicy_tokens || 12000000;
  const onp = opd.onpolicy_tokens_seen || 0;
  const frac = Math.min(1, onp / Math.max(1,target));
  const step = opd.step || 0, total = opd.total_steps || 0;
  const recentTps = hist.slice(-20).map(h=>h.tok_s).filter(x=>x!==null && x!==undefined);
  const avgTps = recentTps.length ? recentTps.reduce((a,b)=>a+b,0)/recentTps.length : null;
  const tokensPerStep = step>0 ? (opd.tokens_seen||0)/step : ((opd.seq_len||16384)*2);
  const remSteps = Math.max(0, total - step);
  const eta = (avgTps && remSteps>0) ? (remSteps * tokensPerStep / avgTps) : null;
  const grpo = d.grpo || {};
  const ghist = grpo.history || [];
  const glast = ghist[ghist.length-1] || {};
  const lium = d.lium || {};
  const gpu = d.gpu || {};
  const mem = d.mem || {};
  const disk = d.disk || {};

  const podRows = [
    ['pod', esc(lium.huid || lium.name || '—')],
    ['rate', lium.price_per_hour!=null ? '$'+fmt(lium.price_per_hour,2)+'/h' : '—'],
    ['spent', lium.spent_usd!=null ? '$'+fmt(lium.spent_usd,2)+' / $'+fmt(lium.spend_cap_usd,0) : '—'],
    ['uptime', esc(lium.uptime || '—')],
    ['deadline', esc(lium.removal_scheduled_at || '—')],
  ];

  $('topCards').innerHTML = `
    <div class="card">
      <h3>Phase 3A · on-policy OPD</h3>
      <div class="big">${fmtM(onp)} <span class="sub">/ ${fmtM(target)} on-policy</span></div>
      <div class="progress"><i style="width:${(100*frac).toFixed(1)}%"></i></div>
      <div class="row"><span class="sub">step ${step} / ${total||'—'}</span><span class="sub">${pct(frac)} complete</span></div>
      ${kv([
        ['total tokens', fmtM(opd.tokens_seen||0)],
        ['on-policy resp tokens', fmtM(opd.onpolicy_response_tokens_seen||0)],
        ['replay tokens', fmtM(opd.replay_tokens_seen||0)],
        ['recent throughput', avgTps!=null ? fmt(avgTps,0)+' tok/s' : '—'],
        ['ETA', eta!=null ? dur(eta) : '—'],
        ['latest rKL / fKL', `${fmt(last.rollout_kl,4)} / ${fmt(last.replay_kl,4)}`],
        ['last step tok/s', last.tok_s!=null ? fmt(last.tok_s,0) : '—'],
        ['wall', last.wall_min!=null ? fmt(last.wall_min,1)+'m' : '—'],
      ])}
    </div>
    <div class="card">
      <h3>Latest rollout cycle · ${cyc.cycle!=null ? '#'+cyc.cycle : '—'}</h3>
      <div class="big">${cyc.rollouts!=null ? cyc.rollouts : '—'} <span class="sub">rollouts</span></div>
      <div class="progress ${ (cyc.trunc_rate||0)>0.7 ? '' : 'green'}"><i style="width:${(100*(cyc.closed_rate||0)).toFixed(1)}%"></i></div>
      ${kv([
        ['truncated', cyc.rollouts!=null ? `${cyc.truncated}/${cyc.rollouts} · ${pct(cyc.trunc_rate)}` : '—'],
        ['closed / boxed', cyc.rollouts!=null ? `${pct(cyc.closed_rate)} / ${pct(cyc.boxed_rate)}` : '—'],
        ['avg response', cyc.avg_response_tokens!=null ? fmt(cyc.avg_response_tokens,0)+' tok' : '—'],
        ['decode tok/s', cyc.decode_tok_s!=null ? fmt(cyc.decode_tok_s,0) : '—'],
        ['rep loops', cyc.rep_loops!=null ? cyc.rep_loops : '—'],
        ['batch / max_pad', `${cyc.rollout_batch_size ?? '—'} / ${cyc.max_pad ?? '—'}`],
        ['cycles / trace files', `${cycles.length} / ${d.traces?.opd ?? 0}`],
        ['latest step trunc', last.trunc_rate_last_cycle!=null ? pct(last.trunc_rate_last_cycle) : '—'],
      ])}
    </div>
    <div class="card">
      <h3>GPU · ${esc(gpu.name || '—')}</h3>
      <div class="big">${gpu.mem_used_mib!=null ? fmt(gpu.mem_used_mib/1024,1) : '—'} <span class="sub">/ ${gpu.mem_total_mib!=null ? fmt(gpu.mem_total_mib/1024,1) : '—'} GiB</span></div>
      <div class="progress"><i style="width:${gpu.mem_total_mib? (100*gpu.mem_used_mib/gpu.mem_total_mib).toFixed(1):0}%"></i></div>
      ${kv([
        ['utilization', gpu.util_pct!=null ? fmt(gpu.util_pct,0)+'%' : '—'],
        ['mem utilization', gpu.mem_util_pct!=null ? fmt(gpu.mem_util_pct,0)+'%' : '—'],
        ['power', gpu.power_w!=null ? `${fmt(gpu.power_w,0)} / ${fmt(gpu.power_limit_w,0)} W` : '—'],
        ['temperature', gpu.temp_c!=null ? fmt(gpu.temp_c,0)+' °C' : '—'],
        ['sys RAM', mem.total_gib!=null ? `${fmt(mem.used_gib,1)} / ${fmt(mem.total_gib,1)} GiB` : '—'],
        ['disk', disk.total ? `${disk.used} used / ${disk.total} (${disk.avail} free)` : '—'],
      ])}
    </div>
    <div class="card">
      <h3>Pod / billing</h3>
      ${kv(podRows)}
      <div style="margin-top:10px">${kv([
        ['phase 3B step', grpo.step!=null ? grpo.step : '—'],
        ['GRPO rollout tokens', grpo.rollout_tokens!=null ? fmtM(grpo.rollout_tokens) : '—'],
        ['GRPO reward', glast.avg_reward!=null ? fmt(glast.avg_reward,3) : '—'],
        ['GRPO KL / clip', glast.kl!=null ? `${fmt(glast.kl,4)} / ${pct(glast.clip_frac)}` : '—'],
      ])}</div>
    </div>`;

  // Gates
  const gates = d.gates || {};
  const gateCards = [];
  if (gates['2m_onpolicy']) {
    const g = gates['2m_onpolicy'];
    let cls = 'gate';
    if (g.reverse_kl_gate_passed === true) cls += ' pass';
    else if (g.reverse_kl_gate_passed === false) cls += ' fail';
    if (g.rollout_truncation_gt_70pct) cls += ' fail';
    gateCards.push(`<div class="${cls}"><b>2M on-policy gate</b> ${g.reverse_kl_gate_passed===true?'✅':g.reverse_kl_gate_passed===false?'❌':'⏳'}
      <div class="sub">KL base ${fmt(g.reverse_kl_post_warmup_baseline,4)} → recent ${fmt(g.reverse_kl_recent,4)} · improvement ${g.reverse_kl_improvement!=null?pct(g.reverse_kl_improvement):'—'}</div>
      <div class="sub">trunc >70%: ${g.rollout_truncation_gt_70pct?'YES':'no'} · on-policy ${fmtM(g.onpolicy_tokens||0)}</div></div>`);
  } else {
    gateCards.push(`<div class="gate"><b>2M on-policy gate</b> <span class="sub">pending (${fmtM(onp)} / 2.00M)</span></div>`);
  }
  if (gates.high_trunc_cycles && gates.high_trunc_cycles.length) {
    gateCards.push(`<div class="gate warn"><b>High-truncation cycles</b> ${gates.high_trunc_cycles.length}
      <div class="sub">last: cycle ${gates.high_trunc_cycles[gates.high_trunc_cycles.length-1].cycle}, ${pct(gates.high_trunc_cycles[gates.high_trunc_cycles.length-1].trunc_rate)}</div></div>`);
  }
  const ck = d.checkpoints || {opd:[], grpo:[]};
  gateCards.push(`<div class="sub" style="margin-top:6px">OPD checkpoints: ${ck.opd.length}</div>
    <div class="tiny">${ck.opd.slice(0,4).map(x=>esc(x.split('/').slice(-1)[0])).join(' · ') || 'none yet'}</div>
    <div class="sub" style="margin-top:6px">GRPO checkpoints: ${ck.grpo.length}</div>
    <div class="tiny">${ck.grpo.slice(0,4).map(x=>esc(x.split('/').slice(-1)[0])).join(' · ') || 'none yet'}</div>`);
  $('gatesBox').innerHTML = gateCards.join('');

  // Evals
  const ev = d.evals || {};
  const rows = [];
  const gpqa32 = ev.gpqa32?.gpqa;
  if (gpqa32) {
    rows.push(`<tr><td>GPQA-32 @2M</td><td class="r">${gpqa32.correct}/${gpqa32.total}</td><td class="r">${pct(gpqa32.acc)}</td><td class="r">${pct(gpqa32.finished_acc)} (${gpqa32.finished_correct}/${gpqa32.finished})</td><td class="r">${pct(gpqa32.trunc_rate)}</td></tr>`);
  }
  const ms = ev.milestone || {};
  for (const [key,label] of [['gpqa_diamond','GPQA-198 @16K'],['aime_2026','AIME-2026 @48K']]) {
    const r = ms[key];
    if (r) {
      const fin = r.finished ? r.finished_correct/r.finished : 0;
      rows.push(`<tr><td>${label}</td><td class="r">${r.correct}/${r.n}</td><td class="r">${pct(r.acc)}</td><td class="r">${pct(fin)} (${r.finished_correct}/${r.finished})</td><td class="r">${pct((r.truncated||0)/Math.max(1,r.n))}</td></tr>`);
    }
  }
  let rulerTxt = '';
  if (ev.ruler?.ruler_exact) {
    rulerTxt = Object.entries(ev.ruler.ruler_exact).map(([len,b]) => `${Math.round(Number(len)/1024)}K avg ${pct(b.avg)}`).join(' · ');
  }
  $('evalBox').innerHTML = rows.length ? `<table><thead><tr><th>bench</th><th class="r">overall</th><th class="r">acc</th><th class="r">finished acc</th><th class="r">trunc</th></tr></thead><tbody>${rows.join('')}</tbody></table>${rulerTxt?`<div class="sub" style="margin-top:8px">RULER: ${esc(rulerTxt)}</div>`:''}` : `<div class="sub">No milestone eval JSONs yet.</div>`;

  // GRPO panel
  if (ghist.length) {
    $('grpoBox').innerHTML = kv([
      ['step', grpo.step],
      ['rollout tokens', fmtM(grpo.rollout_tokens||0)],
      ['last reward', glast.avg_reward!=null ? `${fmt(glast.avg_reward,3)} ± ${fmt(glast.reward_std,3)}` : '—'],
      ['correct / format', `${pct(glast.correct_rate)} / ${pct(glast.format_rate)}`],
      ['last KL / clip', `${fmt(glast.kl,4)} / ${pct(glast.clip_frac)}`],
      ['kind / source', esc((glast.kind||'—')+' / '+(glast.source||'—'))],
    ]);
  } else {
    $('grpoBox').innerHTML = `<div class="sub">GRPO has not started yet (gated on the 12M OPD milestone).</div>`;
  }

  // Processes
  $('procBox').innerHTML = (d.procs && d.procs.length)
    ? `<pre>${esc(d.procs.join('\n'))}</pre>`
    : `<div class="sub">No stage3 / benchmark process currently running.</div>`;
  $('tailBox').textContent = (d.tail && d.tail.length) ? d.tail.join('\n') : '(no log yet)';

  drawKl(hist);
  drawRoll(cycles);
  drawGrpo(ghist);
}

function setupCanvas(c){
  const dpr = window.devicePixelRatio || 1;
  const r = c.getBoundingClientRect();
  c.width = Math.max(300, Math.floor(r.width * dpr));
  c.height = Math.max(120, Math.floor(r.height * dpr));
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr,0,0,dpr,0,0);
  return {ctx, w:r.width, h:r.height};
}
function drawAxes(ctx,w,h,pad,yMin,yMax){
  ctx.clearRect(0,0,w,h);
  ctx.strokeStyle='#223154';ctx.lineWidth=1;
  ctx.beginPath();ctx.moveTo(pad.l,pad.t);ctx.lineTo(pad.l,h-pad.b);ctx.lineTo(w-pad.r,h-pad.b);ctx.stroke();
  ctx.fillStyle='#7c8fb5';ctx.font='10px ui-monospace,monospace';
  for(let i=0;i<=4;i++){
    const y=pad.t+(h-pad.t-pad.b)*i/4;
    ctx.strokeStyle='#192540';ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(w-pad.r,y);ctx.stroke();
    const val=yMax-(yMax-yMin)*i/4;
    ctx.fillText(val.toFixed(3),2,y+3);
  }
}
function drawLine(ctx,w,h,pad,pts,xMin,xMax,yMin,yMax,color){
  if(!pts.length) return;
  ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();
  pts.forEach((p,i)=>{
    const x=pad.l+(w-pad.l-pad.r)*((p[0]-xMin)/Math.max(1e-9,xMax-xMin));
    const y=pad.t+(h-pad.t-pad.b)*(1-((p[1]-yMin)/Math.max(1e-9,yMax-yMin)));
    if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);
  });
  ctx.stroke();
}
function drawKl(hist){
  const c=$('klChart'); const {ctx,w,h}=setupCanvas(c); const pad={l:44,r:12,t:12,b:22};
  const rk=hist.filter(x=>x.rollout_kl!=null).map(x=>[x.step,x.rollout_kl]);
  const fk=hist.filter(x=>x.replay_kl!=null).map(x=>[x.step,x.replay_kl]);
  const all=[...rk,...fk]; if(!all.length){ctx.clearRect(0,0,w,h);ctx.fillStyle='#657699';ctx.font='12px ui-monospace,monospace';ctx.fillText('no KL data yet',pad.l,40);return;}
  const xs=all.map(p=>p[0]), ys=all.map(p=>p[1]);
  const xMin=Math.min(...xs), xMax=Math.max(...xs);
  let yMin=Math.min(...ys), yMax=Math.max(...ys); if(yMax-yMin<1e-4){yMax+=0.001;yMin-=0.001;}
  yMin=Math.max(0,yMin*0.95); yMax=yMax*1.05;
  drawAxes(ctx,w,h,pad,yMin,yMax);
  drawLine(ctx,w,h,pad,rk,xMin,xMax,yMin,yMax,'#5aa9ff');
  drawLine(ctx,w,h,pad,fk,xMin,xMax,yMin,yMax,'#ffb454');
  $('klLegend').innerHTML='<span><i style="background:#5aa9ff"></i>rollout reverse KL</span><span><i style="background:#ffb454"></i>replay forward KL</span>';
}
function drawRoll(cycles){
  const c=$('rollChart'); const {ctx,w,h}=setupCanvas(c); const pad={l:52,r:12,t:12,b:22};
  if(!cycles.length){ctx.clearRect(0,0,w,h);ctx.fillStyle='#657699';ctx.font='12px ui-monospace,monospace';ctx.fillText('no rollout cycles yet',pad.l,40);$('rollLegend').innerHTML='';return;}
  const tr=cycles.map(x=>[x.cycle,x.trunc_rate]); const cl=cycles.map(x=>[x.cycle,x.closed_rate]);
  const xs=cycles.map(x=>x.cycle); const xMin=Math.min(...xs),xMax=Math.max(...xs);
  drawAxes(ctx,w,h,pad,0,1);
  drawLine(ctx,w,h,pad,tr,xMin,xMax,0,1,'#ff6b7a');
  drawLine(ctx,w,h,pad,cl,xMin,xMax,0,1,'#35d07f');
  $('rollLegend').innerHTML=`<span><i style="background:#ff6b7a"></i>truncation rate</span><span><i style="background:#35d07f"></i>closed rate</span><span>last ${fmt(cycles[cycles.length-1].decode_tok_s,0)} tok/s</span>`;
}
function drawGrpo(hist){
  const c=$('grpoChart'); const {ctx,w,h}=setupCanvas(c); const pad={l:48,r:12,t:10,b:20};
  const gh=hist.filter(x=>x.kl!=null);
  if(!gh.length){ctx.clearRect(0,0,w,h);ctx.fillStyle='#657699';ctx.font='12px ui-monospace,monospace';ctx.fillText('no GRPO data yet',pad.l,35);return;}
  const kl=gh.map(x=>[x.step,x.kl]);
  const xs=kl.map(p=>p[0]), ys=kl.map(p=>p[1]);
  let yMin=Math.max(0,Math.min(...ys)*0.9), yMax=Math.max(...ys)*1.1; if(yMax-yMin<1e-4)yMax=yMin+0.001;
  drawAxes(ctx,w,h,pad,yMin,yMax);
  drawLine(ctx,w,h,pad,kl,Math.min(...xs),Math.max(...xs),yMin,yMax,'#b18cff');
}

async function refresh(){
  try{
    const r=await fetch('/api/status?refresh=1',{cache:'no-store'});
    const d=await r.json(); render(d);
  }catch(e){ $('errBox').innerHTML=`<div class="err">dashboard fetch error: ${esc(e)}</div>`; }
}
async function tick(){
  try{
    const r=await fetch('/api/status',{cache:'no-store'});
    const d=await r.json(); render(d);
  }catch(e){}
}
refresh();
setInterval(tick, 8000);
window.addEventListener('resize', ()=>{ if(snapshot) render(snapshot); });
</script>
</body></html>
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
    ap.add_argument("--host", default="root@54.250.75.99")
    ap.add_argument("--port", type=int, default=41300)
    ap.add_argument("--known-hosts", default="")
    ap.add_argument("--out-dir", default="/workspace/nanbeige_s3")
    ap.add_argument("--pod-id", default="stage3a-pro6000")
    ap.add_argument("--local", action="store_true", help="read local filesystem instead of SSH")
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--listen", type=int, default=8787)
    ap.add_argument("--interval", type=int, default=10)
    args = ap.parse_args()

    collector = Collector(args)
    server = ThreadingHTTPServer((args.bind, args.listen), make_handler(collector))
    print(
        f"Stage 3 dashboard listening on http://{args.bind}:{args.listen} "
        f"(poll={args.interval}s, mode={'local' if args.local else args.host + ':' + str(args.port)})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        collector.stop_evt.set()


if __name__ == "__main__":
    main()
