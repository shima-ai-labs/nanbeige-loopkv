# Tamaki-3B Harness RL Draft (`Tamaki-3B-Code` / `v1.5`)

Goal: Train **Tamaki-3B** (hybrid KV `10G_loopshare_8KV`, `4.4×` smaller KV cache) on multi-turn repository-level coding tasks using **online GRPO / RLVR** with executable test-pass rewards — targeting the same capability class as **FrogNano-4B** (`microsoft/FrogNano-4B-2609`, `61.5%` SWE-bench Verified).

---

## 1. Why a Minimal 5-Tool Python Harness (Not `opencode` Directly)

| Property | Full `opencode` binary | Minimal Python 5-Tool RL Harness (`scripts/swe_rl_harness.py`) |
| :--- | :--- | :--- |
| System prompt overhead | `~2K–4K` tokens (pushes user issue outside `W=4096`) | **`~300–500` tokens** (task stays close to `sink=256`!) |
| Parallel sandboxes (`B=16–32`) | Heavy Node/TS/UI/LSP overhead | Thin Python subprocess/Docker exec, **~10× lighter** |
| Tool output hygiene | Truncated 100-line `glob` dumps poison attention | Strict per-tool byte/line caps + clean truncation notices |
| Reward determinism | Manual parsing | Direct `pytest` / test-suite exit code + patch diff checks |
| Compatibility | Native | **Exact same XML `<tool_call>` syntax & tool names** (`read`, `write`, `edit`, `glob`, `bash`) → drop-in for **`opencode`** and **`pi`** |

> **Bridge to real `opencode`:** Mix `~10–15%` episodes using the verbatim `opencode` system prompt + tool definitions in the final stage so there is zero prompt-shift gap when serving.

---

## 2. Tool Surface (Identical XML Format to `chat_template.jinja`)

1. `read(path, offset=1, limit=200)` — numbered file slice, hard cap `12,000` chars.
2. `write(path, content)` — atomic write inside repo root (path-traversal blocked).
3. `edit(path, old_string, new_string)` — exact unique replacement (fails cleanly if missing or ambiguous).
4. `glob(pattern, limit=40)` — sorted relative paths, ignores `.git`/`__pycache__`/`.venv`/`*.pyc`/`.cache`, hard cap `40` entries.
5. `bash(command, timeout=30)` — shell command inside sandbox cwd, capped `stdout+stderr` (`8,000` chars), blocks destructive host escapes.

Exact XML format produced/parsed:
```xml
<tool_call>
<function=edit>
<parameter=path>
src/foo.py
</parameter>
<parameter=old_string>
return a - b
</parameter>
<parameter=new_string>
return a + b
</parameter>
</function>
</tool_call>
```

---

## 3. Episode Loop & Reward Shaping (GRPO / RLVR)

- **Episode budget:** `max_turns = 20`, `max_ctx = 32768` (or `16384` for fast initial stage), `per_cmd_timeout = 30s`, hard stop on `3` identical consecutive tool calls (prevents infinite loops from wasting rollout compute).
- **Group size:** `G = 4–8` trajectories per issue (`temperature = 0.8`, `top_p = 0.95`).
- **Verifiable Reward (`R ∈ [-0.5, 1.0]`):**
  - `+1.00`: Held-out verification tests (`FAIL_TO_PASS` + `PASS_TO_PASS`) all pass inside clean Docker checkout.
  - `+0.10`: Valid non-empty `git diff` that applies cleanly and passes syntax check (`py_compile`) even if tests fail (dense early shaping, annealed to `0.0` later).
  - `-0.10`: Any malformed `<tool_call>` XML (invalid function name, unclosed tag, unknown parameter) — capped at `-0.20`/episode.
  - `-0.15`: Repeated identical `(tool, args)` call loop (`>= 2` duplicates) or hitting `max_turns` with zero edits.
- **Anti-Collapse & KL Anchor:**
  - Group-relative advantage `A_i = (R_i - mean(R)) / (std(R) + 1e-4)` (skip groups where all `R_i` are identical).
  - Mask non-assistant tokens (`system`, `user`, `<tool_response>`) — gradients flow **only** on assistant `<think>...</think>`, text, and `<tool_call>...</tool_call>`.
  - Small reverse-KL penalty (`beta = 0.02–0.04`) against the SFT/OPD anchor to preserve general reasoning and avoid format drift.

---

## 4. Staged Compute Plan

1. **Stage 0 (Tonight — Running Locally on RTX 5060 Ti):**
   - `BF16` LoRA SFT on `data/agentic_fix_sft.jsonl` (`500` multi-turn XML tool-use examples + `>4K` noise anchoring).
   - Gate: re-run `/mnt/active/irisxavalon` prompt in `opencode` — verify `0` broken XML calls, `0` user-goal amnesia, `0` Turn-8 loops.
2. **Stage 1 (Full-Weight SFT Polish on `v1.1`):**
   - Replay `agentic_fix_sft.jsonl` + larger SWE-agent solved trajectories (`2K–5K` examples) as a short full-weight pass on top of the `v1.1` A100 OPD checkpoint (`~$1–$2` on A100).
3. **Stage 2 (Online Harness GRPO / RLVR — `Tamaki-3B-Code` / `v1.5`):**
   - Containerized repo pool (SWE-smith / SWE-bench-style Python repos with `pytest` tests + synthetic TaskPilot-style bug mutations).
   - Start with `seq_len=16384`, `max_turns=16`, `G=4` on 1×A100/H100 (decoupled rollout workers + GPU learner); scale to `seq_len=32768–65536` once resolve rate climbs.
   - Monitor: `pass@1`, `valid_xml_rate`, `edit_rate`, `avg_turns`, `duplicate_call_rate`, `trunc_rate`, and `KL`.
