#!/usr/bin/env python3
"""Minimal 5-tool XML harness for Tamaki-3B online SWE RL (GRPO / RLVR).

Matches Tamaki-3B's exact chat_template.jinja XML format and opencode's core
5-tool surface (`read`, `write`, `edit`, `glob`, `bash`) with a tiny system
prompt (~300 tokens) so the user task stays near sink=256 / inside W=4096.

This module is intentionally standalone (stdlib only) so it can run inside
Docker sandboxes or CPU rollout workers without Node/UI/LSP overhead.
"""
from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You are an autonomous coding agent. Solve the user's repository task by "
    "exploring concisely, making minimal targeted edits, and verifying with bash/tests. "
    "Do not repeat identical tool calls. When done and verified, reply clearly with a summary."
)

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file slice with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside the repo"},
                    "offset": {"type": "integer", "description": "1-indexed starting line (default 1)"},
                    "limit": {"type": "integer", "description": "Number of lines to read (default 200)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write complete contents to a file inside the repo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside the repo"},
                    "content": {"type": "string", "description": "Full file contents"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace an exact unique substring in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside the repo"},
                    "old_string": {"type": "string", "description": "Exact existing text (must match once)"},
                    "new_string": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files matching a glob pattern (capped to avoid context spam).",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern relative to repo root, e.g. '**/*.py'"},
                    "limit": {"type": "integer", "description": "Max entries to return (default 40)"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the repository root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 30, max 60)"},
                },
                "required": ["command"],
            },
        },
    },
]

_VALID_TOOLS = {t["function"]["name"]: set(t["function"]["parameters"]["properties"].keys()) for t in TOOLS_SCHEMA}
_IGNORE_DIRS = {".git", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".cache", "node_modules"}

_TC_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_FN_RE = re.compile(r"<function=([^\s>]+)>\s*(.*?)\s*</function>", re.S)
_PARAM_RE = re.compile(r"<parameter=([^\s>]+)>\n?(.*?)\n?</parameter>", re.S)


@dataclass
class ParsedCall:
    name: str
    args: dict[str, str]


@dataclass
class EpisodeStats:
    turns: int = 0
    tool_calls: int = 0
    valid_calls: int = 0
    malformed_calls: int = 0
    duplicate_calls: int = 0
    edits_made: int = 0
    finished: bool = False
    stopped_reason: str = ""
    seen_sigs: set[tuple[str, tuple[tuple[str, str], ...]]] = field(default_factory=set)


def parse_xml_tool_calls(text: str) -> tuple[list[ParsedCall], int]:
    """Parse Tamaki-3B XML tool calls. Returns (valid_calls, n_malformed)."""
    n_open = text.count("<tool_call>")
    n_close = text.count("</tool_call>")
    malformed = abs(n_open - n_close)
    calls: list[ParsedCall] = []

    for block in _TC_RE.findall(text):
        fm = _FN_RE.search(block)
        if not fm:
            malformed += 1
            continue
        fname, body = fm.group(1).strip(), fm.group(2)
        if fname not in _VALID_TOOLS:
            malformed += 1
            continue
        args: dict[str, str] = {}
        allowed = _VALID_TOOLS[fname]
        bad_param = False
        for pm in _PARAM_RE.finditer(body):
            pname, pval = pm.group(1).strip(), pm.group(2)
            if pname not in allowed:
                bad_param = True
                break
            args[pname] = pval
        if bad_param:
            malformed += 1
            continue
        calls.append(ParsedCall(name=fname, args=args))
    return calls, malformed


class RepoSandboxEnv:
    """Minimal 5-tool repo environment rooted at `repo_root`."""

    def __init__(self, repo_root: str | Path, max_read_chars: int = 12000, max_bash_chars: int = 8000):
        self.root = Path(repo_root).resolve()
        self.max_read_chars = max_read_chars
        self.max_bash_chars = max_bash_chars
        self.stats = EpisodeStats()

    def _resolve_safe(self, rel_path: str) -> Path | None:
        p = (self.root / rel_path).resolve()
        try:
            p.relative_to(self.root)
            return p
        except ValueError:
            return None

    def execute(self, call: ParsedCall) -> str:
        self.stats.tool_calls += 1
        sig = (call.name, tuple(sorted(call.args.items())))
        if sig in self.stats.seen_sigs:
            self.stats.duplicate_calls += 1
        else:
            self.stats.seen_sigs.add(sig)

        try:
            if call.name == "read":
                return self._do_read(call.args)
            if call.name == "write":
                return self._do_write(call.args)
            if call.name == "edit":
                return self._do_edit(call.args)
            if call.name == "glob":
                return self._do_glob(call.args)
            if call.name == "bash":
                return self._do_bash(call.args)
            return f"ERROR: unknown tool {call.name}"
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {type(e).__name__}: {e}"

    def _do_read(self, args: dict[str, str]) -> str:
        p = self._resolve_safe(args.get("path", ""))
        if p is None or not p.is_file():
            return f"ERROR: file not found: {args.get('path', '')}"
        offset = max(1, int(args.get("offset", "1") or "1"))
        limit = max(1, min(500, int(args.get("limit", "200") or "200")))
        lines = p.read_text(errors="replace").splitlines()
        chunk = lines[offset - 1 : offset - 1 + limit]
        out = "\n".join(f"{offset + i:5d}: {ln}" for i, ln in enumerate(chunk))
        if len(out) > self.max_read_chars:
            out = out[: self.max_read_chars] + "\n...[truncated]"
        self.stats.valid_calls += 1
        return out or "(empty slice)"

    def _do_write(self, args: dict[str, str]) -> str:
        p = self._resolve_safe(args.get("path", ""))
        if p is None:
            return f"ERROR: invalid path: {args.get('path', '')}"
        p.parent.mkdir(parents=True, exist_ok=True)
        content = args.get("content", "")
        p.write_text(content)
        self.stats.valid_calls += 1
        self.stats.edits_made += 1
        return f"OK: wrote {len(content)} chars to {p.relative_to(self.root)}"

    def _do_edit(self, args: dict[str, str]) -> str:
        p = self._resolve_safe(args.get("path", ""))
        if p is None or not p.is_file():
            return f"ERROR: file not found: {args.get('path', '')}"
        old = args.get("old_string", "")
        new = args.get("new_string", "")
        text = p.read_text(errors="replace")
        cnt = text.count(old)
        if not old or cnt == 0:
            return "ERROR: old_string not found"
        if cnt > 1:
            return f"ERROR: old_string matched {cnt} times (must be unique)"
        p.write_text(text.replace(old, new, 1))
        self.stats.valid_calls += 1
        self.stats.edits_made += 1
        return f"OK: edited {p.relative_to(self.root)}"

    def _do_glob(self, args: dict[str, str]) -> str:
        pat = args.get("pattern", "**/*").strip() or "**/*"
        limit = max(1, min(60, int(args.get("limit", "40") or "40")))
        matches: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [d for d in sorted(dirnames) if d not in _IGNORE_DIRS]
            for fn in sorted(filenames):
                rel = str((Path(dirpath) / fn).relative_to(self.root))
                if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(fn, pat):
                    matches.append(rel)
                    if len(matches) >= limit + 1:
                        break
            if len(matches) >= limit + 1:
                break
        self.stats.valid_calls += 1
        if not matches:
            return "(no matches)"
        truncated = len(matches) > limit
        out = "\n".join(matches[:limit])
        if truncated:
            out += f"\n... (truncated to first {limit} entries; narrow pattern)"
        return out

    def _do_bash(self, args: dict[str, str]) -> str:
        cmd = args.get("command", "").strip()
        if not cmd:
            return "ERROR: empty command"
        timeout = max(1, min(60, int(args.get("timeout", "30") or "30")))
        try:
            proc = subprocess.run(
                ["bash", "-lc", cmd],
                cwd=self.root,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            out = (proc.stdout + proc.stderr).strip()
            if len(out) > self.max_bash_chars:
                out = out[: self.max_bash_chars] + "\n...[truncated]"
            self.stats.valid_calls += 1
            return f"[exit={proc.returncode}]\n{out}"
        except subprocess.TimeoutExpired:
            return f"ERROR: command timed out after {timeout}s"


def compute_episode_reward(stats: EpisodeStats, tests_passed: bool, has_valid_patch: bool) -> float:
    """Verifiable GRPO reward shaping in [-0.5, 1.0]."""
    r = 1.0 if tests_passed else (0.10 if has_valid_patch else 0.0)
    r -= min(0.20, 0.10 * stats.malformed_calls)
    if stats.duplicate_calls >= 2:
        r -= 0.15
    if not stats.finished and stats.edits_made == 0:
        r -= 0.15
    return max(-0.5, min(1.0, r))


if __name__ == "__main__":
    # Quick stdlib self-test
    sample = (
        "<think>Let's inspect the file.</think>\n"
        "<tool_call>\n<function=glob>\n<parameter=pattern>\n*.py\n</parameter>\n</function>\n</tool_call>"
    )
    calls, bad = parse_xml_tool_calls(sample)
    assert bad == 0 and len(calls) == 1 and calls[0].name == "glob", (calls, bad)
    bad_sample = "<tool_call>\n<function=git status\n</parameter>\n</function>\n</tool_call>"
    calls2, bad2 = parse_xml_tool_calls(bad_sample)
    assert bad2 >= 1 and len(calls2) == 0, (calls2, bad2)
    print("[swe_rl_harness] self-test OK (valid parsed, T1-style broken XML rejected)")
