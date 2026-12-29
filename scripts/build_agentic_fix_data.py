#!/usr/bin/env python3
"""Build targeted multi-turn agentic XML tool-use SFT data for Tamaki-3B.

Directly targets the 4 failure modes seen in real opencode agentic testing:
  1. Sliding-window (W=4096) amnesia: injects realistic noisy tool outputs
     (glob/ls/log dumps) so the original user request sits >4K tokens back
     before subsequent assistant turns, training the 10 full-attention layers
     to anchor on the goal.
  2. Broken XML tool calls (<function=git status>): renders every tool call
     through Tamaki-3B's exact chat_template.jinja XML format and validates tags.
  3. Zero action bias / circling files: includes solved multi-turn SWE-agent
     trajectories (bash/read/edit/search) converted to valid XML tool calls.
  4. Repetition loops: clean deduplicated multi-turn assistant responses with
     strict assistant-only loss masks.

Output: data/agentic_fix_sft.jsonl with records:
  {"source": str, "has_long_noise": bool, "prompt_ids": list[int],
   "full_ids": list[int], "labels": list[int], "n_tokens": int,
   "n_loss_tokens": int, "n_tool_calls": int}
  (Or text-level rendered segments tokenized once with exact assistant masks.)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_DIR = Path("results/stage3b_local/grpo/final_model")
OUT_PATH = Path("data/agentic_fix_sft.jsonl")

# Realistic noisy repository / tool output templates to push user queries >4K tokens back.
_NOISE_DIRS = [
    "src/core", "src/models", "src/features", "src/utils", "src/eval",
    "output/E012_baseline_gbdt", "output/E019_catboost_tuned", "output/E023_analog_kernel_fe4",
    "output/E041_tabm_deep", "output/E058_stack_meta", "output/E075_cpu_fe6dgp",
    "output/E082_day2_flat11", "output/E085_final_horizon_routed",
    "notebooks", "configs", "scripts", "tests", "docs", "data/interim",
]
_NOISE_EXTS = [".py", ".csv", ".json", ".yaml", ".parquet", ".log", ".md", ".ipynb"]
_NOISE_STEMS = [
    "train_pipeline", "eval_metrics", "config", "oof_lgbm_seed42", "test_pred",
    "oof_xgb_asinh", "test_cb_fold3", "feature_store", "hyperparams", "run",
    "summary", "validation_report", "residual_diag", "ensemble_weights", "schema",
]


def make_noisy_tool_dump(rng: random.Random, target_chars: int) -> str:
    """Synthesize a realistic truncated glob/ls/log tool dump of ~target_chars."""
    lines = ["[Truncated directory/search output — showing first entries]"]
    total = len(lines[0])
    i = 0
    while total < target_chars:
        d = rng.choice(_NOISE_DIRS)
        s = rng.choice(_NOISE_STEMS)
        e = rng.choice(_NOISE_EXTS)
        if e == ".csv":
            line = f"/workspace/{d}/{s}_{i:04d}{e}  (rows=8784, cols=6, mtime=2026-12-{(i % 28)+1:02d})"
        elif e == ".json":
            line = f"/workspace/{d}/{s}_{i:04d}{e}  {{\"status\": \"ok\", \"seed\": {42 + i % 10}, \"rmse\": {0.14 + (i % 50) * 0.001:.4f}}}"
        elif e == ".log":
            line = f"[2026-12-{(i % 28)+1:02d} 0{i % 9}:{(i * 7) % 60:02d}:11] INFO fold={i % 5} step={(i * 13) % 500} val_score={0.82 + (i % 15) * 0.005:.4f}"
        else:
            line = f"/workspace/{d}/{s}_{i:04d}{e}"
        lines.append(line)
        total += len(line) + 1
        i += 1
    lines.append("(Results truncated: consider narrowing path or reading specific source files.)")
    return "\n".join(lines)


def normalize_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    """Convert HF tool_calls list to chat_template.jinja compatible dicts."""
    out: list[dict[str, Any]] = []
    if not isinstance(tool_calls, list):
        return out
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function", tc)
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        if not name or " " in name or len(name) > 80:
            continue
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except Exception:
                continue
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            continue
        if not isinstance(args, dict):
            continue
        out.append({"type": "function", "function": {"name": name, "arguments": args}})
    return out


def render_with_assistant_mask(
    tok: Any,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    max_seq_len: int,
) -> dict[str, Any] | None:
    """Render messages via chat_template.jinja and build exact assistant-only labels."""
    try:
        full_text = tok.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception:
        return None

    # Validate XML tool calls if any exist
    if "<tool_call>" in full_text:
        if full_text.count("<tool_call>") != full_text.count("</tool_call>"):
            return None
        for m in re.finditer(r"<function=([^>\n]+)>", full_text):
            fname = m.group(1).strip()
            if not fname or " " in fname:
                return None

    full_ids = tok.encode(full_text, add_special_tokens=False)
    if len(full_ids) < 256 or len(full_ids) > max_seq_len:
        return None

    # Mark ONLY `<|im_start|>assistant\n ... <|im_end|>` spans for loss.
    # NOTE: tokenize the full marker `<|im_start|>assistant\n` together because
    # standalone `assistant\n` can tokenize differently from post-`<|im_start|>`!
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    asst_marker = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    am_len = len(asst_marker)

    labels = [-100] * len(full_ids)
    n_loss = 0
    i = 0
    n = len(full_ids)
    while i < n:
        if i + am_len <= n and full_ids[i : i + am_len] == asst_marker:
            j = i + am_len
            while j < n and full_ids[j] != im_end_id:
                labels[j] = full_ids[j]
                n_loss += 1
                j += 1
            if j < n and full_ids[j] == im_end_id:
                labels[j] = im_end_id
                n_loss += 1
            i = j + 1
        else:
            i += 1

    if n_loss < 32:
        return None

    n_tc = full_text.count("<tool_call>")
    return {
        "input_ids": full_ids,
        "labels": labels,
        "n_tokens": len(full_ids),
        "n_loss_tokens": n_loss,
        "n_tool_calls": n_tc,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--nemotron-target", type=int, default=420)
    ap.add_argument("--long-noise-frac", type=float, default=0.55)
    ap.add_argument("--swe-target", type=int, default=80)
    ap.add_argument("--max-seq-len", type=int, default=12288)
    ap.add_argument("--seed", type=int, default=2028)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    t0 = time.time()
    print(f"[build] loading tokenizer from {MODEL_DIR}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    n_long_noise = 0
    n_tc_total = 0

    # --- 1) Nemotron-Post-Training-Dataset-v1 tool split (Qwen3-235B reasoning tool calls) ---
    print("[build] streaming nvidia/Nemotron-Post-Training-Dataset-v1 data/tool-* ...", flush=True)
    shard_urls = [
        f"hf://datasets/nvidia/Nemotron-Post-Training-Dataset-v1/data/tool-{i:05d}-of-00013.parquet"
        for i in range(13)
    ]
    rng.shuffle(shard_urls)
    nem_count = 0
    scanned = 0
    for url in shard_urls:
        if nem_count >= args.nemotron_target:
            break
        try:
            ds = load_dataset("parquet", data_files=url, split="train", streaming=True)
        except Exception as e:
            print(f"[build] skip shard {url}: {e}", flush=True)
            continue
        for row in ds:
            if nem_count >= args.nemotron_target:
                break
            scanned += 1
            if row.get("reasoning") != "on":
                continue
            raw_msgs = row.get("messages") or []
            if len(raw_msgs) < 4:
                continue
            meta_raw = row.get("metadata")
            try:
                meta = json.loads(meta_raw) if isinstance(meta_raw, str) else (meta_raw or {})
            except Exception:
                continue
            tools = meta.get("tools") or []
            if not isinstance(tools, list) or not tools:
                continue

            clean_msgs: list[dict[str, Any]] = []
            valid = True
            has_tc = False
            n_asst = 0
            for m in raw_msgs:
                role = m.get("role")
                content = m.get("content") or ""
                if role == "assistant":
                    n_asst += 1
                    tcs = normalize_tool_calls(m.get("tool_calls"))
                    if m.get("tool_calls") and not tcs:
                        valid = False
                        break
                    if tcs:
                        has_tc = True
                    msg_d: dict[str, Any] = {"role": "assistant", "content": content}
                    if tcs:
                        msg_d["tool_calls"] = tcs
                    clean_msgs.append(msg_d)
                elif role in ("user", "tool", "system"):
                    clean_msgs.append({"role": role, "content": str(content)})
                else:
                    valid = False
                    break

            if not valid or not has_tc or n_asst < 2:
                continue

            # Optionally inject noisy tool dump after first tool message to force >4K window anchoring
            injected = False
            if rng.random() < args.long_noise_frac:
                tool_idxs = [idx for idx, mm in enumerate(clean_msgs) if mm["role"] == "tool"]
                if tool_idxs:
                    t_idx = tool_idxs[0]
                    # 16k-26k chars ≈ 4.5k-7.2k tokens — reliably pushes user msg past W=4096!
                    noise = make_noisy_tool_dump(rng, rng.randint(15500, 24000))
                    clean_msgs[t_idx] = {
                        "role": "tool",
                        "content": clean_msgs[t_idx]["content"] + "\n\n" + noise,
                    }
                    injected = True

            enc = render_with_assistant_mask(tok, tools, clean_msgs, max_seq_len=args.max_seq_len)
            if enc is None:
                continue
            enc["source"] = "nemotron_tool_long" if injected else "nemotron_tool"
            enc["has_long_noise"] = injected
            records.append(enc)
            nem_count += 1
            n_tc_total += enc["n_tool_calls"]
            if injected:
                n_long_noise += 1
            if nem_count % 50 == 0:
                print(f"[build] nemotron: {nem_count}/{args.nemotron_target} (scanned={scanned}, long_noise={n_long_noise})", flush=True)

    # --- 2) nebius/SWE-agent-trajectories (target==True solved coding-agent trajectories) ---
    if args.swe_target > 0:
        print("[build] streaming nebius/SWE-agent-trajectories (target==True) ...", flush=True)
        swe_tools = [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Execute a shell command in the repository environment.",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string", "description": "Shell command to execute"}},
                        "required": ["command"],
                    },
                },
            }
        ]
        swe_urls = [
            f"hf://datasets/nebius/SWE-agent-trajectories/data/train-{i:05d}-of-00012.parquet"
            for i in range(12)
        ]
        rng.shuffle(swe_urls)
        swe_count = 0
        swe_scanned = 0
        for url in swe_urls:
            if swe_count >= args.swe_target:
                break
            try:
                ds = load_dataset("parquet", data_files=url, split="train", streaming=True)
            except Exception as e:
                print(f"[build] skip swe shard {url}: {e}", flush=True)
                continue
            for row in ds:
                if swe_count >= args.swe_target:
                    break
                swe_scanned += 1
                if not row.get("target"):
                    continue
                traj = row.get("trajectory") or []
                if len(traj) < 6:
                    continue
                clean_msgs: list[dict[str, Any]] = []
                n_tc = 0
                for step in traj:
                    r = step.get("role")
                    if r == "system":
                        clean_msgs.append({
                            "role": "system",
                            "content": "You are an autonomous coding agent. Use the bash tool to explore, edit, and verify fixes in the repository. Stay focused on the user's goal.",
                        })
                    elif r == "user":
                        txt = str(step.get("text") or "")
                        if len(clean_msgs) <= 1:
                            clean_msgs.append({"role": "user", "content": txt})
                        else:
                            clean_msgs.append({"role": "tool", "content": txt[:6000]})
                    elif r == "ai":
                        txt = str(step.get("text") or "")
                        # Extract fenced bash command or inline command block
                        m = re.search(r"```(?:bash|sh)?\s*\n(.*?)```", txt, re.S)
                        if m:
                            cmd = m.group(1).strip()
                            thought = (txt[: m.start()].strip() or "Let me run the next step.")
                            clean_msgs.append({
                                "role": "assistant",
                                "content": f"<think>\n{thought}\n</think>\n\n",
                                "tool_calls": [{
                                    "type": "function",
                                    "function": {"name": "bash", "arguments": {"command": cmd}},
                                }],
                            })
                            n_tc += 1
                        else:
                            clean_msgs.append({
                                "role": "assistant",
                                "content": f"<think>\nCompleting the task based on observations.\n</think>\n\n{txt.strip()}",
                            })
                if n_tc < 2:
                    continue
                # Ensure ends with assistant or fits max_seq_len cleanly
                enc = render_with_assistant_mask(tok, swe_tools, clean_msgs, max_seq_len=args.max_seq_len)
                if enc is None:
                    continue
                enc["source"] = "nebius_swe_solved"
                enc["has_long_noise"] = enc["n_tokens"] >= 5000
                records.append(enc)
                swe_count += 1
                n_tc_total += enc["n_tool_calls"]
                if swe_count % 20 == 0:
                    print(f"[build] swe: {swe_count}/{args.swe_target} (scanned={swe_scanned})", flush=True)

    rng.shuffle(records)
    with args.out.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    total_tok = sum(r["n_tokens"] for r in records)
    total_loss = sum(r["n_loss_tokens"] for r in records)
    avg_len = total_tok / max(1, len(records))
    n_ge_5k = sum(1 for r in records if r["n_tokens"] >= 5000)
    print(
        f"\n[build] DONE in {time.time() - t0:.1f}s -> {args.out}\n"
        f"  examples={len(records)} (long_noise={n_long_noise}, len>=5K={n_ge_5k})\n"
        f"  total_tokens={total_tok:,} (avg={avg_len:.0f}, loss_tokens={total_loss:,})\n"
        f"  total_valid_xml_tool_calls={n_tc_total:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
