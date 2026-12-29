#!/usr/bin/env python3
"""Online SWE Harness GRPO / RLVR trainer for Tamaki-3B (`Tamaki-3B-Code`).

Upgraded for single 16 GB consumer GPUs (RTX 5060 Ti):
  - Single-model reference via `set_lora_enabled(model, False)` (saves ~8.3 GiB!)
  - Multi-turn `read`/`write`/`edit`/`glob`/`bash` XML loop via `swe_rl_harness.py`
  - Fast turn stopping on `</tool_call>` or `<|im_end|>`
  - Assistant-only masked chunked GRPO + Schulman k3 reverse-KL penalty
  - Adapter checkpointing, `state.json`, and `metrics.jsonl` logging

Quick dry-run (no GPU):
  python3 scripts/train_swe_rl.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "scripts"))
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from swe_rl_harness import (  # noqa: E402
    SYSTEM_PROMPT,
    TOOLS_SCHEMA,
    EpisodeStats,
    RepoSandboxEnv,
    compute_episode_reward,
    parse_xml_tool_calls,
)


@dataclass
class SWETask:
    task_id: str
    repo_dir: str
    prompt: str
    test_cmd: str


@dataclass
class EpisodeRollout:
    task_id: str
    input_ids: list[int]
    asst_mask: list[int]
    reward: float
    tests_passed: bool
    has_valid_patch: bool
    stats: EpisodeStats


def load_tasks(path: Path) -> list[SWETask]:
    tasks: list[SWETask] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        tasks.append(SWETask(
            task_id=str(d["id"]),
            repo_dir=str(d["repo_dir"]),
            prompt=str(d["prompt"]),
            test_cmd=str(d["test_cmd"]),
        ))
    return tasks


def check_patch_and_tests(work_dir: Path, test_cmd: str, timeout: int = 30) -> tuple[bool, bool]:
    has_valid_patch = False
    try:
        diff_proc = subprocess.run(["git", "diff", "--stat"], cwd=work_dir, capture_output=True, text=True, timeout=15)
        has_valid_patch = bool(diff_proc.stdout.strip())
    except Exception:
        has_valid_patch = False
    if not test_cmd:
        return False, has_valid_patch
    try:
        t_proc = subprocess.run(["bash", "-lc", test_cmd], cwd=work_dir, capture_output=True, text=True, timeout=timeout)
        return t_proc.returncode == 0, has_valid_patch
    except subprocess.TimeoutExpired:
        return False, has_valid_patch


def run_episode(
    task: SWETask,
    tok: Any,
    generate_fn: Callable[[str], str],
    max_turns: int = 10,
    max_ctx: int = 8192,
    test_timeout: int = 30,
    max_consec_dupes: int = 2,
) -> EpisodeRollout:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.prompt},
    ]

    with tempfile.TemporaryDirectory(prefix="tamaki_swe_") as tmp:
        work_dir = Path(tmp) / "repo"
        shutil.copytree(task.repo_dir, work_dir, symlinks=True)
        env = RepoSandboxEnv(work_dir, max_read_chars=6000, max_bash_chars=4000)
        consec_dupes = 0

        for turn in range(max_turns):
            env.stats.turns = turn + 1
            prompt_text = tok.apply_chat_template(
                messages, tools=TOOLS_SCHEMA, tokenize=False, add_generation_prompt=True
            )
            if len(tok.encode(prompt_text, add_special_tokens=False)) >= max_ctx - 512:
                env.stats.stopped_reason = "ctx_limit"
                break

            assistant_text = generate_fn(prompt_text)
            # Clean trailing stop artifacts
            messages.append({"role": "assistant", "content": assistant_text})

            calls, n_bad = parse_xml_tool_calls(assistant_text)
            env.stats.malformed_calls += n_bad

            if not calls and n_bad == 0:
                env.stats.finished = True
                env.stats.stopped_reason = "final_reply"
                break

            if not calls and n_bad > 0:
                messages.append({
                    "role": "tool",
                    "content": "ERROR: malformed <tool_call> XML. Use <tool_call><function=NAME><parameter=KEY>VAL</parameter></function></tool_call>.",
                })
                continue

            prev_dupes = env.stats.duplicate_calls
            for call in calls:
                out = env.execute(call)
                messages.append({"role": "tool", "content": out})

            if env.stats.duplicate_calls > prev_dupes:
                consec_dupes += 1
                if consec_dupes >= max_consec_dupes:
                    env.stats.stopped_reason = "dup_loop"
                    break
            else:
                consec_dupes = 0

        tests_passed, has_valid_patch = check_patch_and_tests(work_dir, task.test_cmd, timeout=test_timeout)
        reward = compute_episode_reward(env.stats, tests_passed=tests_passed, has_valid_patch=has_valid_patch)

    full_text = tok.apply_chat_template(messages, tools=TOOLS_SCHEMA, tokenize=False, add_generation_prompt=False)
    full_ids = tok.encode(full_text, add_special_tokens=False)[:max_ctx]
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    asst_marker = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    am_len = len(asst_marker)

    asst_mask = [0] * len(full_ids)
    i = 0
    while i < len(full_ids):
        if i + am_len <= len(full_ids) and full_ids[i : i + am_len] == asst_marker:
            j = i + am_len
            while j < len(full_ids) and full_ids[j] != im_end_id:
                asst_mask[j] = 1
                j += 1
            if j < len(full_ids) and full_ids[j] == im_end_id:
                asst_mask[j] = 1
            i = j + 1
        else:
            i += 1

    return EpisodeRollout(
        task_id=task.task_id,
        input_ids=full_ids,
        asst_mask=asst_mask,
        reward=reward,
        tests_passed=tests_passed,
        has_valid_patch=has_valid_patch,
        stats=env.stats,
    )


def compute_group_advantages(rollouts: list[EpisodeRollout]) -> list[float]:
    rewards = [r.reward for r in rollouts]
    mean_r = sum(rewards) / max(1, len(rewards))
    var = sum((x - mean_r) ** 2 for x in rewards) / max(1, len(rewards))
    std_r = math.sqrt(var)
    if std_r < 1e-6:
        return [0.0 for _ in rewards]
    return [(x - mean_r) / (std_r + 1e-4) for x in rewards]


def grpo_step_chunked(
    model: Any,
    rollouts: list[EpisodeRollout],
    advantages: list[float],
    kv_cfg: Any,
    kl_beta: float = 0.03,
    lm_chunk: int = 256,
    ckpt_every: int = 1,
    single_model_ref: bool = True,
) -> dict[str, float]:
    import torch
    import torch.nn.functional as F
    from distill_a100 import student_forward_fast
    from stage3_grpo import set_lora_enabled

    active = [(r, a) for r, a in zip(rollouts, advantages) if abs(a) > 1e-8 and sum(r.asst_mask[1:]) > 0]
    if not active:
        return {"skipped": 1.0, "pg_loss": 0.0, "kl": 0.0, "active": 0.0}

    inv_g = 1.0 / len(active)
    total_pg = 0.0
    total_kl = 0.0
    w_lm = model.lm_head.weight

    for rec, adv in active:
        x = torch.tensor(rec.input_ids, dtype=torch.long, device="cuda").unsqueeze(0)
        targets = x[0, 1:]
        mask = torch.tensor(rec.asst_mask[1:], dtype=torch.float32, device="cuda")
        n_tok = float(mask.sum().item())
        if n_tok <= 0:
            continue

        h_ref = None
        if single_model_ref and kl_beta > 0:
            set_lora_enabled(model, False)
            with torch.no_grad():
                h_ref = student_forward_fast(model, x, kv_cfg, ckpt_every=ckpt_every, compiled_mods=None).detach()
            set_lora_enabled(model, True)

        h_s = student_forward_fast(model, x, kv_cfg, ckpt_every=ckpt_every, compiled_mods=None)
        h_shift = h_s[:, :-1, :].detach()
        g_h = torch.zeros_like(h_s)

        L1 = h_shift.shape[1]
        for s in range(0, L1, lm_chunk):
            e = min(L1, s + lm_chunk)
            mc = mask[s:e]
            if float(mc.sum().item()) <= 0:
                continue
            hc = h_shift[0, s:e, :].detach().requires_grad_(True)
            logp_s = F.log_softmax(F.linear(hc, w_lm).float(), dim=-1)
            tok_lp = logp_s.gather(-1, targets[s:e].unsqueeze(-1)).squeeze(-1)

            pg_c = -(adv * tok_lp * mc).sum() / n_tok
            kl_c = torch.zeros((), device="cuda", dtype=torch.float32)
            if h_ref is not None and kl_beta > 0:
                with torch.no_grad():
                    hr_c = h_ref[0, s:e, :]
                    logp_r = F.log_softmax(F.linear(hr_c, w_lm).float(), dim=-1)
                    tok_lp_r = logp_r.gather(-1, targets[s:e].unsqueeze(-1)).squeeze(-1)
                diff = (tok_lp_r - tok_lp).clamp(-20.0, 20.0)
                kl_c = ((torch.exp(diff) - diff - 1.0) * mc).sum() / n_tok

            loss_c = (pg_c + kl_beta * kl_c) * inv_g
            loss_c.backward()
            g_h[0, s:e, :].copy_(hc.grad)
            total_pg += float(pg_c.item()) * inv_g
            total_kl += float(kl_c.item()) * inv_g
            del hc, logp_s, tok_lp, pg_c, kl_c, loss_c

        h_s.backward(g_h)
        del h_s, h_ref, g_h, x, targets, mask
        torch.cuda.empty_cache()

    return {"skipped": 0.0, "pg_loss": total_pg, "kl": total_kl, "active": float(len(active))}


def run_dry_test() -> None:
    class _DummyTok:
        def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
            out = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
            if add_generation_prompt:
                out.append("<|im_start|>assistant\n<think>\n")
            return "".join(out)

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 166101 if tok == "<|im_end|>" else 166100

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == "<|im_start|>assistant\n":
                return [166100, 66354, 13]
            return [hash(tok) % 100000 for tok in text.split()]

    tasks = load_tasks(Path("data/swe_rl_tasks/train_tasks.jsonl"))
    assert len(tasks) > 0
    task = tasks[0]
    tok = _DummyTok()
    r_bad = run_episode(task, tok, lambda _: "<tool_call>\n<function=git status\n</parameter>\n</function>\n</tool_call>", max_turns=2)
    assert not r_bad.tests_passed and r_bad.stats.malformed_calls >= 1
    print(f"[train_swe_rl] DRY-RUN OK! task={task.task_id} bad_reward={r_bad.reward:+.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--init-model", type=Path, default=Path("results/agentic_fix_local/final_model"))
    ap.add_argument("--tasks", type=Path, default=Path("data/swe_rl_tasks/train_tasks.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/swe_rl_local"))
    ap.add_argument("--kv-preset", default="10G_loopshare_8KV")
    ap.add_argument("--window-size", type=int, default=4096)
    ap.add_argument("--sink-tokens", type=int, default=256)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--max-new-per-turn", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--kl-beta", type=float, default=0.03)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lm-chunk", type=int, default=256)
    ap.add_argument("--save-every-steps", type=int, default=10)
    ap.add_argument("--resume-lora", type=Path, default=None)
    ap.add_argument("--start-step", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2029)
    args = ap.parse_args()

    if args.dry_run:
        run_dry_test()
        return

    import torch
    from transformers import AutoTokenizer
    from distill_a100 import build_kv_config, load_model
    from hybrid_kv import patch_nanbeige_hybrid_kv
    from stage3_grpo import apply_grpo_lora, lora_state_dict

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(args.tasks)
    total_steps = len(tasks) * args.epochs
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    print(
        f"=== LOCAL SWE HARNESS GRPO (SINGLE-MODEL REF) ===\n"
        f"init={args.init_model} | tasks={len(tasks)} epochs={args.epochs} total_steps={total_steps}\n"
        f"kv={args.kv_preset} W={args.window_size} sink={args.sink_tokens} | resume={args.resume_lora} start_step={args.start_step}\n"
        f"G={args.group_size} max_turns={args.max_turns} max_ctx={args.max_ctx} max_new={args.max_new_per_turn}\n"
        f"lora r={args.lora_rank} lr={args.lr} kl_beta={args.kl_beta} lm_chunk={args.lm_chunk}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.init_model, trust_remote_code=True)
    model = load_model(str(args.init_model))

    class _C:
        pass
    c = _C()
    c.num_hidden_layers = int(model.config.num_hidden_layers)
    c.num_loops = int(getattr(model.config, "num_loops", 2))
    kv_cfg = build_kv_config(args.kv_preset, c, args.window_size, args.sink_tokens)
    patch_nanbeige_hybrid_kv(model, kv_cfg)

    params = apply_grpo_lora(model, r=args.lora_rank, alpha=args.lora_rank * 2.0)
    if args.resume_lora is not None:
        sd = torch.load(args.resume_lora, map_location="cpu", weights_only=True)
        named = dict(model.named_parameters())
        loaded = 0
        for k, v in sd.items():
            if k not in named:
                raise KeyError(f"Resume LoRA key missing from model: {k}")
            named[k].data.copy_(v.to(device=named[k].device, dtype=named[k].dtype))
            loaded += 1
        print(f"[swe-rl] resumed {loaded} LoRA tensors from {args.resume_lora}", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    print(f"[swe-rl] trainable params={sum(p.numel() for p in params):,} | single-model ref active", flush=True)

    def _gen(prompt_text: str) -> str:
        ids = tok.encode(prompt_text, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device="cuda")
        model.eval()
        with torch.inference_mode():
            out = model.generate(
                inp,
                max_new_tokens=args.max_new_per_turn,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                top_k=20,
                eos_token_id=eos_id,
                use_cache=True,
            )
        txt = tok.decode(out[0, len(ids):], skip_special_tokens=True)
        # Keep only up to first </tool_call> if present to avoid runaway post-call chatter
        tc_end = txt.find("</tool_call>")
        if tc_end != -1:
            txt = txt[: tc_end + len("</tool_call>")]
        return txt

    metrics_path = args.out_dir / "metrics.jsonl"
    state_path = args.out_dir / "state.json"
    t_start = time.time()
    step = 0
    history: list[dict[str, Any]] = []

    for epoch in range(args.epochs):
        order = list(range(len(tasks)))
        random.shuffle(order)
        for ti in order:
            if args.max_steps > 0 and step >= args.max_steps:
                break
            step += 1
            if step <= args.start_step:
                continue
            task = tasks[ti]
            t0 = time.time()

            rollouts = [
                run_episode(task, tok, _gen, max_turns=args.max_turns, max_ctx=args.max_ctx)
                for _ in range(args.group_size)
            ]
            advs = compute_group_advantages(rollouts)
            torch.cuda.empty_cache()

            model.train()
            opt.zero_grad(set_to_none=True)
            m = grpo_step_chunked(
                model, rollouts, advs, kv_cfg,
                kl_beta=args.kl_beta, lm_chunk=args.lm_chunk, single_model_ref=True,
            )
            if not m["skipped"]:
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
                opt.step()
            else:
                gnorm = 0.0

            pass_rate = sum(1 for r in rollouts if r.tests_passed) / len(rollouts)
            edit_rate = sum(1 for r in rollouts if r.stats.edits_made > 0) / len(rollouts)
            bad_xml = sum(r.stats.malformed_calls for r in rollouts)
            mean_r = sum(r.reward for r in rollouts) / len(rollouts)
            avg_turns = sum(r.stats.turns for r in rollouts) / len(rollouts)
            peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
            dt = time.time() - t0
            rec = {
                "step": step,
                "epoch": epoch + 1,
                "task": task.task_id,
                "pass_rate": round(pass_rate, 3),
                "edit_rate": round(edit_rate, 3),
                "mean_reward": round(mean_r, 3),
                "bad_xml": bad_xml,
                "avg_turns": round(avg_turns, 2),
                "pg_loss": round(m["pg_loss"], 5),
                "kl": round(m["kl"], 5),
                "gnorm": round(gnorm, 4),
                "skipped": int(m["skipped"]),
                "peak_gib": round(peak_gib, 2),
                "dt_s": round(dt, 1),
                "wall_min": round((time.time() - t_start) / 60.0, 2),
            }
            history.append(rec)
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            state_path.write_text(json.dumps({
                "step": step,
                "total_steps": total_steps,
                "epoch": epoch + 1,
                "last": rec,
                "history": history[-100:],
            }, indent=2))
            print(
                f"[swe-rl] {step:3d}/{total_steps} (ep{epoch+1}) {task.task_id:24s} | "
                f"pass={pass_rate:.2f} edit={edit_rate:.2f} r={mean_r:+.3f} xml_bad={bad_xml} "
                f"turns={avg_turns:.1f} | kl={m['kl']:.4f} gn={gnorm:.3f} skip={int(m['skipped'])} "
                f"peak={peak_gib:.1f}G dt={dt:.1f}s",
                flush=True,
            )

            if args.save_every_steps > 0 and step % args.save_every_steps == 0:
                ckpt = args.out_dir / f"lora_step_{step:04d}.pt"
                torch.save(lora_state_dict(model), ckpt)
                print(f"[swe-rl] saved adapter {ckpt}", flush=True)

    final_ckpt = args.out_dir / "lora_final.pt"
    torch.save(lora_state_dict(model), final_ckpt)
    print(f"[swe-rl] DONE in {(time.time()-t_start)/60:.1f}m -> {final_ckpt}", flush=True)


if __name__ == "__main__":
    main()
