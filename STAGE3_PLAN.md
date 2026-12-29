# Stage 3 Plan — On-Policy Distillation + Gated GRPO (`10G_loopshare_8KV`)

Status: **implementation complete; local pilot gate PASSED (2026-12-24); Phase 3A stopped at the 2M trainer gate (reverse-KL improvement below 15%) on 2026-12-24; no continuation to 12M or Phase 3B without a new decision**.  

Implementation status (2026-12-24):
- `src/kl.py` reverse-KL analytic backward + `tests/test_kl.py` — done, gradient verified (`max_diff < 2e-09`).
- `src/reward.py` + `tests/test_reward.py` — done, adversarial cases covered.
- `scripts/stage3_data.py` — done, bounded stream scans + synthetic backfill; `--dry-data` OK.
- `scripts/stage3_opd.py` — done, resumable + gated; tiny end-to-end smoke and stop/resume smoke OK.
- `scripts/stage3_grpo.py` — done, LoRA + group sampling + reward + KL-to-reference; tiny end-to-end smoke OK.
- `scripts/run_stage3.sh` — done, local/A100 modes with 2M and 12M gates.
- **A100 Phase 3A run (2026-12-24, RTX PRO 6000 on Lium): stopped at the 2M on-policy gate.**
  - Reached `77` steps, `2,015,232` on-policy tokens, `8` rollout cycles, `69.8 min` wall.
  - Gate details (`results/stage3_pod/gates.json`): post-warmup reverse-KL baseline `0.18834`, recent `0.16823`, improvement `10.68%` vs required `15%`; **gate failed**. Rollout truncation last cycle was `43.75%` (below the `70%` abort threshold).
  - Run exited with code `3` (`2M gate ABORTED (trainer gate)`); no milestone eval, no 12M continuation, no Phase 3B.
  - Saved and locally copied: `results/stage3_pod/{state.json,gates.json,train.log,run_stage3.log}` (including step-50 checkpoint upload attempt; final weights not uploaded because the run stopped at the gate).
  - Spend: ~`$2.27` of the `$15` Stage 3 cap (starting balance `$55.01` -> `$52.74`); no active pod.
- Local pilot note: the plan’s “4K QLoRA/OPD smoke” was substituted with a tiny 2x2-layer synthetic-model smoke because a 3B teacher+student pair does not fit in 16 GiB VRAM; see `TRAINING_CHECKLIST.md` §6.
Goal: test whether on-policy teacher feedback (reverse-KL distillation on the student's own rollouts) plus a gated verifiable-RL phase can break the `8KV` reasoning plateau (~66% finished accuracy) that off-policy forward-KL distillation could not.

Lium balance at plan time (2026-12-24, after destroying `golden-matrix-c6`): **`$55.01`**. Lium credit valid until **2027-03-21**. Dec 2026 quotes: **1×A100-80GB ≈ `$0.60/h`**, 1×RTX 5090 `$0.45/h`.

## 0. Where we are (evidence for Stage 3)

Baseline = Stage 2 v2 final, 49.55M tokens / 756 steps, `seq_len=8192`, `W=4096`, `sink=256`, lr `5e-6`, 7.35h on 1×A100 ([s2v2_state.json](results/a100_s2v2/s2v2_state.json)).

| Benchmark | @ 16K | @ 48K | @ 131,072 | Finished acc | Still truncated | Rep loops | Stock base |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPQA-Diamond (198) | 56.06% | 59.09% | **61.62%** (122/198) | **64.88%** (109/168) | 30 (15.2%) | 4 | 89.40% |
| AIME 2026 (30) | 20.00% | 33.33% | **40.00%** (12/30) | **63.16%** (12/19) | 11 (36.7%) | 4 | 95.08% |

Source: [summary.json](results/a100_s2v2/eval128k/summary.json).

Key facts:

1. **Zero (`0/41`) items that generated past 48K ever finished.** Every solved item in Pass 3 finished under `48K` (max `47,360` tok). Longer decode only gave dithering loops more room.
2. **Finished accuracy is pinned at ~66%** across S1 (250M tokens, GPQA-32 66.7%), S2 v2 (49.5M tokens, GPQA 64.9% / AIME 63.2%), and both benchmarks.
3. **It is not context memory.** `prompt_forgot = 0/32` in diagnostics; RULER retrieval stayed strong.
4. **It is not a saturated KL fix.** S2 used off-policy teacher-forced forward KL + answer-heavy weights (`thinking 0.5×`, `answer 4.0×`, post-window `1.5×`; [stage2_v2.py:163](scripts/stage2_v2.py:163), [stage2_v2.py:173](scripts/stage2_v2.py:173)) on closed `<= 8000`-token traces. Forward KL rewards broad support and never visits student-generated loop states.

Diagnosis ranking: (a) exposure bias + missing termination/commit signal → primary; (b) off-policy answer-heavy loss + 8K max training sequence → strong contributors; (c) possible 10-global-KV capacity ceiling → main uncertainty; (d) sink size → secondary (revisit later, not during Stage 3).

## 1. Decision and scope

**Proceed with a lean, gated Stage 3 on `8KV` now. Cap total spend at `$15` / `24h` A100.**

- **Do** run Phase 3A (on-policy OPD/GKD) as the primary experiment.
- **Do** run Phase 3B (LoRA-GRPO) only after 3A clears its milestone gate.
- **Do not** start `4KV` / `2KV` until Stage 3 runs its course. If a working on-policy recipe cannot lift 8KV finished accuracy above ~70–72%, fewer global slots are very unlikely to fix reasoning.
- **Do not** buy longer-context forward-KL (Option A) or 8×5090 for this stage. 1×RTX 5090 (32GB) cannot fit full-param teacher+student (~44.9GB static).
- **Realistic planning range (not a guarantee):** finished accuracy low-to-mid 70s; overall GPQA ~65–75%, AIME ~50–65%. Parity with the stock `89.40% / 95.08%` base card is not expected at this budget.

## 2. Hypotheses Stage 3 tests

| Gate | Hypothesis | Prediction if true |
|---|---|---|
| 3A | Exposure bias + loop dithering is the primary cause | Reverse KL on student rollouts reduces `Wait`/`Let's` loops and truncation rate; finished accuracy rises |
| 3A | Forward KL saturation was the bottleneck | Reverse KL improves where S2's 49.5M forward-KL tokens did not |
| 3B | Sparse verifiable reward adds over dense distillation | Gated GRPO lifts overall accuracy and shortens answers |
| Fallback | 10 global KV slots are a hard capacity ceiling | Both 3A and 3B stall near ~66–70% finished → stop 8KV scaling, revisit architecture before 4KV/2KV |

## 3. Phase 3A — On-policy OPD/GKD (primary, 15M training tokens)

### Init and guardrails

- **Init:** `10G_loopshare_8KV_S2v2/final_model` (`alfiwillianz/KVLoop`; same weights as `shima-ai/Tamaki-3B-Preview` base / `checkpoints/Tamaki-3B-preview`). Never re-init from stock.
- **Architecture:** `10G/44` logical slots, loop-share, `W=4096`, `sink=256`. Do not change sink mid-run.
- **Cap:** `seq_len=16384`, prompts capped at `512` tokens, response cap `14272–14848` tokens (keep prompt + response `<= 16,384`).
- **Data discipline:** never train on GPQA Diamond or AIME 2026 — evals only.
- **No head+tail splicing.** Filter closed traces; do not select only the shortest trace.

### Data mix (per 15M-token epoch)

| Component | Share | Tokens | Details |
|---|---:|---:|---|
| On-policy student rollouts | 80% | 12M | 60% OpenR1-Math-220k train prompts (problem text only), 25% OpenThoughts3 science/STEM, 10% OpenCodeReasoning, 5% Nemotron tool-calling prompts |
| Offline replay | 20% | 3M | Curated closed long-CoT traces with genuine `</think >`, 8K–16K tokens, verified-correct where available; 5–10% synthetic retrieval/multi-needle/var-tracking (preserve RULER); 5% tool-call/abstention traces (preserve honest abstention) |

Include prompts of 200–600 tokens so the model sees prompts longer than the 256-token sink.

### Rollout generation

- Student current weights; `temperature=0.8`, `top_p=0.95`, `top_k=20`; `max_new = min(14272, 16384 - prompt_len)`.
- Generate 32 rollouts per refresh cycle (16 prompts × 2 samples), ~`0.25–0.4M` tokens.
- Train **8–12 optimizer steps** per cycle at `32,768` tokens/step (`seq_len=16384`, `grad_accum=2`), then regenerate. Rollout lag `<= 12` steps.
- **Keep truncated rollouts** at weight `0.25` (do not drop): the per-token KL still penalizes loop tokens. Log truncation rate every cycle.

### Loss

- **On-policy (rollout) batch:** per-token reverse KL(`student || teacher`):
  - response tokens weight `1.0`, prompt/pad `0`;
  - final-answer / `\boxed{}` tokens weight `2.0×` (not 4×);
  - thinking tokens weight `1.0×` (not 0.5×);
  - no post-window multiplier in 3A; keep 1.0 through the full 16K window.
- **Exact analytic full-vocab gradient** must include the `-KL` scalar term: for per-token `L = Σ_v p_s(v) (log p_s(v) − log p_t(v))`, `dL/dz_j = p_s,j (log p_s,j − log p_t,j − L)`. Do **not** reuse the existing forward-KL analytic gradient.
- **Replay batch:** existing forward KL + `CE 0.1`, with answer weight `2×` and thinking `1×`.
- **Stability fallback:** GKD generalized JSD with `β=0.9` ([GKD, ICLR 2024](https://arxiv.org/abs/2306.13649)); reverse KL is the default ([Thinking Machines OPD, Oct 2025](https://thinkingmachines.ai/blog/on-policy-distillation/)).

### Optimizer, batch, memory

- Full-parameter trunk; embeddings and `lm_head` frozen; FP32 master weights (as S2, avoids BF16 AdamW underflow; see [A100_Plan.md](A100_Plan.md)).
- Muon (2D trunk) + AdamW (RMSNorms), **lr `2e-6`** (range `1.5–3e-6`), 10% warmup, cosine to `0.1×`, weight decay `0.01`, grad clip `1.0`.
- Batch `16,384 × 2 = 32,768` tokens/step; 12M on-policy tokens ≈ **375 steps**.
- Peak target `< 76 GiB`: teacher micro-batch `2` for scoring, student `ckpt_every=2`, `lm_chunk=1024`. If peak `> 78 GiB`: teacher micro-batch `1`, student `ckpt_every=1`.
- Checkpoints every `N` steps with `optimizer.pt` (rolling, atomic, hardlink-staged HF backup) per [TRAINING_CHECKLIST.md](TRAINING_CHECKLIST.md).

### Cost estimate (1×A100 80GB, `$0.60/h`)

| Work | Time |
|---|---:|
| 12M rollout generation (519 tok/s measured) | ~6.4h |
| 15M teacher-scored tokens (~1.6K tok/s) | ~2.6h |
| Updates + overhead | ~1–2h |
| **Phase 3A total** | **~10–11h → `$6–7`** |

## 4. Phase 3B — Gated LoRA-GRPO (5–8M rollout tokens)

Start only if the 3A milestone gate passes (Section 5).

- **LoRA** rank `32`, `α=64` on attention + MLP; AdamW 8-bit; lr `3e-5`; grad checkpointing.
- **Prompts:** OpenR1-Math-220k train prompts with verified numeric/symbolic answers + non-GPQA science MC from MMLU train subsets (choices shuffled per rollout). Never GPQA Diamond or AIME 2026.
- **Sampling:** group size `G=8`; `temperature=0.8`, `top_p=0.95`, `top_k=20`, `max_new=12K`.
- **Reward:**
  - `+1.0` exact verifier match (math_verify/sympy for math; exact letter for MC);
  - `+0.1` valid `</think >` + `\boxed{...}` format;
  - `0.0` wrong, no partial credit;
  - length shaping: no penalty below 8K; `−0.1` per 1K tokens above 8K; `−0.2` if it hits 12K without EOS.
- **GRPO:** group-normalized advantage, clip `0.2`, KL to the 3A reference policy with `β=0.02–0.05`.
- **Cost:** 5–8M rollout tokens → ~2.7–4.3h generation + 2–3h training → **5–7h → `$3–4`**.

## 5. Gates, aborts, and milestones

| Checkpoint | Criterion | Action |
|---|---|---|
| **Local pilot gate** | Verifier unit tests pass; reverse-KL gradient matches autograd; 4K QLoRA/OPD smoke runs end-to-end; eval parser smoke OK | Only then rent A100 |
| **2M on-policy tokens** (~`$1.5–2`) | GPQA-32 finished `<= 68%` **and** truncation down `< 5` points | Abort 3A and stop |
| | rollout truncation at 16K `> 70%` | Prompts too hard / loop explosion — fix prompt mix or shorten `max_new` before more spend |
| | reverse KL not down `>= 15%` from post-warmup | Stop and tune loss/lr |
| **12M OPD tokens (full milestone)** | GPQA-198 @16K + AIME-30 @48K + 32-item diag (RULER) | Proceed to 3B only if GPQA **finished ≥ 72%** or AIME **finished ≥ 75%**, and RULER did not regress |
| | otherwise | Stop, write up the negative result, preserve remaining budget |
| **5–8M GRPO tokens (final gate)** | GPQA **overall ≥ 65%** and AIME **overall ≥ 45%** | Declare Stage 3 success; otherwise do not scale 8KV further |

**Hard caps:** `$15` Stage 3 total, `24h` A100 wall time, no silent continuation past a failed gate. Report **finished accuracy separately from overall accuracy** — the finished number is the real reasoning signal. Auto-destroy the pod as soon as `summary.json` lands.

## 6. Eval recipe (match base card)

- `enable_thinking=True`, `temperature=0.6`, `top_p=0.95`, `top_k=20`.
- Keep `SDPBackend.CUDNN_ATTENTION`, fixed KV buckets, zero-copy ring buffer, slot-24 `mask_glob_as_slide`, `CUDAGraph` ([TRAINING_CHECKLIST.md](TRAINING_CHECKLIST.md)).
- Report `overall`, `finished`, `truncated`, `rep_loops` at `16K` and `48K` (and `131K` only for the final release table).
- Public HF eval sets ready: `Idavidrein/gpqa`, `MathArena/aime_2026`, plus `hmmt`, `livecodebench`, `AA-LCR` sets listed in [TRAINING_CHECKLIST.md](TRAINING_CHECKLIST.md).

## 7. Implementation checklist (before renting)

1. **`src/kl.py`**: add `online_reverse_kl_analytic_backward` with the `-KL` term and `grad_scale = 1.0 / grad_accum`; unit test against autograd (`max_diff < 1e-5`).
2. **`scripts/stage3_opd.py`**: rollout loop (student `generate` with KV ring), teacher scoring (`teacher-micro-batch 2`), replay batching, 8–12 steps per refresh cycle, reverse-KL + replay loss, Muon/AdamW, resumable state (`results/stage3/state.json`), rolling checkpoints + HF backup, abort gates.
3. **Verifier/reward module** (e.g. `src/reward.py`): math_verify/sympy exact match, MC letter parser, format check, length shaping; unit tests + adversarial cases (empty, truncated, multi-boxed, malformed XML).
4. **`scripts/stage3_grpo.py`**: LoRA r=32 attach/detach, group sampling `G=8`, reward scoring, advantage normalization, KL-to-reference; smoke test.
5. **`scripts/run_stage3.sh`**: pod entrypoint (clone repo, install deps, flex-attention preflight, HF auth fail-fast, pull S2 v2 init, init eval baseline, run 3A, milestone eval, run 3B if gate passes, tar results).
6. **Data builders** for OpenR1-Math-220k, OpenThoughts3, OpenCodeReasoning, Nemotron tool-calling, MMLU train subsets; bounded stream scans with `--max-scanned` + synthetic backfill.
7. **Local 5060 Ti pilot** (free, Dec 24–Jan 1): verifier + reward tests; QLoRA rank 16–32, seq 2K–4K, batch 1–2, 1–3M tokens; OPD data-loader and eval-parser smoke.
8. **Docs:** add Stage 3 lessons to [TRAINING_CHECKLIST.md](TRAINING_CHECKLIST.md); keep `STAGE3_PLAN.md` updated with measured gate outcomes.

## 8. Budget and schedule

| Item | Time | Cost | Balance |
|---|---|---:|---:|
| Starting Lium balance (2026-12-24) | — | — | `$55.01` |
| Local 5060 Ti pilot | Dec 24–Jan 1 (free) | `$0` | `$55.01` |
| Phase 3A OPD (12M + 3M replay) | ~10–11h | `$6–7` | ~`$48–49` |
| Milestone eval (GPQA-198/16K + AIME-30/48K) | ~1–2h | `$1–2` | ~`$46–48` |
| Phase 3B LoRA-GRPO (if gated in) | ~5–7h | `$3–4` | ~`$42–45` |
| **Stage 3 total cap** | **24h** | **`$15` hard cap** | — |
| Reserved for 4KV / 2KV | later | `$8–12` | — |

Schedule target: local pilot Dec 24–Jan 1; if pilot passes, rent 1×A100 secure (`min_ram_gb>=100`, `min_disk_gb>=500`, `max_price_per_gpu_hour<=1.0`, budget `$40–45`, deadline `24h`), run 3A, evaluate, then 3B only if the gate passes.

## 9. Risks and fallbacks

| Risk | Mitigation |
|---|---|
| Reverse-KL instability / teacher-student divergence | Fallback to GKD JSD `β=0.9`; lower lr to `1.5e-6`; reduce answer weight to `1.5×`; monitor KL curve and top-1 entropy |
| 16K cap still truncates AIME | Optional **32K OPD extension** (`<= 10M` tokens, `seq_len=32768`, teacher micro-batch 1, `lm_chunk=1024`) only if 3A shows truncation `> 50%` and clears the milestone gate; budget ~$8–12 |
| Rollout generation slower than 519 tok/s | Drop to `8M` on-policy tokens; rely on the 2M-token abort gate before overrunning |
| Reward hacking in 3B | No partial credit; group-normalized advantage; KL `β 0.02–0.05`; length shaping; verify formatting reward can't dominate correctness reward |
| VRAM > 78 GiB at 16K | Teacher micro-batch 1, student `ckpt_every=1`; fall back to `seq_len=12288` only with explicit gate decision |
| 3A fails milestone gate | Stop; treat as evidence for the 10-global-KV capacity ceiling; revisit architecture (global slot allocation, sink size, long-CoT capacity) before spending on 4KV/2KV |
| Pod orphaned / budget leak | Watchdog destroys pod when `summary.json` lands; hard safety timer at `start + 24h`; `lium ps` check |

## 10. Deliverables

- Stage 3 model (`10G_loopshare_8KV_S3` / `Tamaki-3B-v0.2`): `final_model/` + eval JSONs for GPQA-198 and AIME-30 at `16K` / `48K` (and `131K` final table).
- `results/stage3/`: `state.json`, `gates.json`, `train.log`, milestone evals, rollout traces.
- Updated HF model card with full `16K → 48K → 131K` tables, finished vs overall breakdown, and honest limitations.
- Repository updates: `scripts/stage3_opd.py`, `scripts/stage3_grpo.py`, `scripts/run_stage3.sh`, `src/kl.py`, reward module, unit tests, and `TRAINING_CHECKLIST.md` updates.

## References

- Stage 3 design analysis: [DeepSeek research: Stage 3 design](t3-thread://v2/ab3dbb05-3fa5-46e9-a080-1269d9e18c39/thread:delegated-task:command%3Amcp%3Ac36d916e-4824-4efe-8076-95cea2bd15f1%3Adelegate-task%3A06e7ca71-033c-419b-b7f1-26c21ff55c92)
- [GKD: On-Policy Learning from Rich Feedback](https://arxiv.org/abs/2306.13649) (ICLR 2024)
- [Thinking Machines: On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) (Oct 2025)
- [Nanbeige4.3-3B model card](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (stock base: GPQA-Diamond `89.40%`, AIME 2026 `95.08%`)
- [A100_Plan.md](A100_Plan.md), [TRAINING_CHECKLIST.md](TRAINING_CHECKLIST.md), [results/a100_s2v2/eval128k/summary.json](results/a100_s2v2/eval128k/summary.json)
