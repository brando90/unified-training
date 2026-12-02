# Exp 08 Stage 1 Completion Receipt (`STAGE1_DONE.md`, 12-01-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/plan/STAGE1_DONE.md>
**Created:** 12-01-2026
**As of:** 12-01-2026
**Status:** STAGE 1 COMPLETE (CPU-staged and verified; not committed or pushed per instruction).

## 1. Frozen `PROTOCOL.md` SHA-256 (and Frozen Config SHA-256s)

- `PROTOCOL.md`: **`27730bd92ad086fc7bd6473af89ab0157829025330e2094654e812a0c6249ed3`**
- `configs/jr1.json`: `00a61b20bf7dfb5659902f6b8033030c346233aedeeae4136da8549412298b05` (exact byte match to Exp 03/04 `jr1.json`)
- `configs/exp07_cosine.json`: `25f63f7c2f90983a4e32beac446914f17e4960f317810c7aaedb58cdf070fac3` (exact byte match to Exp 07 `exp07_cosine.json`)

## 2. Files Created (and Index File Updated)

Created under `experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/`:
1. `README.md` - Experiment overview, 9-cell matrix, SHA-256 pins, and directory map.
2. `PROTOCOL.md` - Frozen pre-registration (`H8-primary` single primary contrast, fresh `df=2` and pooled `df=5` numerical pass rules, secondary contrasts `S8-1`..`S8-4`, measurement contract, and complete-denominator policy).
3. `results.md` - Pre-launch denominator ledger (`0/9` complete, `9/9` unstarted) and array `0-8` cell manifest.
4. `CKPT_exp08.md` - Durable continuation checkpoint (`<= 30`-line state block + dated event log).
5. `configs/jr1.json` - Byte-exact frozen config for `interleaved` and `stage_sorted` (`lr = 5e-6`, cosine).
6. `configs/exp07_cosine.json` - Byte-exact frozen config for `joint_prefix_rl_tail` (`lr = 5e-6`, cosine).
7. `build_schedules.py` - Fail-closed schedule staging script verifying `schedule_jr1_9001.jsonl` (`db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`) and generating/verifying `schedule_joint_prefix_rl_tail.jsonl` (`94891c27ccd2dea076eb47ba03a38e7dd6a664035de9ae364ad1b18d82d58ae6`).
8. `cells08.sbatch` - Sherlock `H100_SXM5` SLURM array runner (`#SBATCH -J jr1-e08`, `--mail-type=END,FAIL`, `--mail-user=brando.science@gmail.com`, fresh seeds `1104-1106` only, fail-closed hash and commit checks).
9. `submit_exp08.sh` - Sherlock submitter pinning `GPU_SKU=H100_SXM5` and `EXP08_ARRAY=0-8`, with preflight file checks and `JR1_TEST_ONLY=1` support.
10. `collect_exp08.sh` - Sherlock collector writing complete-denominator `collect/cell_metrics.json` (+ `.sha256`) and packing `collect/jr1_exp08_results_<stamp>.tgz` (+ `.sha256`) without weights or optimizer states.
11. `analyze_exp08.py` - Stdlib `collect_runs` mode plus fail-closed `run_analysis` mode pooling fresh `1104-1106` with sealed Exp 03/04 (`b3d66983...`) and Exp 07 (`395e7333...`) archives, writing `analysis/analysis_final.json`, `analysis/tables.md`, and three `ax.grid(True)` PNG figures.
12. `test_exp08.py` - Deterministic CPU unit checks (`CUDA_VISIBLE_DEVICES=""`).
13. `plan/plan.md` - Ordered Sherlock execution runbook, post-Exp 08 roadmap (`Exp 09A`, `Exp 09B`, `Exp 10` with GPU-hour budgets), freeze summary, and QA checklist.
14. `plan/helpers/qa.md` - Self-contained mid-effort QA audit prompt.
15. `plan/STAGE1_DONE.md` - This Stage 1 completion manifest.
16. `plan/FIX_DONE.md` - Stage 1 mid-effort QA fix log, updated `PROTOCOL.md` SHA-256, and verified CPU test pass counts.

Updated (single index file):
- `experiments/README.md` - Added the `experiments/08_qwen_confirmatory_order_replication_start_01Dec2026` row and updated header status (`12-01-2026`).

## 3. CPU Tests and Repository Checks Run (with Results)

All commands ran on CPU (`CUDA_VISIBLE_DEVICES=""`) with `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, and `XAI_API_KEY` unset:
- `pytest -v experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/test_exp08.py`: **`9 passed` (`0 failed`)** - verified frozen config SHA-256s and `tools check-frozen`, raw-byte schedule preservation and exact byte-for-byte parity with Exp 07 `build_schedules.py`, tiny-Qwen2 CPU replay order equivalence across all 3 schedule conditions, `bash -n` syntax and `H100_SXM5` / `EXP08_FREEZE_COMMIT` / seed `1104-1106` invariants on `cells08.sbatch` + `submit_exp08.sh` + `collect_exp08.sh`, `CONFIRMED` / `FAILED_TO_REPLICATE` / per-gate `INCOMPLETE` / secondary-gate / `tables.md` / tampered-hash handling in `analyze_exp08.py`, `ax.grid(True)` + explicit metric/split/`n`/subtraction-order axis labels across all 7 plot subplots, zero em dashes, zero local path leaks, and `<= 40` lines / `CC <= 10` across all functions in `build_schedules.py`, `analyze_exp08.py`, and `test_exp08.py`.
- Combined Exp 08 + Exp 07 + Exp 03 `pytest` suite (`test_exp08.py`, `test_exp07.py`, `test_analyze_jr1_final.py`, `jr1/test_evaluate.py`, `jr1/test_head_logps.py`, `jr1/sherlock/test_sherlock.py`): **`43 passed, 2 skipped` (`0 failed`)** (`2` skips are `math_verify`-dependent cases per `docs/agent-docs/build-and-dev.md`).
- Exp 03 `unittest` suite (`python -m unittest jr1.test_train test_jr1_campaign`): **`22 passed` (`0 failed`)**.
- Repository hygiene checks: `cmp -s AGENTS.md CLAUDE.md` **PASS** (exit `0`), `git diff --check` **PASS** (exit `0`, empty), `git status --short` confirms zero edits to `experiments/00_program/`..`07_*/`, `.gitignore`, `AGENTS.md`, or `CLAUDE.md`.

## 4. Exact Sherlock Launch Commands

Run on a Sherlock login node after committing Stage 1 to `origin/main`:

```bash
export JR1_STATE_ROOT=/scratch/users/brando9/ut_jr1
export EXP08_ROOT=$JR1_STATE_ROOT/exp08
S_SH=$JR1_STATE_ROOT/code/experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/sherlock
mkdir -p "$EXP08_ROOT"

git clone --depth 1 https://github.com/brando90/unified-training.git "$EXP08_ROOT/repo_sync" || \
  git -C "$EXP08_ROOT/repo_sync" pull --ff-only origin main
rm -rf "$EXP08_ROOT/code"
cp -a "$EXP08_ROOT/repo_sync/experiments/08_qwen_confirmatory_order_replication_start_01Dec2026" "$EXP08_ROOT/code"
git -C "$EXP08_ROOT/repo_sync" rev-parse HEAD > "$EXP08_ROOT/EXP08_FREEZE_COMMIT"
rm -rf "$EXP08_ROOT/repo_sync"

source "$S_SH/env.sh"
"$JR1_PY" "$EXP08_ROOT/code/build_schedules.py" \
  --source "$JR1_STATE_ROOT/runs/04/schedule_jr1_9001.jsonl" \
  --out-dir "$EXP08_ROOT/schedules" \
  --existing-jp "$JR1_STATE_ROOT/exp07/schedules/schedule_joint_prefix_rl_tail.jsonl"

JR1_TEST_ONLY=1 GPU_SKU=H100_SXM5 bash "$EXP08_ROOT/code/submit_exp08.sh"
EXP08_JOB=$(GPU_SKU=H100_SXM5 bash "$EXP08_ROOT/code/submit_exp08.sh" | tail -1)
echo "Submitted Exp 08 array: ${EXP08_JOB}_[0-8]"
```

## 5. What Could Not Be Verified Locally

Could not verify live Sherlock `sbatch --test-only` queueing, on-cluster SHA-256 staging against `/scratch/users/brando9/ut_jr1/runs/04/schedule_jr1_9001.jsonl`, `H100_SXM5` GPU execution, or optional local unit checks requiring `pyahocorasick` / `math_verify` (`jr1.test_data` and 2 skipped `jr1/test_evaluate.py` cases), because Sherlock is unreachable from this host and local GPUs were intentionally excluded (`CUDA_VISIBLE_DEVICES=""`).
