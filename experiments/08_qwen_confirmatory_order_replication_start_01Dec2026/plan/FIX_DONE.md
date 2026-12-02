# Exp 08 Stage 1 Mid-Effort QA Fixes (`FIX_DONE.md`, 12-01-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/plan/FIX_DONE.md>

**Created:** 12-01-2026
**As of:** 12-01-2026

**TLDR:** Resolved all 3 Major and 3 Minor Stage 1 mid-effort QA findings inside `experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/` without altering `H8-primary` or any frozen config/schedule SHA-256, updated the recomputed `PROTOCOL.md` SHA-256 (`27730bd92ad086fc7bd6473af89ab0157829025330e2094654e812a0c6249ed3`) across all Stage 1 docs, and verified standalone (`9 passed`) and combined (`43 passed, 2 skipped`) CPU `pytest` suites plus repository hygiene checks.

## 1. Changes Applied Per Finding

- **`MAJOR-1` (`analyze_exp08.py` secondary gates and `analysis/tables.md` alignment with `PROTOCOL.md`):**
  - Replaced the cross-condition `INCOMPLETE` wipeout in `_eval_secondary_gates` with per-gate and per-contrast completeness checks (`_classify_retention`, `_rl_tail_dominant`, `_eval_s8_1`, `_diff_arc_forgetting`, `_eval_s8_2`, `_eval_s8_3`) so an incomplete `joint_prefix_rl_tail` cell never forces complete `interleaved` or `stage_sorted` contrasts to `INCOMPLETE`.
  - Added `fresh_mean_ge_minus_2pp` (and `fresh_mean_pp`) from `cohorts["fresh_n3"]` to `decisions["S8_1"]` (`PROTOCOL.md:115`).
  - Added boolean differential-forgetting flags `ss_minus_int_forgetting_confirmed` and `jp_minus_ss_forgetting_confirmed` checking `ci_hi < 0.0 and n_neg == 6` (or `"INCOMPLETE"` when incomplete) in `decisions["S8_2"]` (`PROTOCOL.md:124`).
  - Updated `_fmt_pval_note`, `_fmt_incomplete_note`, `_fmt_stat`, `_fmt_diff`, and `_render_tables_md` to render `(p-val=n/a, unadjusted sign-flip p=...)` on all complete secondary `n = 6` contrast cells (`PROTOCOL.md:82`), append Section 4 rendering `contrasts_vs_exp03_pooled_n6` across all 6 Exp 03 methods and all 7 metrics (`S8-4`, `PROTOCOL.md:131-132`), and append worst-case `[0, 1]` sensitivity bounds (`wc [...]`) whenever `worst_case_mean_bounds` is present (`PROTOCOL.md:138`).
  - Kept every function in `analyze_exp08.py` at `<= 40` lines and cyclomatic complexity `<= 10`.
- **`MAJOR-2` (`test_exp08.py` `pytest` namespace isolation):**
  - Removed top-level `sys.path.insert(...)` and bare `import analyze_exp08` / `import build_schedules` statements from `test_exp08.py`.
  - Loaded `analyze_exp08.py` (`exp08_analyze`) and `build_schedules.py` (`exp08_build_schedules`, plus `exp07_build_schedules`) via `importlib.util.spec_from_file_location` without registering `sys.modules["build_schedules"]`, and scoped `EXP03_EXPT` via `monkeypatch.syspath_prepend` inside `test_cpu_tiny_replay_equivalence_across_three_arms`. Combined `pytest` of Exp 08 + Exp 07 + Exp 03 now passes in both collection orders (`0` failures).
- **`MAJOR-3` (`test_exp08.py` function length, cyclomatic complexity, self-AST check, and runtime path-leak scan):**
  - Split the over-long verdict test into `test_collect_runs_and_confirmed_verdict`, `test_failed_to_replicate_and_partial_gate_isolation`, and `test_incomplete_denominators_and_tamper_guards`, and split the plot/hygiene test into `test_plot_grid_and_axis_labels` and `test_prose_hygiene_and_ast_limits` (with helpers `_runtime_leak_tokens`, `_assert_no_prose_or_path_leaks`, and `_assert_ast_limits`), keeping every function in `test_exp08.py` `<= 40` lines and `CC <= 10`.
  - Included `"test_exp08.py"` in `_assert_ast_limits(("build_schedules.py", "analyze_exp08.py", "test_exp08.py"))`.
  - Removed all literal local host/workspace substrings and the `if p.name != "test_exp08.py":` self-exemption, replacing them with generic regex `r"/(?:lfs|dfs|Users|home)/|(?<!\\)\.(?:gemini|claude)/"` plus dynamic runtime host/workspace checks over every `.md`, `.py`, `.sh`, and `.sbatch` file in `EXP08` and `experiments/README.md`.
- **`MINOR-1` (`EXP08_FREEZE_COMMIT` provenance and SLURM GPU constraint):**
  - Updated `submit_exp08.sh` to read `"$EXP08_ROOT/EXP08_FREEZE_COMMIT"` (`tr -d '[:space:]'`) before falling back to `git -C "$EXP08_ROOT/code" rev-parse HEAD`.
  - Updated `collect_exp08.sh` to include `EXP08_FREEZE_COMMIT` and `squeue_launch.txt` in the collected manifest.
  - Added `#SBATCH -C GPU_SKU:H100_SXM5` to `cells08.sbatch`.
- **`MINOR-2` (`S8-3` MATH-500 `FORGETTING_CONFIRMED` boundary):**
  - Added `and mean <= -2.00 pp` to `S8-3` `FORGETTING_CONFIRMED` in `PROTOCOL.md` (`line 129`), matching `_classify_retention(..., -0.02, "RETENTION_WITHIN_2PP", "MODERATE_LOSS")` in `analyze_exp08.py`. `H8-primary` (`PROTOCOL.md:86-105`) and all frozen schedule/config hashes were left completely untouched.
- **`MINOR-3` (`analyze_exp08.py` subplot axis labels):**
  - Spelled out `(eval/gsm8k_test n=1,319, eval/math500 n=500, eval/arc_easy_test n=2,376)` and dynamic seed counts (`_seed_span_label`) in `_plot_paired_contrasts` `ylabel`s, and replaced hardcoded `n=6 seeds` with dynamic `_seed_span_label` in `_plot_lc_curves` `ylabel`.

## 2. Recomputed `PROTOCOL.md` SHA-256 (and Verified Unchanged Config Hashes)

- **`PROTOCOL.md` SHA-256 (new):** `27730bd92ad086fc7bd6473af89ab0157829025330e2094654e812a0c6249ed3`
  - Updated in: `plan/STAGE1_DONE.md`, `README.md`, `CKPT_exp08.md`, and `plan/plan.md`.
- **`configs/jr1.json` SHA-256 (unchanged):** `00a61b20bf7dfb5659902f6b8033030c346233aedeeae4136da8549412298b05`
- **`configs/exp07_cosine.json` SHA-256 (unchanged):** `25f63f7c2f90983a4e32beac446914f17e4960f317810c7aaedb58cdf070fac3`
- **Schedule SHA-256s (unchanged):** `schedule_jr1_9001.jsonl` `db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`; `schedule_joint_prefix_rl_tail.jsonl` `94891c27ccd2dea076eb47ba03a38e7dd6a664035de9ae364ad1b18d82d58ae6`.

## 3. Exact CPU Test and Hygiene Commands Executed

All commands below were run with `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, and `XAI_API_KEY` unset and `CUDA_VISIBLE_DEVICES=""`:

1. **Standalone Exp 08 `pytest`:**
   ```bash
   unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY XAI_API_KEY
   PYTHONPATH="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES="" python -m pytest -v \
     experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/test_exp08.py
   ```
   Result: **`9 passed` (`0 failed`, exit `0`)**.

2. **Combined Exp 08 + Exp 07 + Exp 03 `pytest` (both collection orders):**
   ```bash
   unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY XAI_API_KEY
   PYTHONPATH="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES="" python -m pytest -v \
     experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/test_exp08.py \
     experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/test_exp07.py \
     experiments/03_qwen_joint_reasoning_retention/expt_v1/test_analyze_jr1_final.py \
     experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/test_evaluate.py \
     experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/test_head_logps.py \
     experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/sherlock/test_sherlock.py
   ```
   Result: **`43 passed, 2 skipped` (`0 failed`, exit `0`)**.

3. **Exp 03 `unittest` suite:**
   ```bash
   unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY XAI_API_KEY
   (cd experiments/03_qwen_joint_reasoning_retention/expt_v1 && PYTHONPATH="" CUDA_VISIBLE_DEVICES="" python -m unittest -v jr1.test_train test_jr1_campaign)
   ```
   Result: **`22 passed` (`0 failed`, exit `0`)**.

4. **Repository parity, whitespace, and em-dash hygiene checks:**
   ```bash
   cmp -s AGENTS.md CLAUDE.md
   git diff --check
   CUDA_VISIBLE_DEVICES="" python3 -c 'import pathlib, sys; root=pathlib.Path("experiments/08_qwen_confirmatory_order_replication_start_01Dec2026"); bad=[str(p) for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts and "\u2014" in p.read_text(encoding="utf-8")]; sys.exit(1 if bad else 0)'
   ```
   Result: **`cmp -s AGENTS.md CLAUDE.md` exit `0`, `git diff --check` exit `0` (empty), em-dash scan `0` hits (exit `0`)**.
