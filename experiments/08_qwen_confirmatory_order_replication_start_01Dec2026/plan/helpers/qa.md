# Self-Contained Mid-Effort QA Prompt for Exp 08 (12-01-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/plan/helpers/qa.md>
**Task title:** `[unified-training: Exp 08 mid-effort QA audit (pre-launch Stage 1 or post-collection Stage 2)]`
**Suggested reviewer setup (suggestion):** Opposite-company model at `medium` or `high` effort in read-only audit mode (for example, OpenAI Codex `gpt-5.4` / `gpt-6-astra` at `medium` effort or Anthropic Claude `claude-sonnet-5-5` / `claude-fable-5-1` at `medium` effort via CLI/IDE read-only plan mode; if running inside Antigravity, `gemini-pro-orchestrator` read-only plan mode).

Copy and paste the prompt block below into a fresh read-only reviewer session:

```text
You are running a read-only Mid-Effort Quality Assurance (QA) audit on `brando90/unified-training` for Experiment 08 (`experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/`). Do NOT edit files, do NOT run GPU jobs, do NOT commit or push, and unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY XAI_API_KEY before any shell command. Always pass CUDA_VISIBLE_DEVICES="" to Python commands.

Read in order:
1. AGENTS.md and CLAUDE.md
2. experiments/README.md
3. docs/HYPOTHESIS_AUDIT_11-29-2026.md (Section 2.4 n=3 power caveat)
4. experiments/04_qwen_matched_exposure_schedules/results.md and expt_v1/PROTOCOL.md
5. experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/PROTOCOL.md and results.md
6. Every file under experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/ (PROTOCOL.md, README.md, results.md, CKPT_exp08.md, configs/*.json, build_schedules.py, cells08.sbatch, submit_exp08.sh, collect_exp08.sh, analyze_exp08.py, test_exp08.py, plan/plan.md, plan/STAGE1_DONE.md, and collect/ + analysis/ if post-collection).

Execute and verify every check below, citing exact file paths, line numbers, SHA-256 digests, and command exit codes:

1. REPO & FROZEN-PATH INTEGRITY:
   - Run `cmp -s AGENTS.md CLAUDE.md` and `git diff --check`.
   - Run `git status --short` and verify ZERO modifications, deletions, or renames in `experiments/00_program/` through `experiments/07_*/`, `.gitignore`, `AGENTS.md`, or `CLAUDE.md`. Only `experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/` and `experiments/README.md` may be added/modified.
   - Verify `experiments/README.md` includes the new Exp 08 row with accurate cell count (9 prospective H100 cells) and status.
   - If post-collection (Stage 2), verify `sha256sum` of `PROTOCOL.md`, `configs/jr1.json`, and `configs/exp07_cosine.json` matches the Stage 1 freeze hashes recorded in `plan/STAGE1_DONE.md` (zero post-hoc protocol edits).

2. CRYPTOGRAPHIC EQUIVALENCE TO EXP 04 AND EXP 07:
   - Verify `configs/jr1.json` sha256 equals `00a61b20bf7dfb5659902f6b8033030c346233aedeeae4136da8549412298b05` and `configs/exp07_cosine.json` sha256 equals `25f63f7c2f90983a4e32beac446914f17e4960f317810c7aaedb58cdf070fac3`, and verify all non-`protocol` fields are identical (`lr = 5e-6`, `cosine`, `bf16` compute, `fp32` master, `Qwen/Qwen2.5-1.5B` rev `8faed761d45a263340a0528343f099c05c9a4323`).
   - Verify `cells08.sbatch` and `build_schedules.py` pin `schedule_jr1_9001.jsonl` (`db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`), `schedule_joint_prefix_rl_tail.jsonl` (`94891c27ccd2dea076eb47ba03a38e7dd6a664035de9ae364ad1b18d82d58ae6`), trainer commit `22e2a426a4bd40fa83e825f0b0d498af9a300ba0`, `GPU_SKU=H100_SXM5`, `#SBATCH --mail-type=END,FAIL`, and `#SBATCH --mail-user=brando.science@gmail.com`.
   - Verify array indices `0..8` map strictly to fresh seeds `1104, 1105, 1106` across `(interleaved, stage_sorted, joint_prefix_rl_tail)` and can never rerun seeds `1101-1103`.

3. STATISTICAL & PROTOCOL RIGOR (PROTOCOL.md + analyze_exp08.py):
   - Verify `PROTOCOL.md` pre-registers one single primary contrast (`stage_sorted minus interleaved` on GSM8K test accuracy `eval/gsm8k_test`, `n=1,319`, pp, paired by seed), its direction, numerical pass rules for BOTH fresh `n=3` (`df=2`, `p-val=n/a`) and pooled `n=6` (`df=5`, exact two-sided sign-flip `p <= 0.05` i.e. `0.03125`), secondary contrasts (`joint_prefix_rl_tail minus stage_sorted` non-inferiority margin, ARC-Easy and MATH-500 forgetting vs untouched base, Exp 03 `n=6` comparisons), complete denominators (`9` fresh cells never shrunk), and unambiguous interpretations for every outcome.
   - Verify `analyze_exp08.py` implements the exact `PROTOCOL.md` formulas (`ddof=1` sample SD, `t_{0.975, df=2}` for `n=3`, `t_{0.975, df=5}` for `n=6`, `exact_sign_flip_pvalue` over `2^6 = 64` signs), reports all 7 standard metrics (`GSM8K, MATH-500, MMLU, ARC-Easy, WikiText NLL, preference accuracy, lc_gsm8k AUC`), and never drops failed/interrupted/unstarted cells.
   - If post-collection (`collect/cell_metrics.json` present with measured results): recompute every mean, SD, 95% t CI, and sign-flip p-value from `collect/cell_metrics.json`, `experiments/03_.../collect/cell_summaries_final.json`, and `experiments/07_.../collect/cell_metrics.json` independently, and check every number and verdict in `results.md` and `analysis/analysis_final.json`.

4. DETERMINISTIC CPU CHECKS, PLOTS, AND HYGIENE:
   - Run `PYTHONPATH="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES="" python -m pytest -v experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/test_exp08.py` and relevant Exp 03/07 unit tests.
   - Verify every Matplotlib data subplot in `analyze_exp08.py` calls `ax.grid(True)` and includes metric, split, `n`, and subtraction order in axis labels.
   - Scan all created/edited files for leaked non-Sherlock local host paths or client scratch directories, secrets/credentials, model weights, raw per-item dumps, functions > 40 lines or cyclomatic complexity > 10, and em dashes (`\u2014`) in prose.

Return your findings in this exact block at the end:
VERDICT: PASS | FAIL
CRITICAL_ISSUES: <count>
MAJOR_ISSUES: <count>
MINOR_ISSUES: <count>
CHECKS_RUN: <concise list with exit codes>
SUMMARY: <precise findings with file:line citations>
```
