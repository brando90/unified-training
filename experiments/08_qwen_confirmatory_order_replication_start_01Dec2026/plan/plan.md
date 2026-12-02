# Exp 08 Execution Plan, Post-Exp 08 Roadmap, Freeze Checklist, and QA Gates (12-01-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/plan/plan.md>
**Created:** 12-01-2026
**As of:** 12-01-2026

## 1. Exact Sherlock Steps in Order

All measured cells run on Stanford Sherlock `H100_SXM5` (`NVIDIA H100 80GB HBM3`, `-p gpu -C GPU_SKU:H100_SXM5`) under `/scratch/users/brando9/ut_jr1`, reusing the existing verified Exp 03/04/07 environment (`venv/`), model snapshot (`models/base`), prepared datasets (`data/`, `PREP_OK`), and trainer bundle (`code/` at commit `22e2a426a4bd40fa83e825f0b0d498af9a300ba0`).

### Step 1: Commit after QA on `main` and stage Exp 08 onto Sherlock
After running the pre-launch QA pass ([helpers/qa.md](helpers/qa.md)) and committing `experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/` plus `experiments/README.md` directly to `origin/main`, copy the Exp 08 directory into `/scratch/users/brando9/ut_jr1/exp08/code/` (do **not** overwrite `/scratch/users/brando9/ut_jr1/code/`, which stays pinned at trainer commit `22e2a426a4bd40fa83e825f0b0d498af9a300ba0`):

```bash
# On Sherlock login node (as brando9):
export JR1_STATE_ROOT=/scratch/users/brando9/ut_jr1
export EXP08_ROOT=$JR1_STATE_ROOT/exp08
mkdir -p "$EXP08_ROOT"

# Option A: clone/pull unified-training main in a temporary scratch checkout and copy Exp 08:
git clone --depth 1 https://github.com/brando90/unified-training.git "$EXP08_ROOT/repo_sync" || \
  git -C "$EXP08_ROOT/repo_sync" pull --ff-only origin main
rm -rf "$EXP08_ROOT/code"
cp -a "$EXP08_ROOT/repo_sync/experiments/08_qwen_confirmatory_order_replication_start_01Dec2026" "$EXP08_ROOT/code"
git -C "$EXP08_ROOT/repo_sync" rev-parse HEAD > "$EXP08_ROOT/EXP08_FREEZE_COMMIT"
rm -rf "$EXP08_ROOT/repo_sync"
```
*(Option B if Sherlock outbound GitHub is restricted: `rsync -avz experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/ brando9@login.sherlock.stanford.edu:/scratch/users/brando9/ut_jr1/exp08/code/` or upload via OnDemand Files.)*

### Step 2: Verify `PREP_OK`, trainer commit, config hashes, and stage frozen schedules (`~1 min` on login node)
No GPU job is needed for prep because `PREP_OK`, `models/base`, `data/`, and `runs/04/schedule_jr1_9001.jsonl` were already verified in Exp 03/04/07. Run these fail-closed checks on the login node:

```bash
export JR1_STATE_ROOT=/scratch/users/brando9/ut_jr1
export EXP08_ROOT=$JR1_STATE_ROOT/exp08
S_SH=$JR1_STATE_ROOT/code/experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/sherlock
source "$S_SH/env.sh"

test -f "$JR1_STATE_ROOT/PREP_OK" && echo "PREP_OK present"
test "$JR1_CODE_COMMIT" = "22e2a426a4bd40fa83e825f0b0d498af9a300ba0" && echo "Trainer commit verified: $JR1_CODE_COMMIT"
sha256sum "$EXP08_ROOT/code/PROTOCOL.md" "$EXP08_ROOT/code/configs/jr1.json" "$EXP08_ROOT/code/configs/exp07_cosine.json"

# Stage schedule_jr1_9001.jsonl (db3c4c6e...) and schedule_joint_prefix_rl_tail.jsonl (94891c27...)
# Cross-checks byte-for-byte against Exp 07's schedule_joint_prefix_rl_tail.jsonl if present:
"$JR1_PY" "$EXP08_ROOT/code/build_schedules.py" \
  --source "$JR1_STATE_ROOT/runs/04/schedule_jr1_9001.jsonl" \
  --out-dir "$EXP08_ROOT/schedules" \
  --existing-jp "$JR1_STATE_ROOT/exp07/schedules/schedule_joint_prefix_rl_tail.jsonl"
```

### Step 3: Dry-run SLURM validation (`sbatch --test-only`) and submit the 9-cell array
Validate SLURM flags without queuing, then submit all `9` fresh cells (`array 0-8`) pinned to `H100_SXM5`:

```bash
export GPU_SKU=H100_SXM5
JR1_TEST_ONLY=1 bash "$EXP08_ROOT/code/submit_exp08.sh"

EXP08_JOB=$(GPU_SKU=H100_SXM5 bash "$EXP08_ROOT/code/submit_exp08.sh" | tail -1)
echo "Submitted Exp 08 array job: ${EXP08_JOB}_[0-8]"
squeue -u "$USER" -r -o '%.20i %.12j %.8T %.10M %.20R' | tee "$EXP08_ROOT/squeue_launch.txt"
cat "$EXP08_ROOT/jobs.txt"
```
Send `[RUN START] unified-training Exp 08 (${EXP08_JOB}_[0-8])` to `brando.science@gmail.com` (BCC `brando.science@gmail.com` only, per Rule 70/26).

### Step 4: Expected Array ID Pattern, Wall Time, and First-Cell Completion
- **Expected array ID pattern:** `<JOBID>_[0-8]` (for example `542xxxxx_[0-8]`, SLURM job name `jr1-e08`), expanding to nine tasks `<JOBID>_0` through `<JOBID>_8`:
  - `0, 3, 6`: `interleaved_s1104`, `interleaved_s1105`, `interleaved_s1106`
  - `1, 4, 7`: `stage_sorted_s1104`, `stage_sorted_s1105`, `stage_sorted_s1106`
  - `2, 5, 8`: `joint_prefix_rl_tail_s1104`, `joint_prefix_rl_tail_s1105`, `joint_prefix_rl_tail_s1106`
- **Log paths:** `/scratch/users/brando9/ut_jr1/logs/jr1-e08_<JOBID>_<0..8>.log`.
- **Expected compute & wall time:** Each cell runs `1,279` updates (`~40-53 min` training) plus `5` `lc` and `1` `full` evaluation suites (`~31-35 min` evaluation) = **`1.17-1.45` H100 GPU-hours per cell** (`10.8-13.0` H100 GPU-hours total across all `9` cells; historical `1101-1103` cell means were `1.26 h` for `interleaved`, `1.34 h` for `stage_sorted`, and `1.24 h` for `joint_prefix_rl_tail`).
- **When the first cell finishes:** **`~70-78 minutes` after its `H100_SXM5` allocation starts** (`joint_prefix_rl_tail` or `interleaved` finishes slightly ahead of `stage_sorted` because `stage_sorted` generates `~139` vs `~99` tokens/rollout during late RL). If all `9` tasks start concurrently on `gpu`, the full array completes in `~1.4-1.6` wall hours after allocation (`~2-8` hours total wall clock including typical Sherlock `H100_SXM5` queue wait).
- **Allowed single rerun if a task fails:** If any task `i` fails transiently, rerun once via `EXP08_ARRAY=<i> GPU_SKU=H100_SXM5 bash "$EXP08_ROOT/code/submit_exp08.sh"`; never delete any `runs/<arm>_s<seed>` directory.

### Step 5: Collect on Sherlock and Run Pooled `n = 6` Analysis Locally
Once `sacct -j "$EXP08_JOB"` shows all tasks finished (and SLURM `END` mail arrives at `brando.science@gmail.com`):

```bash
# On Sherlock login node:
bash /scratch/users/brando9/ut_jr1/exp08/code/collect_exp08.sh
# Writes:
#   /scratch/users/brando9/ut_jr1/exp08/collect/cell_metrics.json (+ .sha256)
#   /scratch/users/brando9/ut_jr1/exp08/collect/jr1_exp08_results_<stamp>.tgz (+ .sha256)
```

Fetch `cell_metrics.json` (and `.sha256` + `.tgz.sha256`) into `experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/collect/` in the repo, then run on CPU:

```bash
unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY XAI_API_KEY
PYTHONPATH="" CUDA_VISIBLE_DEVICES="" python \
  experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/analyze_exp08.py
```
This verifies all `9` fresh + `9` historical + `37` Exp 03 cells fail-closed and writes `analysis/analysis_final.json`, `analysis/tables.md`, `analysis/exp08_pooled_endpoints.png`, `analysis/exp08_paired_contrasts.png`, and `analysis/exp08_lc_gsm8k.png`. Copy the verified tables and figures into `results.md`, update `CKPT_exp08.md`, `experiments/README.md`, and `latex/mega_tech_report.pdf` (Rule 93), run post-collection QA, commit to `origin/main`, and send `[RUN DONE]`.

---

## 2. Why Exp 08 Freezes Exactly 9 Cells, and What to Run After Exp 08 (with GPU-Hour Costs)

**Why no 10th or 11th schedule condition was added to Exp 08:** Adding `1-2` exploratory cells inside Exp 08 would reproduce the exact `n <= 3` statistical-power bottleneck flagged in `docs/HYPOTHESIS_AUDIT_11-29-2026.md` (`min two-sided sign-flip p >= 0.25`) while muddying Exp 08's strictly confirmatory out-of-sample replication (`seeds 1104-1106`). Freezing only the `9` fresh replication cells (`~11.5` H100 GPU-hours) cleanly resolves whether `stage_sorted > interleaved` and `joint_prefix_rl_tail` hold at `n = 6` (`p = 0.03125`).

Once Exp 08 lands, run these follow-up experiments in priority order (each in its own new dated `experiments/09_.../` or `experiments/10_.../` folder):

1. **Exp 09A: Causal Disentanglement of Peak LR (`1e-6` vs `5e-6`) from Stage Ordering (`12` `H100_SXM5` cells = `~15-18` GPU-hours at `n = 6`, or `6` cells = `~7.5-9.0` GPU-hours at `n = 3` screen):**
   - *Gap addressed:* In Exp 04/08, `stage_sorted` runs all `401` RL steps during the low-LR cosine tail (`lr ~ 1.85e-6 -> 5e-7`), whereas `interleaved` runs early RL steps near peak `5e-6`. Meanwhile, Exp 07's `stage_sorted_const_lr` held `5e-6` constant during `SFT` and `DPO` too, confounding SFT/DPO LR damage with RL LR, and Exp 03 showed joint mixing at `lr = 1e-6` (`aioli` `64.72%` GSM8K, `74.73%` ARC-Easy) beat `jr1` at `5e-6`.
   - *Design:* Replay the exact `1,279`-action `schedule_jr1_9001.jsonl` under (a) `interleaved_lr1e6` (cosine `1e-6` -> `1e-7`) and (b) `stage_sorted_rl_const5e6` (exact `stage_sorted` cosine `5e-6` clock for `PT+SFT+DPO` actions `0..877`, switching to constant `5e-6` only for the `401` RL actions `878..1278`). Directly separates SFT+DPO policy warmup from RL step-size toxicity.
2. **Exp 09B: Curing `stage_sorted` ARC-Easy and MATH-500 Forgetting via Post-SFT DPO Reference Refresh + KL-Regularized RL (`12` `H100_SXM5` cells = `~16-20` GPU-hours for `2` conditions x `6` seeds):**
   - *Gap addressed:* Exp 07 `H7-2` showed `18%` WikiText-103 PT replay during the RL tail (`stage_sorted_rl_pt_replay`) failed to cure ARC-Easy forgetting (`66.34%` vs `66.96%`). Two recipe artifacts remain (`docs/HYPOTHESIS_AUDIT_11-29-2026.md`, Section 2.4): (i) DPO computes KL against frozen `ckpt_000` instead of the post-SFT checkpoint, and (ii) `loss_rl` runs `401` leave-one-out REINFORCE updates with `beta_kl = 0` (zero KL anchor to the post-DPO model).
   - *Design:* Test `stage_sorted_ref_sft` (refresh DPO reference at action `678`) and `stage_sorted_ref_sft_rl_kl002` (refresh DPO reference at action `678` + `beta_kl = 0.02` token-level KL penalty against checkpoint `878` during the `401` RL updates) across seeds `1101-1106`. Tests whether standard post-training hygiene achieves `~73%` GSM8K *and* `>= 71.5%` ARC-Easy without joint interleaving.
3. **Exp 10: Cross-Family and 3B-Scale Replication (`Qwen2.5-3B` + `Llama-3.2-3B`, `2` models x `2` orders (`interleaved`, `stage_sorted`) x `6` seeds = `24` `H100_SXM5` cells, `~48-60` GPU-hours; single-model `12`-cell tier = `~24-30` GPU-hours):**
   - *Gap addressed:* Tests whether the matched-microbatch ordering effect generalizes across model scale (`3B`) and pretraining corpus family (`Llama-3.2-3B` vs `Qwen2.5`).

---

## 3. What `PROTOCOL.md` Freezes (Binding Before Any Cell Runs)

1. **Exact 9-cell matrix & fresh seed isolation:** `3` schedule conditions (`interleaved`, `stage_sorted`, `joint_prefix_rl_tail`) x `3` fresh seeds (`1104, 1105, 1106`), array `0..8`; seeds `1101-1103` are sealed in Exp 04 and Exp 07 and never rerun.
2. **Cryptographic input pins:** Frozen `PROTOCOL.md` (`27730bd92ad086fc7bd6473af89ab0157829025330e2094654e812a0c6249ed3`), source schedule `schedule_jr1_9001.jsonl` (`db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`), `joint_prefix_rl_tail` schedule (`94891c27ccd2dea076eb47ba03a38e7dd6a664035de9ae364ad1b18d82d58ae6`), configs `jr1.json` (`00a61b20bf7dfb5659902f6b8033030c346233aedeeae4136da8549412298b05`) and `exp07_cosine.json` (`25f63f7c2f90983a4e32beac446914f17e4960f317810c7aaedb58cdf070fac3`), trainer commit `22e2a426a4bd40fa83e825f0b0d498af9a300ba0`, `Qwen/Qwen2.5-1.5B` rev `8faed761d45a263340a0528343f099c05c9a4323` (`a961db72...`), data manifest `01aa8a12...`, lockfile `087167bb...`, and historical archives `cell_summaries_final.json` (`b3d66983...`) + `cell_metrics.json` (`395e7333...`).
3. **Hardware & precision pin:** Sherlock `H100_SXM5` (`bf16` compute / `fp32` master), refusing any non-`H100_SXM5` GPU.
4. **Measurement contract & denominators:** Fixed 7-metric reporting suite (`GSM8K` `n=1,319`, `MATH-500` `n=500`, `MMLU` `n=14,042`, `ARC-Easy` `n=2,376`, `WikiText NLL` `n=62`, `Preference` `n=1,985`, `lc_gsm8k AUC` `n=256`), `9` fresh cells, `6` pooled paired seeds (`18` cells/contrast), never dropping failed/interrupted/unstarted cells.
5. **Primary & secondary statistical gates:** Single confirmatory test `H8-primary` (`stage_sorted minus interleaved` GSM8K pp: fresh `n=3` `3/3 > 0`, `mean >= +5.00 pp`, `df=2` `CI_lo > 0.00 pp`; pooled `n=6` `mean >= +5.00 pp`, `df=5` `CI_lo >= +2.00 pp`, two-sided exact sign-flip `p <= 0.05` i.e. `0.03125`), plus descriptive secondary gates `S8-1` (`-2.00 pp` GSM8K non-inferiority of `joint_prefix_rl_tail minus stage_sorted`), `S8-2` (ARC-Easy forgetting vs base `71.59%`), `S8-3` (MATH-500 forgetting vs base `45.20%` and `stage_sorted minus interleaved >= +3.00 pp`), and `S8-4` (pooled `n=6` contrasts vs Exp 03).

---

## 4. What the QA Pass Must Check

Both pre-launch QA (before committing Stage 1) and post-collection QA (before committing final `results.md`) must verify:
1. **Raw-to-table numerical exactness:** Every mean, SD, 95% `t` CI (`df = 2` vs `df = 5`), sign-flip `p`, per-cell score, truncation count, work total, and wall-hour number in `results.md` and `analysis/tables.md` matches raw `cell_metrics.json` / `receipt.json` / `summary.json` / `cell_summaries_final.json`, with complete denominators (`9` fresh cells, `6` pooled pairs, exact benchmark `n`s).
2. **Claim-to-gate fidelity:** Verdicts (`CONFIRMED`, `POOLED_ONLY_ATTENUATED`, `FAILED_TO_REPLICATE`, `INCOMPLETE`, `NON_INFERIOR_CONFIRMED`, etc.) match the exact numerical gates in frozen `PROTOCOL.md`; `n = 3` cohorts report `p-val = n/a`; secondary `n = 6` sign-flip values carry no multiplicity-adjusted claim.
3. **Zero frozen-file mutations:** `git status` and `git diff` show zero modifications or renames inside `experiments/00_program/` through `experiments/07_*/`, root `.gitignore`, `AGENTS.md`, or `CLAUDE.md`; post-collection QA additionally checks `PROTOCOL.md` and `configs/*.json` SHA-256s match `STAGE1_DONE.md`.
4. **Instruction parity & index sync:** `cmp -s AGENTS.md CLAUDE.md` exits `0`, `git diff --check` is clean, and `experiments/README.md` is updated in the same commit as the Exp 08 folder.
5. **Hygiene, plot standards, and prose rules:** Zero non-Sherlock local scratch paths or client state directories leaked, zero API keys/secrets/weights/per-item dumps staged, zero em dashes (`\u2014`) in prose, every Matplotlib subplot calls `ax.grid(True)` with metric + split + `n` + subtraction order in axis labels, and all Python functions satisfy `CC <= 10` and `<= 40` lines.
