# Exp 08: Confirmatory Fresh-Seed Replication of Qwen2.5-1.5B Objective Ordering (Frozen Protocol v1, 12-01-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/PROTOCOL.md>
**Status:** FROZEN (pre-registered before any Exp 08 job submission or measured update; never edit after freeze).
**Created:** 12-01-2026
**As of:** 12-01-2026

## 1. Scientific Question, Scope, and Terminology

In `experiments/04_qwen_matched_exposure_schedules` (`6/6` Sherlock `H100_SXM5` cells, seeds `1101-1103`), replaying the exact same `1,279` objective microbatches (`352 PT, 326 SFT, 200 DPO, 401 RL`) from `schedule_jr1_9001.jsonl` (`sha256: db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`) at peak learning rate `5e-6` with cosine decay showed that `stage_sorted` (`PT -> SFT -> DPO -> RL`) outperformed `interleaved` by `+10.34 pp [+6.34, +14.33]` on GSM8K test accuracy (`73.44%` vs `63.10%`, `n = 1,319` test items, higher is better) and `+7.53 pp [+3.05, +12.01]` on MATH-500 test accuracy (`43.60%` vs `36.07%`, `n = 500` test items, higher is better), while losing `-2.23 pp [-2.92, -1.55]` on ARC-Easy test accuracy (`66.96%` vs `69.19%`, `n = 2,376` test items, higher is better; `-4.63 pp` below untouched base `71.59%`). In `experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026` (`12/12` `H100_SXM5` cells, seeds `1101-1103`), `joint_prefix_rl_tail` (`878` interleaved `PT + SFT + DPO` updates followed by `401` final `RL` updates) reached `72.48% [71.24, 73.71]` on GSM8K (`-0.96 pp [-6.25, +4.33]` vs `stage_sorted`), while ARC-Easy fell further to `61.83% [60.65, 63.00]`.

Because both Exp 04 and Exp 07 ran only `n = 3` paired seeds (`1101, 1102, 1103`), their two-sided exact paired sign-flip p-values cannot go below `2 / 2^3 = 0.25` (`p-val = n/a`), making the repository's central ordering result descriptive (`docs/HYPOTHESIS_AUDIT_11-29-2026.md`, Section 2.4). Exp 08 runs a strictly pre-registered confirmatory replication on **three fresh seeds (`1104, 1105, 1106` only)** across the three core schedule conditions (`interleaved`, `stage_sorted`, `joint_prefix_rl_tail`), using identical schedules, configurations, code commit, model snapshot, evaluation suite, and `H100_SXM5` GPU SKU. Pooling the `3` fresh seeds (`1104-1106`) with the `3` sealed original seeds (`1101-1103`) yields `n = 6` paired seeds (`1101-1106`, matching the 6-seed set of `experiments/03_qwen_joint_reasoning_retention`), where a unanimous `6/6` paired sign achieves an exact two-sided paired sign-flip `p = 2 / 2^6 = 0.03125`.

**Fixed terminology (used without synonym drift across all Exp 08 files):**
- **Schedule condition** (`arm` in CLI/JSON keys): one of the three fixed microbatch orderings (`interleaved`, `stage_sorted`, `joint_prefix_rl_tail`).
- **Cell**: one prospective `(schedule condition, seed)` training and evaluation run in the `9`-cell SLURM array (`3` schedule conditions x `3` fresh seeds `1104, 1105, 1106`).
- **Fresh cohort**: seeds `1104, 1105, 1106` (`n = 3` paired seeds, `df = 2`, `9` prospective cells in Exp 08).
- **Historical cohort**: seeds `1101, 1102, 1103` (`n = 3` paired seeds, `df = 2`, already completed in Exp 04 for `interleaved` and `stage_sorted` and in Exp 07 for `joint_prefix_rl_tail`; strictly sealed and never rerun).
- **Pooled cohort**: seeds `1101, 1102, 1103, 1104, 1105, 1106` (`n = 6` paired seeds, `df = 5`, `18` cells per pairwise contrast, `27` cells across all `3` schedule conditions).
- **Percentage points (`pp`)**: arithmetic difference of two proportions multiplied by `100` (for example, `0.7344 - 0.6310 = +10.34 pp`).

## 2. Prospective Matrix and Exact Equivalence to Exp 04 and Exp 07

Exp 08 launches **9 prospective cells** (`SLURM_ARRAY_TASK_ID` `i in 0..8`), mapped deterministically as:
- `seed = 1104 + (i // 3)` in `{1104, 1105, 1106}` (every consecutive triple `0-2`, `3-5`, `6-8` completes one full paired seed).
- `arm = ("interleaved", "stage_sorted", "joint_prefix_rl_tail")[i % 3]`.
- Seeds `1101, 1102, 1103` are **never** executed in Exp 08 (`cells08.sbatch` and `analyze_exp08.py` fail closed if any Exp 08 cell carries a seed outside `{1104, 1105, 1106}`).

To guarantee zero protocol or metadata drift between seeds `1101-1103` and seeds `1104-1106`, each schedule condition invokes `jr1.train` with the exact flags, schedule SHA-256, and frozen config SHA-256 used in its original experiment:

| Schedule condition (`arm`) | Array indices (`s1104, s1105, s1106`) | Replay schedule file & SHA-256 | `--order` flag | Frozen config file & SHA-256 | Historical `1101-1103` source |
|---|---|---|---|---|---|
| `interleaved` | `0, 3, 6` | `schedule_jr1_9001.jsonl` (`db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`) | `interleaved` | `configs/jr1.json` (`00a61b20bf7dfb5659902f6b8033030c346233aedeeae4136da8549412298b05`) | Exp 04 (`51023930`, `53583201`, `53826947`) |
| `stage_sorted` | `1, 4, 7` | `schedule_jr1_9001.jsonl` (`db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192`) | `stage_sorted` | `configs/jr1.json` (`00a61b20bf7dfb5659902f6b8033030c346233aedeeae4136da8549412298b05`) | Exp 04 (`51724544`, `53781431`, `50782977`) |
| `joint_prefix_rl_tail` | `2, 5, 8` | `schedule_joint_prefix_rl_tail.jsonl` (`94891c27ccd2dea076eb47ba03a38e7dd6a664035de9ae364ad1b18d82d58ae6`) | `interleaved` | `configs/exp07_cosine.json` (`25f63f7c2f90983a4e32beac446914f17e4960f317810c7aaedb58cdf070fac3`) | Exp 07 (`54133409_0`, `54133409_4`, `54133409_8`) |

**Config and schedule equivalence check:** `configs/jr1.json` and `configs/exp07_cosine.json` are byte-for-byte identical on every model, data, objective, optimizer (`lr = 5e-6`, cosine schedule to `0.1x = 5e-7`, `2%` linear warmup from `5e-7`, AdamW `betas = (0.9, 0.95)`, `eps = 1e-8`, `weight_decay = 0.01`, `grad_clip = 1.0`), precision (`bf16` compute, `fp32` master, `bf16` checkpoint, `compute` DPO reference against frozen `ckpt_000`), checkpoint (`0.0, 0.25, 0.50, 0.75, 1.0`), and work (`3.2e7`) field; they differ only in the descriptive `"protocol"` string. All three schedule conditions execute the exact same `1,279` `(objective, i, ids)` microbatch multiset (`352 PT, 326 SFT, 200 DPO, 401 RL`) on the exact same positional `progress` clock `[r["progress"] for r in schedule_jr1_9001.jsonl]`.

## 3. Binding Inputs and Hashes

| Artifact | Pinned value / SHA-256 |
|---|---|
| Trainer & evaluator package | `experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/` at code commit `22e2a426a4bd40fa83e825f0b0d498af9a300ba0` (`jr1_sherlock.tgz` sha256 `0be1294e69ce218d9d6249b213294ef5a51871d297bee204fc5968079e9de320`) |
| Core Python module SHA-256s | `train.py` `a033f0603bd0ce15dceaf8a4fd3b59df5c37e9320965c6e9ee4332c446351d94`; `evaluate.py` `8efaeb79e31dc0e4d6537d8de805d306602adecdd89cecf6f72f82b664c66748`; `common.py` `6360338ee3b0380a65503d08412c64133d89138194844cbe8c403438ded2dc59`; `controllers.py` `640fc4a98896d52ffb8e1ef8f2fa7d4b881c3aaa3f9af27d7525fbb67151d516`; `data.py` `c8e8e2fa3a964c93ce448695db7fd3295047be3cf8fb57bfb2161d29d247723d` |
| Base model | `Qwen/Qwen2.5-1.5B`, revision `8faed761d45a263340a0528343f099c05c9a4323`, `model.safetensors` sha256 `a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796` |
| Prepared data manifest | `jr1/data_manifest.json` sha256 `01aa8a12e0a1f6f878dfc9a3fba20352408470d5bbbe132126f4e89a9ae03c46` (`26/26` files verified on Sherlock `PREP_OK`) |
| Python lockfile | `jr1/sherlock/requirements-sherlock.lock` sha256 `087167bb9f1755becb40b53f68c561688062757753b5aa174f2b93048ab6766e` (`torch 2.6.0+cu124`, `transformers 4.57.6`) |
| Historical Exp 03/04 summary archive | `experiments/03_qwen_joint_reasoning_retention/collect/cell_summaries_final.json` sha256 `b3d66983ecf3409a18677b9cb36c072c6e90c919d0a029de80b7d7dd81525816` |
| Historical Exp 07 metrics archive | `experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/collect/cell_metrics.json` sha256 `395e733376a7347be9ca0eae6557264da38993bf4cb6ad8b757c2551fb0c6fd1` |
| Hardware SKU and precision | Sherlock `H100_SXM5` (`NVIDIA H100 80GB HBM3`, `-p gpu -C GPU_SKU:H100_SXM5`), `bf16` compute / `fp32` master; no fallback SKU allowed in Exp 08 (`cells08.sbatch` and `submit_exp08.sh` refuse any other `GPU_SKU` so pooled `n = 6` never mixes hardware) |
| Expected compute budget | `9` cells x `1.20-1.45` H100 GPU-hours/cell = `10.8-13.1` H100 GPU-hours total (historical `1101-1103` cell means: `interleaved` `1.26 h`, `stage_sorted` `1.34 h`, `joint_prefix_rl_tail` `1.24 h`) |

## 4. Measurement Contract (Rule 76, Pre-Registered Before Execution)

Every cell evaluates `lc` (`eval/lc_gsm8k` `n = 256` + `eval/lc_mmlu` `n = 512`) at checkpoints `000, 025, 050, 075, 100` (`0%, 25%, 50%, 75%, 100%` of the `1,279` scheduled actions) and `full` at `ckpt_100` via `jr1.evaluate --backend hf`. All seven standard campaign metrics are reported in fixed order (no RPS/CE/TVD ordering applies):

| Metric | Split & item denominator `n` | Direction & range | Oracle | Intended range | Literal compliance | Degenerate (untouched base / random / empty) | Historical `1101-1103` means (`interleaved` / `stage_sorted` / `joint_prefix_rl_tail`) |
|---|---|---|---|---|---|---|---|
| GSM8K accuracy | `eval/gsm8k_test`, `n = 1,319` | Higher is better, `[0, 1]` | `1.00` | `0.62-0.76` | `0.60-0.78` | Base `0.6058` (`799/1,319`), empty `0.00` | `0.6310` / `0.7344` / `0.7248` |
| MATH-500 accuracy | `eval/math500`, `n = 500` | Higher is better, `[0, 1]` | `1.00` | `0.35-0.46` | `0.30-0.48` | Base `0.4520` (`226/500`), empty `0.00` | `0.3607` / `0.4360` / `0.4133` |
| MMLU accuracy | `eval/mmlu_test`, `n = 14,042` | Higher is better, `[0, 1]` | `1.00` | `0.604-0.612` | `0.600-0.615` | Base `0.6077` (`8,533/14,042`), random `0.25` | `0.6097` / `0.6087` / `0.6064` |
| ARC-Easy accuracy | `eval/arc_easy_test`, `n = 2,376` | Higher is better, `[0, 1]` | `1.00` | `0.60-0.71` | `0.58-0.73` | Base `0.7159` (`1,701/2,376`), random `0.25` | `0.6919` / `0.6696` / `0.6183` |
| WikiText NLL/token | `pt/test` (WikiText-103), `n = 62` articles | Lower is better, `(0, inf)` | `< 2.08` | `2.10-2.11` | `2.08-2.15` | Base `2.2167`, collapse `> 10.0` | `2.1036` / `2.1080` / `2.1027` |
| Preference accuracy | `pref/test` (UltraFeedback), `n = 1,985` pairs | Higher is better, `[0, 1]` | `1.00` | `0.475-0.490` | `0.470-0.500` | Base `0.4756` (`944/1,985`), random `0.50` | `0.4831` / `0.4789` / `0.4856` |
| `lc_gsm8k` AUC | `eval/lc_gsm8k`, `n = 256` at `5` milestones | Higher is better, `[0, 1]` | `1.00` | `0.60-0.65` | `0.58-0.67` | Init point `0.6211` (`159/256`), empty `0.00` | `0.6104` / `0.6250` / `0.6344` |

`lc_gsm8k` AUC is computed by the exact Exp 03/04/07 trapezoidal rule over `(0%, 25%, 50%, 75%, 100%)`: `(0.5 * y_000 + y_025 + y_050 + y_075 + 0.5 * y_100) / 4.0`.

## 5. Statistical Estimators, Degrees of Freedom, and Sign-Flip Test

For a paired seed cohort `S` of size `n = |S|` with per-seed differences `d_s = x_s - y_s`:
- Sample mean: `m = (1 / n) * sum_{s in S} d_s`.
- Sample standard deviation (`ddof = 1`): `sd = sqrt((1 / (n - 1)) * sum_{s in S} (d_s - m)^2)`.
- Standard error: `se = sd / sqrt(n)`.
- **95% two-sided paired Student's `t` confidence interval**: `[m - t_{0.975, df} * se, m + t_{0.975, df} * se]`, with:
  - **`df = 2`** (`t_{0.975, 2} = 4.30265273`) for the **fresh cohort** (`S = {1104, 1105, 1106}`, `n = 3`) and for the **historical cohort** (`S = {1101, 1102, 1103}`, `n = 3`).
  - **`df = 5`** (`t_{0.975, 5} = 2.57058184`) for the **pooled cohort** (`S = {1101, 1102, 1103, 1104, 1105, 1106}`, `n = 6`).
- **Two-sided exact paired sign-flip p-value**:
  - At `n = 3` (`df = 2`): reported strictly as **`p-val = n/a`** because `2 / 2^3 = 0.25` cannot reach `0.05`.
  - At `n = 6` (`df = 5`): computed over all `2^6 = 64` sign vectors `sigma in {-1, +1}^6` as `p = (1 / 64) * count(|sum_{i=1}^6 sigma_i d_i| >= |sum_{i=1}^6 d_i| - tol)`, matching `analyze_jr1_final.exact_sign_flip_pvalue`. Note: at `n = 6`, if even one seed has `d_s <= 0` while `sum d_i > 0`, at least `4` sign vectors (`+1` all, `-1` all, flipping that non-positive seed, and its negation) have `|sum sigma_i d_i| >= |sum d_i|`, giving `p >= 4 / 64 = 0.0625`. Thus **`p <= 0.05` at `n = 6` holds if and only if `p = 0.03125`, requiring `d_s > 0` on all `6/6` seeds**.

Only the single primary contrast (`H8-primary`) carries a confirmatory hypothesis-test p-value claim; all secondary contrasts (`S8-1` through `S8-4`) report 95% paired Student's `t` intervals (`df = 2` fresh, `df = 5` pooled) plus unadjusted two-sided sign-flip values labeled descriptive (`p-val = n/a (unadjusted sign-flip p = ...)`).

## 6. Pre-Registered Primary Contrast (`H8-primary`) and Decision Rules

### Primary Contrast (`H8-primary`): `stage_sorted minus interleaved` on GSM8K
- **Metric, split, denominator, direction:** GSM8K terminal test accuracy (`eval/gsm8k_test`, `n = 1,319` items, higher is better), expressed in percentage points (`pp`).
- **Subtraction order:** `d_s = 100 * (GSM8K(stage_sorted, s) - GSM8K(interleaved, s))` for each paired seed `s` (positive favors `stage_sorted`).
- **Predicted direction:** `d_s > 0` (`stage_sorted` beats `interleaved`).
- **Numerical pass rule for the fresh seeds alone (`s in {1104, 1105, 1106}`, `n = 3`, `df = 2`):**
  1. Complete fresh denominator: `3/3` `stage_sorted` and `3/3` `interleaved` fresh cells complete (`CELL_DONE`), AND
  2. Sign consistency: `d_s > 0.00 pp` on all `3/3` fresh seeds (`1104, 1105, 1106`), AND
  3. Effect magnitude: fresh paired mean `mean(d_{1104..1106}) >= +5.00 pp`, AND
  4. Interval exclusion of zero: fresh 95% paired Student's `t` lower bound (`df = 2`) `CI_lo(d_{1104..1106}) > 0.00 pp`.
- **Numerical pass rule for the pooled cohort (`s in {1101..1106}`, `n = 6`, `df = 5`):**
  1. Complete pooled denominator: all `6/6` paired seeds (`3/3` Exp 04 + `3/3` Exp 08) complete, AND
  2. Effect magnitude: pooled paired mean `mean(d_{1101..1106}) >= +5.00 pp`, AND
  3. Practical interval lower bound: pooled 95% paired Student's `t` lower bound (`df = 5`) `CI_lo(d_{1101..1106}) >= +2.00 pp` (exceeding Exp 03's `+2.00 pp` practical gain threshold even at the lower confidence limit), AND
  4. Exact nonparametric significance: two-sided exact paired sign-flip `p <= 0.05` (equivalently `p = 0.03125`, `6/6` seeds `d_s > 0`).

### Exhaustive Outcome Partition for `H8-primary` (What Each Outcome Means)
- **`CONFIRMED` (both fresh `n = 3` gate and pooled `n = 6` gate pass):** Confirms out-of-sample and at `n = 6` (`p = 0.03125`) that under matched microbatches (`1,279` updates) and matched `lr = 5e-6` cosine schedule on `Qwen/Qwen2.5-1.5B`, curriculum stage ordering (`PT -> SFT -> DPO -> RL`) substantially outperforms interleaved multi-objective training on GSM8K reasoning. Upgrades the repository's headline ordering finding from `n = 3` descriptive evidence to `n = 6` confirmatory evidence.
- **`POOLED_ONLY_ATTENUATED` (pooled `n = 6` has `p = 0.03125` and `CI_lo > 0.00 pp`, but fresh `n = 3` has `mean < +5.00 pp` or `df = 2` `CI_lo <= 0.00 pp`, or pooled `CI_lo < +2.00 pp`):** Direction replicates (`6/6` seeds positive), confirming `stage_sorted > interleaved`, but the `+10.34 pp` Exp 04 point estimate suffered upward small-sample variation (`winner's curse`) or high seed variance; report the attenuated pooled `n = 6` effect size rather than `+10 pp`.
- **`FAILED_TO_REPLICATE` (at least one fresh seed has `d_s <= 0.00 pp`, so pooled `p >= 0.0625`, or pooled `CI_lo <= 0.00 pp`):** Refutes a reliable `stage_sorted > interleaved` advantage across seeds; the `3/3` Exp 04 split did not generalize to fresh seeds `1104-1106`, and no superiority claim may be made in the paper or tech report.
- **`INCOMPLETE` (fewer than `6/6` `stage_sorted` or `interleaved` fresh cells reach `CELL_DONE` after allowed recovery):** No confirmatory pass may be claimed; failed/interrupted/unstarted cells remain in the `9`-cell (`6`-pair) denominator with worst-case `[0, 1]` sensitivity bounds reported alongside complete-pair descriptive numbers.

## 7. Pre-Registered Secondary Contrasts (`S8-1` to `S8-4`, Descriptive)

Every secondary contrast is evaluated on both the fresh cohort (`n = 3`, `df = 2`, `p-val = n/a`) and the pooled cohort (`n = 6`, `df = 5`, 95% paired Student's `t` CI plus unadjusted exact sign-flip value):

1. **`S8-1` (`joint_prefix_rl_tail` vs `stage_sorted` non-inferiority and vs `interleaved` gain on GSM8K, `eval/gsm8k_test`, `n = 1,319`, higher is better):**
   - **Non-inferiority subtraction order:** `joint_prefix_rl_tail minus stage_sorted` (`pp`, paired by seed).
   - **Pre-registered non-inferiority margin:** **`-2.00 pp`**.
   - **Decision rules (`pooled n = 6`, `df = 5`):**
     - `NON_INFERIOR_CONFIRMED`: `CI_lo(joint_prefix_rl_tail minus stage_sorted) >= -2.00 pp` AND `mean >= -2.00 pp` (also report whether fresh `n = 3` `mean >= -2.00 pp`). Means full `PT -> SFT -> DPO` staging before RL is unnecessary for GSM8K accuracy; isolating the `401` RL updates as a clean cosine-decayed final stage accounts for the gain.
     - `RL_TAIL_DOMINANT_BUT_WIDE`: `CI_lo(joint_prefix_rl_tail minus stage_sorted) < -2.00 pp`, `mean >= -2.50 pp`, AND `joint_prefix_rl_tail minus interleaved` has pooled `mean >= +5.00 pp`, `CI_lo > 0.00 pp`, and `6/6` seeds `> 0` (`unadjusted sign-flip p = 0.03125`). Means placing RL last captures the vast majority of the ordering gain over `interleaved`, though a modest `1-4 pp` contribution from sequential `PT -> SFT -> DPO` warmup is not excluded.
     - `INFERIOR_TO_STAGE_SORTED`: `CI_hi(joint_prefix_rl_tail minus stage_sorted) < 0.00 pp` and `mean < -2.00 pp`. Means sequential `PT -> SFT -> DPO` ordering before RL contributes real additional GSM8K accuracy beyond `RL-last` isolation alone.
2. **`S8-2` (ARC-Easy forgetting vs untouched base and across schedule conditions, `eval/arc_easy_test`, `n = 2,376`, higher is better):**
   - **Vs-base subtraction order:** `condition minus base` (`base = 71.59%`, `1,701/2,376`), for `condition in {interleaved, stage_sorted, joint_prefix_rl_tail}`.
   - **Pairwise subtraction orders:** `stage_sorted minus interleaved`, `joint_prefix_rl_tail minus stage_sorted`, and `joint_prefix_rl_tail minus interleaved` (`pp`, paired by seed).
   - **Decision rules (`pooled n = 6`, `df = 5`):**
     - Retention passes Exp 03 tolerance if `CI_lo(condition minus base) >= -1.00 pp`.
     - Forgetting vs base is confirmed (`FORGETTING_CONFIRMED`) if `CI_hi(condition minus base) < 0.00 pp` and `mean <= -1.00 pp` (`6/6` seeds `< 0`).
     - Differential forgetting (`stage_sorted minus interleaved` or `joint_prefix_rl_tail minus stage_sorted`) holds if `CI_hi < 0.00 pp` and `6/6` seeds `< 0`. Tests whether uninterrupted late GSM8K RL systematically degrades general multiple-choice accuracy (`interleaved > stage_sorted > joint_prefix_rl_tail` in seeds `1101-1103`: `69.19% > 66.96% > 61.83%`).
3. **`S8-3` (MATH-500 forgetting vs untouched base and ordering transfer, `eval/math500`, `n = 500`, higher is better):**
   - **Vs-base subtraction order:** `condition minus base` (`base = 45.20%`, `226/500`), for `condition in {interleaved, stage_sorted, joint_prefix_rl_tail}`.
   - **Pairwise subtraction orders:** `stage_sorted minus interleaved` and `joint_prefix_rl_tail minus interleaved` (`pp`, paired by seed).
   - **Decision rules (`pooled n = 6`, `df = 5`):**
     - Retention within tolerance vs base holds if `CI_lo(condition minus base) >= -2.00 pp`; forgetting vs base is confirmed (`FORGETTING_CONFIRMED`) if `CI_hi(condition minus base) < 0.00 pp` and `mean <= -2.00 pp` (`6/6` seeds `< 0`).
     - Positive ordering transfer (`stage_sorted minus interleaved`) holds if pooled `mean >= +3.00 pp`, `CI_lo > 0.00 pp`, and `6/6` seeds `> 0`. Tests whether `stage_sorted` largely avoids the `-9.13 pp` MATH-500 collapse suffered by `interleaved` (`43.60%` vs `36.07%` in seeds `1101-1103`).
4. **`S8-4` (Pooled `n = 6` paired comparisons against Exp 03 baselines on identical seeds `1101-1106`):**
   - Subtraction orders: `stage_sorted minus exp03_<method>` and `joint_prefix_rl_tail minus exp03_<method>` for `method in {jr1, replay, aioli, smooth_joint, fixed_joint, sequential}` across all `6` shared seeds (`1101-1106`, `df = 5`) on GSM8K, MATH-500, MMLU, ARC-Easy, WikiText NLL, Preference accuracy, and `lc_gsm8k` AUC. Quantifies the exact reasoning gain vs ARC-Easy retention trade-off between `401`-RL-step `stage_sorted` (`lr = 5e-6`) and Exp 03's `129`-RL-step `replay` (`65.33%` GSM8K, `72.77%` ARC-Easy) and `1e-6` `aioli` (`64.72%` GSM8K, `74.73%` ARC-Easy).

## 8. Denominator Integrity, Recovery, and Failed-Cell Policy (Hard Rule 11)

- **Fixed denominators that never shrink:** Exp 08 has **9 prospective fresh cells** (`3` schedule conditions x `3` seeds `1104-1106`). Pooled analyses have **6 paired seeds** (`18` cells per 2-condition contrast; `27` cells across all `3` conditions). No cell directory is ever deleted, overwritten with a substitute seed, or excluded from status counts.
- **Allowed operational recovery:** Each SLURM task sets `#SBATCH --signal=B:USR1@900` and `#SBATCH --requeue`, automatically requeuing up to `3` times near the 48-hour wall limit and resuming via `--resume` from atomic state (`state/trainer.json`, saved every `1,000` actions, `1,800` seconds, and every milestone checkpoint; `jr1.evaluate --resume` skips completed benchmarks). If a task fails due to transient node/preemption error, it may be resubmitted **at most once** restricted to its exact array index (`EXP08_ARRAY=<i> bash submit_exp08.sh`), resuming in the same directory without changing seed, schedule, config, GPU SKU, or code commit.
- **Accounting if any cell still fails:** Any cell not reaching `CELL_DONE` (`receipt.status == "complete"`, all `5` `lc` summaries complete, and `full_100` summary complete with exact item counts) after allowed recovery is recorded permanently as `failed`, `interrupted`, or `unstarted` in `9`-cell and `27`-cell tables; affected gates report `INCOMPLETE`, and `analyze_exp08.py` outputs worst-case `[0.0, 1.0]` imputation bounds next to complete-pair summaries.
