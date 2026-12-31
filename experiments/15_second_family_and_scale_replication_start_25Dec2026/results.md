# Exp 15 Results: 2× Scale Replication (`Qwen/Qwen2.5-3B`) & Non-Qwen Family (`ibm-granite/granite-3.3-2b-base`)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/15_second_family_and_scale_replication_start_25Dec2026/results.md>
[Results and assessment on Google Docs (12-30-2026)](https://docs.google.com/document/d/1_-WwnjbwOwxdzKnc4LbVWBdavDkfL4Qq6X9RZNJ4UMc/edit)

**As of 12-30-2026.** Interim. Part A has 4/7 complete, Part B 3/13 and Part C 0/6. Overall 7/26 complete, 0 failed, 0 staged-order outcomes and 0/6 paired comparisons available. The [validated harvest](wave3/validated_12-30-2026.json) agrees with the [12-29-2026 snapshot](interim_harvest_12-29-2026.json). Both development screens are complete. A Wave 4 harvest at 04:52 UTC on 12-31-2026 found the same seven completed run directories and the same 13 pending array tasks. The Sherlock `python/3.12.1` module failed with `EOFError: marshal data too short`, so that harvest listed directories and read JSON with `/usr/bin/python3`.

## Queue as of 12-30-2026

The [submission and queue receipts](wave3/queue_12-30-2026.csv) show the four newly accepted Qwen tasks and the full 100/100 allocation of queue slots at 21:23 UTC. Each accepted array is expanded to its individual tasks.

| Part | Complete | Accepted and unfinished | Still unsubmitted |
|---|---:|---|---|
| A | 4/7 | 57105555_4–6 | None |
| B | 3/13 | 57225917_3–5, 57324367_6, 57410840_10–11, 57510356_12 | B7–9 |
| C | 0/6 | 57510360_3–5 | C0–2 |

Of the 19 unfinished tasks, 13 are pending and 6 are unsubmitted. The next block is Granite interleaved at 1e-6, followed by Granite staged at 1e-6. Each requests one H100 SXM5, eight CPUs, 96 GB host memory and up to six hours. The readiness probe used up to 56.44 GB of GPU memory for Granite and 64.57 GB for Qwen. No inference server or persistent GPU process is required.

**Wall-time deviation.** Part B [Amendment 01](AMENDMENT_01.md) specifies 3 h 30 min. The pinned Part B batch file specifies six hours. The [Wave 3 plan](wave3/PREREG.md) fixed four hours for Qwen and six hours for Granite per attempt before submission. The two completed Granite training allocations used 5 h 25 min and 5 h 34 min. These time limits change the opportunity to finish, while all measured cells keep the original work and evaluation requirements.

## 1. Wave-1 Readiness Gate Results (`57098450`, `NVIDIA H100 80GB HBM3`, [`readiness_wave1_summary.json`](readiness_wave1_summary.json))

| Candidate | Params | `no_bos` GSM8K / RL inf | `with_bos` GSM8K / RL inf | Peak VRAM (`dpo_8x1024` / `rl_32x1536`) | Gate |
|---|---:|---|---|---|---|
| `allenai/OLMo-2-0425-1B` | 1.48B | `2.34%` / `6.25%` | `11.72%` / `18.75%` | `30.58 GB` / `36.29 GB` | **FAIL** (RL inf `< 25%`) |
| `HuggingFaceTB/SmolLM2-1.7B` | 1.71B | `0.78%` / `0.00%` | `1.56%` / `6.25%` | `35.22 GB` / `40.01 GB` | **FAIL** (dev `< 10%`, RL inf `< 25%`) |
| **`Qwen/Qwen2.5-3B`** | **3.09B** | **`76.56%` / `81.25%`** | *(no BOS token)* | **`63.50 GB` / `64.57 GB`** | **PASS (`5/5`, `no_bos_passed: true`)** |

## 2. Wave-2 Non-Qwen Readiness Gate Results (`57105580`, `44m05s`, [`readiness_wave2_summary.json`](readiness_wave2_summary.json))

| Candidate | Params | `no_bos` GSM8K / RL inf | `with_bos` GSM8K / RL inf | Peak VRAM (`dpo_8x1024` / `rl_32x1536`) | Gate |
|---|---:|---|---|---|---|
| `tiiuae/Falcon3-3B-Base` | 3.23B | `6.25%` / `37.50%` | *(no BOS)* | `66.34 GB` / `66.80 GB` | **FAIL** (dev `< 10%`) |
| `HuggingFaceTB/SmolLM3-3B-Base` | 3.08B | `4.69%` / `31.25%` | *(no BOS)* | `63.27 GB` / `64.30 GB` | **FAIL** (dev `< 10%`) |
| **`ibm-granite/granite-3.3-2b-base`** | **2.53B** | **`29.69%` / `43.75%`** | `0.78%` / `0.00%` | **`52.07 GB` / `56.44 GB`** | **PASS (`5/5`, `no_bos_passed: true`)** |
| `microsoft/phi-2` | 2.78B | `11.72%` / `37.50%` | `39.06%` / `56.25%` | `57.63 GB` / `68.03 GB` | **PASS (`5/5`, `no_bos_passed: true`)** |

## 3. Interim Completed Measured Cells (`7/26` across Parts A+B+C — INCOMPLETE DENOMINATOR; NO FINAL VERDICTS)

| Cell | Model | Order / LR | GSM8K (%) | MATH-500 (%) | ARC-E norm (%) | ARC-E raw (%) | MMLU (%) | Pref (%) | WikiText NLL | Work (M) | RL Steps (Inf. Grps) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `base_3b` | `Qwen2.5-3B` | untouched | 71.57 | 58.60 | 73.15 | 77.61 | 65.60 | 48.46 | 2.1355 | — | — |
| `interleaved_3b_s1101` | `Qwen2.5-3B` | interleaved `5e-6` | 73.24 | 42.40 | 75.67 | 78.87 | 65.85 | 49.12 | 2.0060 | 29.20 | `398` (`1,138/1,604`) |
| `interleaved_3b_s1102` | `Qwen2.5-3B` | interleaved `5e-6` | 73.54 | 48.20 | 74.33 | 77.86 | 65.50 | 48.72 | 2.0023 | 29.64 | `395` (`1,149/1,604`) |
| `interleaved_3b_s1103` | `Qwen2.5-3B` | interleaved `5e-6` | 73.01 | 44.60 | 75.59 | 78.96 | 65.73 | 49.37 | 2.0147 | 29.05 | `398` (`1,142/1,604`) |
| `base_granite` | `Granite-3.3-2B` | untouched | 19.48 | 19.00 | 74.28 | 74.20 | 52.50 | 48.01 | 8.6765* | — | — |
| `interleaved_granite_lr5e-6_s1101` | `Granite-3.3-2B` | interleaved `5e-6` | 46.17 | 14.00 | 66.79 | 71.89 | 48.95 | 49.92 | 1.8231 | 33.36 | `80` (`90/1,604`) |
| `interleaved_granite_lr5e-6_s1102` | `Granite-3.3-2B` | interleaved `5e-6` | 48.22 | 10.80 | 66.33 | 71.93 | 50.95 | 50.23 | 1.7999 | 32.99 | `72` (`76/1,604`) |

*\*`base_granite` absolute WikiText-103 NLL (`8.6765`) is high relative to trained cells. The frozen evaluator prepends an end-of-text token to WikiText articles. [Amendment 01](AMENDMENT_01.md) flags this as a possible explanation. No controlled ablation isolates its contribution.*

## 4. Interim Observations & Remaining Queue (`7/26` Complete, `0` Failed, `0` `stage_sorted` Cells Yet)
- **`Qwen2.5-3B` `interleaved@5e-6` (`3/3` DONE):** Mean GSM8K is **`73.26% [72.60, 73.92], SD 0.27`** (`+1.69 pp` above `base_3b` `71.57%`), ARC-Easy norm `75.20%`, MMLU `65.69%`, while MATH-500 drops sharply to **`45.07% [37.79, 52.34], SD 2.93`** (`-13.53 pp` below `base_3b` `58.60%`, `3/3` negative: `-16.20, -10.40, -14.00 pp`), replicating the Exp 03/04/17 MATH-500 drop at 2× scale.
- **`Granite-3.3-2B` `interleaved@5e-6` (`2/3` DONE):** GSM8K rises from `19.48%` (`base_granite`) to **`46.17%`** (`s1101`) and **`48.22%`** (`s1102`), while MATH-500 drops (`19.00% -> 14.00%, 10.80%`), ARC-Easy drops (`74.28% -> 66.79%, 66.33%`), and MMLU drops (`52.50% -> 48.95%, 50.95%`). Notably, `interleaved_granite_lr5e-6` generates `12.0–12.4M` RL rollout tokens with only **`76–90 / 1,604` informative prompt groups (`72–80 / 401` realized RL optimizer steps)** with no controlled evidence yet for the cause; runtime was `5h25m–5h34m` (completing cleanly within `-t 06:00:00`).

## Wave 3 audit (12-30-2026)

- The [Slurm accounting snapshot](wave3/accounting_12-30-2026.csv) covers 16/16 Experiment 14 cells (20.831 H100 hours), 7/26 Experiment 15 cells (17.582 hours) and 9/9 Experiment 16 cells (17.514 hours). These are elapsed allocation hours for the measured arrays, excluding readiness jobs and queue time. Experiment 16 includes both the timeout of 57077556_5 and the successful resumed evaluation 57375954_5. No completed cell was repeated.
- The [live validation](wave3/validated_12-30-2026.json) returned 7 complete cells, 19 missing completion markers, zero invalid completed records and 0/6 estimable contrasts. The repeat harvest at 21:23 UTC (bridge run 52842828520) reproduced the full JSON byte for byte with the stricter NVIDIA H100 80GB HBM3 name check. The seven rows agree with the prior harvest on all metrics and realized exposures. The validator checks the H100, deployment identifier, completion markers, six benchmark denominators, seed, order, schedule, configuration, precision and per-objective update counts for trained cells. Neither a summary file alone nor a shortened seed list can trigger a verdict.
- With 96/100 slots occupied at 21:07 UTC, the scheduler accepted the last low-rate interleaved Qwen seed and three staged Qwen seeds. Each requests one H100 for at most four hours per attempt. See the [original dispatch scope](wave3/PREREG.md) and [checkpoint](CKPT_exp15.md). A submission is not a result.
- The four training objectives account for 352 pretraining, 326 supervised, 200 preference and 401 reinforcement learning batches per completed training run. Identical input schedules can yield different numbers of optimizer updates. Read the per-cell exposure records before attributing a difference to a mechanism.

## Next harvest

From the repository root, run this read-only harvest on the authorized Sherlock bridge. It checks all 26 planned cells, prints only aggregate metrics and withholds incomplete contrasts.

~~~bash
E=experiments/15_second_family_and_scale_replication_start_25Dec2026
sherlockctl exec "$(echo "python3 - --runs-root \"\$SCRATCH/ut_jr1/exp15/runs\" <<'PY'"; cat "$E/analyze_exp15.py"; echo PY)"
~~~

Check the expanded queue below. Wait at least 60 seconds between scheduler checks. For an authorized submission, use the same command with “python3 - --submit” in place of “python3 -” after checking the gateway, cooldown and allocation. Both batch scripts check the assigned H100 before training. The CPU service runner has no GPU.

~~~bash
python3 ~/agents-config/scripts/snap_reconnect.py --status
ssh -O check whale.stanford.edu
sherlockctl exec "$(echo 'nvidia-smi -L || echo CPU-service-node'; echo "python3 - <<'PY'"; cat "$E/wave3/queue_exp15.py"; echo PY)"
~~~

The dispatcher checks the deployment hashes and the 100-task limit. It skips active tasks and cells with a run directory or earlier log. Inspect accounting before retrying a failed or uncertain request. Sherlock work is subject to /etc/agents/AGENTS.md.
