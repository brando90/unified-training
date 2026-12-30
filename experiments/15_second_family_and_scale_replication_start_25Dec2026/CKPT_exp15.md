# Experiment 15 checkpoint (12-30-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/15_second_family_and_scale_replication_start_25Dec2026/CKPT_exp15.md>

**As of 12-30-2026.** Codex (vals-codex) owns the Wave 3 handoff and run-status mail. Slurm sends END and FAIL to the science account. No background agent or server was started.

## Goal
Test whether the ordering effect transfers to Qwen2.5-3B and Granite-3.3-2B at two peak learning rates.

## What ran
Readiness jobs 57098450 and 57105580 completed. The original freezes were ac3883d, 1727c78 and 941d06f. The [Wave 3 dispatch record](wave3/PREREG.md) landed at b45fef1 before submission. The existing whale gateway socket was live with zero cooldown. The Sherlock bridge accessed the brando9 service allocation. GPU identification happens inside the H100 job before training.

## Results
[Validated receipts](wave3/validated_12-30-2026.json) and [results](results.md) agree. The [accounting snapshot](wave3/accounting_12-30-2026.csv) preserves the earlier states and the Experiment 16 recovery. The full summaries remain on Sherlock under $SCRATCH/ut_jr1/exp15/runs. The evaluation markers and receipt checks passed for all seven available cells.

## Stuck / blocked
The gpu partition has a 100-task per-user limit. No submitted task should be duplicated.

**As of 12-30-2026.** Interim. Part A has 4/7 complete, Part B 3/13 and Part C 0/6. Overall 7/26 complete, 0 failed, 0 staged-order outcomes and 0/6 paired comparisons available. The [validated harvest](wave3/validated_12-30-2026.json) agrees with the [12-29-2026 snapshot](interim_harvest_12-29-2026.json). Both development screens are complete.

## Queue as of 12-30-2026

| Part | Complete | Accepted and unfinished | Still unsubmitted |
|---|---:|---|---|
| A | 4/7 | 57105555_4–6 | None |
| B | 3/13 | 57225917_3–5, 57324367_6, 57410840_10–11, 57510356_12 | B7–9 |
| C | 0/6 | 57510360_3–5 | C0–2 |

Of the 19 unfinished tasks, 13 are pending and 6 are unsubmitted. The next block is Granite interleaved at 1e-6, followed by Granite staged at 1e-6. Each requests one H100 SXM5, eight CPUs, 96 GB host memory and up to six hours. The readiness probe used up to 56.44 GB of GPU memory for Granite and 64.57 GB for Qwen. No inference server or persistent GPU process is required.

## Next steps
[p 10/10] Harvest the staged runs and reconcile all 26 slots before drawing a cross-model conclusion. The [dispatcher](wave3/queue_exp15.py) can admit only untouched tasks under the cap.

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

## Brando to-do
None for the experiment. Author list, sign-off and release decisions remain with the authors.
