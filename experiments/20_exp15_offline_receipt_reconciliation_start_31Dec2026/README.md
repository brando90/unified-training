# Experiment 20. Experiment 15 offline receipt reconciliation

**As of 12-31-2026.** This audit checks whether Experiment 15 has the evidence needed to test whether the training-order effect transfers to a larger Qwen model and to Granite. The scope is receipt metadata and synthetic implementation tests. The [Experiment 15 preregistration](../15_second_family_and_scale_replication_start_25Dec2026/PREREG.md) and its [first](../15_second_family_and_scale_replication_start_25Dec2026/AMENDMENT_01.md) and [second](../15_second_family_and_scale_replication_start_25Dec2026/AMENDMENT_02.md) amendments govern all scientific decisions.

## Dated reconciliation

The [validated harvest](../15_second_family_and_scale_replication_start_25Dec2026/wave3/validated_12-30-2026.json) and the expanded [12-30-2026 queue receipt](../15_second_family_and_scale_replication_start_25Dec2026/wave3/queue_12-30-2026.csv) identify the slots below. The queue receipt is from 21:23:47 UTC. The [Experiment 15 checkpoint](../15_second_family_and_scale_replication_start_25Dec2026/CKPT_exp15.md) records the same seven markers and 13 pending tasks at 04:52 UTC on 12-31-2026.

| Part | Validated `CELL_DONE` | Pending array elements in the detailed receipt | Reported unsubmitted |
|---|---|---|---|
| A | A0–3 (base and three interleaved Qwen seeds at 5e-6) | `57105555_4`, `57105555_5`, `57105555_6` | — |
| B | B0–2 (base and Granite interleaved seeds 1101 and 1102 at 5e-6) | `57225917_3`, `57225917_4`, `57225917_5`, `57324367_6`, `57410840_10`, `57410840_11`, `57510356_12` | B7–9 (Granite interleaved at 1e-6, seeds 1101–1103) |
| C | 0 | `57510360_3`, `57510360_4`, `57510360_5` | C0–2 (Granite staged at 1e-6, seeds 1101–1103) |

The [supplied 12-31-2026 receipt](receipt_12-31-2026.json) at 13:47–13:48 Pacific reports **7/26 completion markers, 13 queued and six Granite cells without a run or log**. The graphics processing unit partition had **100/100 pending and zero running**. The totals agree with the older detailed record. The newer receipt has aggregate counts only, so individual task states, marker identities and absent artifacts were last identified in the older records. A fresh per-cell queue and run/log check is needed before any later dispatch decision under the existing cap. Scheduler and job state were read from the supplied records.

## Experiment 15 scientific status (WIP)

The detailed harvest contains zero staged cells and zero complete seed pairs in each of the six registered staged-minus-interleaved contrasts. Primary Grade School Math 8K accuracy uses 1,319 questions and seeds 1101–1103. No paired differences, intervals, or p-values are available. The following counts are missing *cells*, which overlap across contrasts.

| Contrast | Peak rates, staged / interleaved | Complete pairs | Missing cells |
|---|---|---:|---:|
| H15-A1, Qwen | 5e-6 / 5e-6 | 0/3 | 3 |
| H15-A2, Qwen | 5e-6 / 1e-6 | 0/3 | 6 |
| H15-A3, Qwen | 1e-6 / 1e-6 | 0/3 | 6 |
| H15-B1, Granite | 5e-6 / 5e-6 | 0/3 | 4 |
| H15-B2, Granite | 5e-6 / 1e-6 | 0/3 | 6 |
| H15-B3, Granite | 1e-6 / 1e-6 | 0/3 | 6 |

Each contrast needs all three validated pairs. The cross-model synthesis requires all 26 validated cells. Transfer at 5e-6 requires A1 and B1 each to have three positive paired differences and a lower descriptive 95% paired Student t bound above zero. Experiment 19 studies a separate learning-curve endpoint and supplies zero cells to this test.

## Run the receipt audit offline

Run from the repository root in Bash or Zsh. [`reconcile.py`](reconcile.py) reads the validator's ledger, the exact expanded queue snapshot, and the later receipt. It emits a 26-row ledger, six coverage entries and the capacity reported in the later receipt. Only metadata is compared. Exit 0 means the dated counts agree, 1 means they disagree, and 2 means the detailed evidence or input is inconsistent. The JSON identifies its latest receipt as aggregate-only.

```bash
exp15=experiments/15_second_family_and_scale_replication_start_25Dec2026
wave5=experiments/20_exp15_offline_receipt_reconciliation_start_31Dec2026
source_rev=afc67ba4ad29f07c49bb1ab259b5fcae6bb357d2
python3 -I -B -S "$wave5/reconcile.py" \
  --harvest <(git show "$source_rev:$exp15/wave3/validated_12-30-2026.json") \
  --queue <(git show "$source_rev:$exp15/wave3/queue_12-30-2026.csv") \
  --receipt "$wave5/receipt_12-31-2026.json"
```

## Implementation verification

Python 3.11.6, with an empty bytecode cache prefix, passed 47 synthetic tests. This includes 31 existing analyzer cases and 16 Wave 5 cases. The fixtures check the array identity join, stale or missing queue rows, conflicting evidence, each contrast's direction and exact sign-flip p-value, and withholding a contrast when one required marker is missing. The dated metadata command above separately reproduced 7 validated cells, 13 pending, six reported unsubmitted, zero available slots and zero estimable contrasts. The local interpreter did not reproduce the Sherlock Python 3.12.1 marshal failure. The Sherlock interpreter remains unverified.

In a sparse checkout, materialize only the frozen analyzer and its tests before running the following command. The two exact paths are `$exp15/analyze_exp15.py` and `$exp15/test_analyze_exp15.py`.

```bash
(
  check_dir=$(mktemp -d "$PWD/.wave5-test.XXXXXX") || exit
  trap 'rm -r -- "$check_dir"' EXIT
  python3 -I -B -X "pycache_prefix=$check_dir/empty-cache" -m pytest \
    --disable-plugin-autoload -p no:cacheprovider --basetemp "$check_dir/fixtures" \
    -o "pythonpath=$exp15" -q "$exp15/test_analyze_exp15.py" "$wave5/test_reconcile.py"
)
```

When the coordinator has an authorized local directory of Experiment 15 cell summaries, environment records, training receipts and completion markers, set `EXP15_AUTHORIZED_RUNS` to that directory and run the frozen analyzer. Use the isolated interpreter and fresh cache prefix if the marshal error persists. The command requires no per-question outputs.

```bash
(
  check_dir=$(mktemp -d "$PWD/.wave5-harvest.XXXXXX") || exit
  trap 'rmdir "$check_dir"' EXIT
  python3 -I -B -S -X "pycache_prefix=$check_dir/empty-cache" \
    "$exp15/analyze_exp15.py" --runs-root "${EXP15_AUTHORIZED_RUNS:?set to the authorized local runs directory}"
)
```
