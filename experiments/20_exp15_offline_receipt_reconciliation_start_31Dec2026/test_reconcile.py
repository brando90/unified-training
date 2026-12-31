"""Synthetic receipt and analyzer regressions. No measured metrics are loaded."""
import pytest

import analyze_exp15 as analyzer
from test_analyze_exp15 import _cell

import reconcile as audit

SEED_COUNTS = {
    "interleaved_3b": 500, "stage_sorted_3b": 650,
    "interleaved_3b_lr1e-6": 700, "stage_sorted_3b_lr1e-6": 700,
    "interleaved_granite_lr5e-6": 400, "stage_sorted_granite_lr5e-6": 480,
    "interleaved_granite_lr1e-6": 440, "stage_sorted_granite_lr1e-6": 420,
}


@pytest.fixture
def snapshots():
    done = {
        "A0", "A1", "A2", "A3", "B0", "B1", "B2",
    }
    unsubmitted = ["B7", "B8", "B9", "C0", "C1", "C2"]
    slots = audit.planned_slots()
    harvest = {
        "n_planned": 26, "n_complete": 7, "contrasts": {}, "verdicts": {},
        "ledger": {cell: {"status": "complete" if slot in done else "missing_cell_done"}
                   for slot, cell in slots.items()},
    }
    queue = [
        {"utc": "synthetic-current", "command": "squeue", "name": f"jr1-e15{slot[0].lower()}",
         "index": slot[1:], "array_element": f"{9100 + number}_{slot[1:]}", "state": "PENDING",
         "gpu_partition_tasks_before": "100/100"}
        for number, slot in enumerate(slots) if slot not in done and slot not in unsubmitted
    ]
    receipt = {
        "detailed_queue_utc": "synthetic-current", "checkpoint_followup_utc": "synthetic-later",
        "previously_reported_unsubmitted_slots": unsubmitted,
        "latest_aggregate": {
            "completion_markers": 7, "queued": 13, "without_run_or_log": 6,
            "gpu_partition_pending": 100, "gpu_partition_running": 0, "gpu_partition_cap": 100,
        },
    }
    return harvest, queue, receipt


def test_reconciliation_keeps_dated_identities_and_all_cells(snapshots):
    harvest, queue, receipt = snapshots
    queue[:0] = [dict(queue[0], utc="synthetic-older"), dict(queue[0], command="sbatch")]
    report = audit.reconcile(harvest, queue, receipt)
    assert report["n_planned"] == len(report["cells_at_prior_snapshot"]) == 26
    assert report["prior_ledger_counts"] == {"complete": 7, "pending": 13, "reported_unsubmitted": 6}
    assert report["aggregate_counts_agree"]
    assert not report["latest_has_per_cell_identifiers"]
    assert report["available_gpu_slots_at_latest_receipt"] == 0
    assert not report["all_26_validated_in_prior_harvest"]
    rows = report["cells_at_prior_snapshot"]
    assert rows["B3"]["cell"] == "interleaved_granite_lr5e-6_s1103"
    assert rows["B3"]["pending_array_element"].endswith("_3")
    assert rows["B7"]["cell"] == "interleaved_granite_lr1e-6_s1101"
    assert rows["C2"]["cell"] == "stage_sorted_granite_lr1e-6_s1103"
    assert all(row["complete_seed_pairs"] == 0 for row in report["contrasts_at_prior_snapshot"].values())


def test_missing_queue_row_is_unresolved_even_when_aggregate_has_count(snapshots):
    harvest, queue, receipt = snapshots
    queue.pop(0)
    report = audit.reconcile(harvest, queue, receipt)
    assert not report["aggregate_counts_agree"]
    assert report["cells_at_prior_snapshot"]["A4"]["state"] == "unresolved"


@pytest.mark.parametrize("problem, message", [
    ("duplicate", "duplicate queue"),
    ("wrong_task_index", "invalid pending row"),
    ("different_occupancy", "inconsistent squeue"),
    ("unsubmitted_overlap", "overlaps a pending task"),
    ("completed_overlap", "completion marker conflicts"),
    ("premature_contrast", "contrast availability"),
    ("missing_slot", "26 preregistered slots"),
    ("incomplete_aggregate", "account for all 26 slots"),
])
def test_inconsistent_receipts_fail(problem, message, snapshots):
    harvest, queue, receipt = snapshots
    if problem == "duplicate":
        queue.append(queue[0])
    elif problem == "wrong_task_index":
        queue[0]["array_element"] = "9104_12"
    elif problem == "different_occupancy":
        queue[0]["gpu_partition_tasks_before"] = "99/100"
    elif problem == "unsubmitted_overlap":
        receipt["previously_reported_unsubmitted_slots"].append("A4")
    elif problem == "completed_overlap":
        queue.append(dict(queue[0], index="1", array_element="9901_1"))
    elif problem == "premature_contrast":
        harvest["contrasts"]["H15_A1"] = {}
    elif problem == "missing_slot":
        harvest["ledger"].pop("base_3b")
    elif problem == "incomplete_aggregate":
        receipt["latest_aggregate"]["queued"] = 12
    with pytest.raises(ValueError, match=message):
        audit.reconcile(harvest, queue, receipt)


@pytest.mark.parametrize("hypothesis, hits, verdict, missing_slot", [
    ("H15_A1", 150, "REPLICATES", "A6"),
    ("H15_A2", -50, "REVERSES", "B12"),
    ("H15_A3", 0, "ATTENUATED_OR_INCONCLUSIVE", "C5"),
    ("H15_B1", 80, "REPLICATES", "B3"),
    ("H15_B2", 40, "REPLICATES", "B9"),
    ("H15_B3", -20, "REVERSES", "C2"),
])
def test_registered_contrasts_and_missing_seed(tmp_path, hypothesis, hits, verdict, missing_slot):
    slots = audit.planned_slots()
    for name in ("base_3b", "base_granite"):
        _cell(tmp_path, name)
    for arm, correct in SEED_COUNTS.items():
        for seed in audit.SEEDS:
            _cell(tmp_path, arm, seed, correct)
    assert audit.PAIRS == {key: (left, right) for key, left, right in analyzer.PAIRS}
    assert audit.SEEDS == analyzer.SEEDS
    report = analyzer.analyze(tmp_path, list(audit.SEEDS))
    assert set(report["ledger"]) == set(slots.values())
    assert report["n_complete"] == 26
    metrics = report["contrasts"][hypothesis]["gsm8k"]
    assert metrics["n"] == 3
    assert metrics["diffs"] == pytest.approx([hits * 100 / 1319] * 3)
    assert metrics["p_signflip"] == (0.25 if hits else 1.0)
    assert report["verdicts"][hypothesis] == verdict

    missing = slots[missing_slot]
    (tmp_path / missing / "CELL_DONE").unlink()
    partial = analyzer.analyze(tmp_path, list(audit.SEEDS))
    assert partial["n_planned"] == 26 and partial["n_complete"] == 25
    assert partial["ledger"][missing]["status"] == "missing_cell_done"
    complete = {cell for cell, row in partial["ledger"].items() if row["status"] == "complete"}
    coverage = audit.contrast_coverage(complete)
    assert coverage[hypothesis]["missing_cells"] == [missing]
    assert coverage[hypothesis]["complete_seed_pairs"] == 2
    assert set(partial["verdicts"]) == set(partial["contrasts"]) == {
        name for name, row in coverage.items() if not row["missing_cells"]
    }
    assert hypothesis not in partial["verdicts"]
