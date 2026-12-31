#!/usr/bin/env python3
"""Reconcile dated Experiment 15 receipt metadata without scoring model outputs."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

SEEDS = (1101, 1102, 1103)
# Array order from Experiment 15's PREREG.md and Amendments 01 and 02.
ARMS_BY_PART = {
    "A": ("base_3b", "interleaved_3b", "stage_sorted_3b"),
    "B": (
        "base_granite", "interleaved_granite_lr5e-6", "stage_sorted_granite_lr5e-6",
        "interleaved_granite_lr1e-6", "interleaved_3b_lr1e-6",
    ),
    "C": ("stage_sorted_granite_lr1e-6", "stage_sorted_3b_lr1e-6"),
}
ARRAYS = {f"jr1-e15{part.lower()}": part for part in ARMS_BY_PART}
PAIRS = {
    "H15_A1": ("stage_sorted_3b", "interleaved_3b"),
    "H15_A2": ("stage_sorted_3b", "interleaved_3b_lr1e-6"),
    "H15_A3": ("stage_sorted_3b_lr1e-6", "interleaved_3b_lr1e-6"),
    "H15_B1": ("stage_sorted_granite_lr5e-6", "interleaved_granite_lr5e-6"),
    "H15_B2": ("stage_sorted_granite_lr5e-6", "interleaved_granite_lr1e-6"),
    "H15_B3": ("stage_sorted_granite_lr1e-6", "interleaved_granite_lr1e-6"),
}


def planned_slots():
    slots = {}
    for part, arms in ARMS_BY_PART.items():
        cells = []
        for arm in arms:
            cells.extend([arm] if arm.startswith("base_") else
                         [f"{arm}_s{seed}" for seed in SEEDS])
        slots.update((f"{part}{index}", cell) for index, cell in enumerate(cells))
    return slots


def pending_snapshot(queue_rows, utc, slots):
    pending, seen_ids, occupancies = {}, set(), set()
    for row in queue_rows:
        if row["utc"] != utc or row["command"] != "squeue":
            continue
        element = row["array_element"]
        task = re.fullmatch(r"[1-9]\d*_(0|[1-9]\d*)", element)
        slot = ARRAYS[row["name"]] + row["index"]
        if (not task or task[1] != row["index"] or slot not in slots
                or row["state"] != "PENDING"):
            raise ValueError(f"invalid pending row for {slot}: {element}")
        if slot in pending or element in seen_ids:
            raise ValueError(f"duplicate queue row for {slot}: {element}")
        pending[slot] = element
        seen_ids.add(element)
        occupancies.add(row["gpu_partition_tasks_before"])
    if len(occupancies) != 1:
        raise ValueError(f"missing or inconsistent squeue snapshot at {utc}")
    return pending, occupancies.pop()


def contrast_coverage(complete):
    coverage = {}
    for hypothesis, (left, right) in PAIRS.items():
        pairs = [(f"{left}_s{seed}", f"{right}_s{seed}") for seed in SEEDS]
        coverage[hypothesis] = {
            "left": left,
            "right": right,
            "complete_seed_pairs": sum(a in complete and b in complete for a, b in pairs),
            "planned_seed_pairs": len(SEEDS),
            "missing_cells": [cell for pair in pairs for cell in pair if cell not in complete],
        }
    return coverage


def reconcile(harvest, queue_rows, receipt):
    slots = planned_slots()
    ledger = {cell: row["status"] for cell, row in harvest["ledger"].items()}
    if set(ledger) != set(slots.values()) or harvest["n_planned"] != len(slots):
        raise ValueError("harvest ledger must contain exactly the 26 preregistered slots")
    if set(ledger.values()) - {"complete", "invalid", "missing_cell_done"}:
        raise ValueError("unknown harvest status")
    complete = {cell for cell, status in ledger.items() if status == "complete"}
    if len(complete) != harvest["n_complete"]:
        raise ValueError("harvest complete count does not match its ledger")

    pending, occupancy = pending_snapshot(queue_rows, receipt["detailed_queue_utc"], slots)
    unsubmitted = set(receipt["previously_reported_unsubmitted_slots"])
    if unsubmitted - slots.keys() or unsubmitted.intersection(pending):
        raise ValueError("unsubmitted slot is unknown or overlaps a pending task")

    rows = {}
    for slot, cell in slots.items():
        status = ledger[cell]
        if status != "missing_cell_done" and (slot in pending or slot in unsubmitted):
            raise ValueError(f"completion marker conflicts with queue evidence for {slot}")
        if status == "missing_cell_done":
            if slot in pending:
                state = "pending"
            elif slot in unsubmitted:
                state = "reported_unsubmitted"
            else:
                state = "unresolved"
        else:
            state = status
        rows[slot] = {"cell": cell, "harvest_status": status, "state": state,
                      "pending_array_element": pending.get(slot)}

    counts = Counter(row["state"] for row in rows.values())
    coverage = contrast_coverage(complete)
    estimable = {name for name, row in coverage.items() if not row["missing_cells"]}
    if set(harvest["contrasts"]) != estimable or set(harvest["verdicts"]) != estimable:
        raise ValueError("harvest contrast availability does not match validated cell coverage")

    latest = receipt["latest_aggregate"]
    earlier_totals = {
        "completion_markers": len(complete) + counts["invalid"],
        "queued": counts["pending"],
        "without_run_or_log": counts["reported_unsubmitted"],
    }
    if (any(type(latest[key]) is not int or latest[key] < 0 for key in earlier_totals)
            or sum(latest[key] for key in earlier_totals) != len(slots)):
        raise ValueError("aggregate receipt must account for all 26 slots")
    used = latest["gpu_partition_pending"] + latest["gpu_partition_running"]
    if not latest["queued"] <= latest["gpu_partition_pending"] <= used <= latest["gpu_partition_cap"]:
        raise ValueError("inconsistent aggregate GPU occupancy")
    return {
        "detailed_queue_utc": receipt["detailed_queue_utc"],
        "checkpoint_followup_utc": receipt["checkpoint_followup_utc"],
        "prior_gpu_occupancy": occupancy,
        "latest_aggregate": latest,
        "available_gpu_slots_at_latest_receipt": latest["gpu_partition_cap"] - used,
        "latest_has_per_cell_identifiers": False,
        "aggregate_counts_agree": all(latest[key] == value for key, value in earlier_totals.items()),
        "n_planned": len(slots),
        "prior_validated_complete": len(complete),
        "prior_ledger_counts": dict(counts),
        "cells_at_prior_snapshot": rows,
        "contrasts_at_prior_snapshot": coverage,
        "all_26_validated_in_prior_harvest": len(complete) == len(slots),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harvest", type=Path, required=True, help="validator JSON from the detailed snapshot")
    parser.add_argument("--queue", type=Path, required=True, help="expanded Wave 3 queue receipt CSV")
    parser.add_argument("--receipt", type=Path, required=True, help="dated aggregate receipt and checkpoint metadata")
    args = parser.parse_args()
    try:
        with args.queue.open(newline="", encoding="utf-8") as queue:
            report = reconcile(json.loads(args.harvest.read_text(encoding="utf-8")),
                               csv.DictReader(queue), json.loads(args.receipt.read_text(encoding="utf-8")))
    except (KeyError, OSError, TypeError, ValueError, csv.Error) as exc:
        parser.exit(2, f"reconcile: {exc}\n")
    print(json.dumps(report, indent=2))
    return 0 if report["aggregate_counts_agree"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
