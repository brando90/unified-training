#!/usr/bin/env python3
"""Frozen Experiment 19 trajectory tests on stored 256-item learning-curve scores."""
from __future__ import annotations

import itertools
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (1101, 1102, 1103, 1104, 1105, 1106)
FRACTIONS = ("000", "025", "050", "075", "100")
ARMS = ("stage_sorted", "interleaved")
T975_DF5 = 2.5705818366147395
N_ITEMS = 256
N_ROWS = 60


def _ci95(vals):
    n = len(vals)
    if n != 6:
        raise ValueError("six paired differences required")
    mean = statistics.fmean(vals)
    sd = statistics.stdev(vals)
    half = T975_DF5 * sd / math.sqrt(n)
    observed = abs(math.fsum(vals))
    hits = sum(
        abs(math.fsum(s * v for s, v in zip(signs, vals))) >= observed - 1e-12
        for signs in itertools.product((-1, 1), repeat=n)
    )
    return {
        "n": n,
        "diffs": vals,
        "mean": mean,
        "sd": sd,
        "lo": mean - half,
        "hi": mean + half,
        "pos": sum(v > 0 for v in vals),
        "neg": sum(v < 0 for v in vals),
        "zero": sum(v == 0 for v in vals),
        "p_signflip": hits / (2 ** n),
    }


def holm(pvalues):
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[idx]))
        adj[idx] = running
    return adj


def replicates(row):
    return row["pos"] == 6 and row["lo"] > 0


def _index_rows(payload):
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if payload.get("n_rows") != N_ROWS or len(rows) != N_ROWS:
        raise ValueError("expected exactly 60 rows")
    by = {}
    for row in rows:
        key = (row["arm"], row["seed"], row["fraction"])
        if key in by:
            raise ValueError("duplicate cell: " + repr(key))
        n = row["n"]
        correct = row["correct"]
        acc = row["acc"]
        if n != N_ITEMS:
            raise ValueError("wrong item count")
        if not isinstance(correct, int) or correct < 0 or correct > N_ITEMS:
            raise ValueError("correct count out of range")
        if not isinstance(acc, (int, float)) or not math.isfinite(acc):
            raise ValueError("nonfinite accuracy")
        if abs(float(acc) - (correct / N_ITEMS)) > 1e-12:
            raise ValueError("accuracy does not match correct/256")
        by[key] = row
    missing = [
        (arm, seed, frac)
        for arm in ARMS
        for seed in SEEDS
        for frac in FRACTIONS
        if (arm, seed, frac) not in by
    ]
    if missing:
        raise ValueError("missing cells: " + repr(missing))
    if len(by) != N_ROWS:
        raise ValueError("expected 60 unique cells")
    return by


def _paired_diffs(by, frac):
    diffs = []
    for seed in SEEDS:
        left = 100.0 * by[("stage_sorted", seed, frac)]["acc"]
        right = 100.0 * by[("interleaved", seed, frac)]["acc"]
        diffs.append(left - right)
    return diffs


def analyze(payload):
    by = _index_rows(payload)
    sanity_diffs = _paired_diffs(by, "000")
    if any(v != 0 for v in sanity_diffs):
        raise ValueError("0% paired differences are not exactly zero")
    contrasts = {}
    pvals = []
    tested = []
    for frac in FRACTIONS:
        stats = _ci95(_paired_diffs(by, frac))
        stats["fraction"] = frac
        stats["replicates"] = replicates(stats)
        contrasts[frac] = stats
        if frac != "000":
            tested.append(frac)
            pvals.append(stats["p_signflip"])
    adj = holm(pvals)
    for frac, p_holm in zip(tested, adj):
        contrasts[frac]["p_holm"] = p_holm
    h1 = (not contrasts["025"]["replicates"]) and (not contrasts["050"]["replicates"])
    h2 = contrasts["075"]["replicates"]
    return {
        "n_cells": 12,
        "n_items": N_ITEMS,
        "sanity_0pct": "PASS",
        "contrasts": contrasts,
        "H19_1": "SUPPORTED" if h1 else "NOT_SUPPORTED",
        "H19_2": "SUPPORTED" if h2 else "NOT_SUPPORTED",
        "H19_joint": "SUPPORTED" if (h1 and h2) else "NOT_SUPPORTED",
    }


def main():
    payload = json.loads((HERE / "lc_summaries.json").read_text())
    result = analyze(payload)
    (HERE / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in ("sanity_0pct", "H19_1", "H19_2", "H19_joint")}, indent=2))
    for frac in FRACTIONS:
        row = result["contrasts"][frac]
        print(
            f"{frac} mean={row['mean']:.4f} lo={row['lo']:.4f} hi={row['hi']:.4f} "
            f"pos={row['pos']} p={row['p_signflip']:.5f} holm={row.get('p_holm', 'n/a')}"
        )


if __name__ == "__main__":
    main()
