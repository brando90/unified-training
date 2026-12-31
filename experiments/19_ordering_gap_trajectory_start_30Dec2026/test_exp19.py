import copy
import json
from pathlib import Path

import pytest

import analyze as a
import verify_numbers as v

HERE = Path(__file__).resolve().parent


def _payload(late=False):
    rows = []
    for seed in a.SEEDS:
        for frac in a.FRACTIONS:
            staged_correct = 179 if late and frac in ("075", "100") else 128
            rows.append({
                "arm": "stage_sorted", "seed": seed, "fraction": frac,
                "n": 256, "correct": staged_correct, "acc": staged_correct / 256,
            })
            rows.append({
                "arm": "interleaved", "seed": seed, "fraction": frac,
                "n": 256, "correct": 128, "acc": 128 / 256,
            })
    return {"n_rows": 60, "rows": rows}


def test_zero_gap():
    result = a.analyze(_payload(late=False))
    assert result["sanity_0pct"] == "PASS"
    assert result["H19_1"] == "SUPPORTED"
    assert result["H19_2"] == "NOT_SUPPORTED"
    assert result["contrasts"]["075"]["mean"] == 0


def test_late_gap():
    result = a.analyze(_payload(late=True))
    assert result["H19_1"] == "SUPPORTED"
    assert result["H19_2"] == "SUPPORTED"
    assert result["H19_joint"] == "SUPPORTED"
    assert result["contrasts"]["075"]["pos"] == 6


def test_zero_mismatch_stops():
    payload = _payload()
    payload["rows"][0]["correct"] = 129
    payload["rows"][0]["acc"] = 129 / 256
    with pytest.raises(ValueError, match="0%"):
        a.analyze(payload)


def test_duplicate_and_inconsistent_rows_rejected():
    payload = _payload()
    payload["rows"].append(copy.deepcopy(payload["rows"][0]))
    payload["n_rows"] = 61
    with pytest.raises(ValueError):
        a.analyze(payload)
    payload = _payload()
    payload["rows"][0]["acc"] = 0.9
    with pytest.raises(ValueError, match="correct/256"):
        a.analyze(payload)


def test_verifier_rejects_mutated_fields():
    payload = json.loads((HERE / "lc_summaries.json").read_text())
    expected = json.loads((HERE / "analysis.json").read_text())
    got = a.analyze(payload)
    v.compare(got, expected)
    for field, value in (
        ("p_holm", 0.5),
        ("neg", 99),
        ("replicates", False),
    ):
        mutated = copy.deepcopy(expected)
        mutated["contrasts"]["075"][field] = value
        with pytest.raises(SystemExit):
            v.compare(got, mutated)
    mutated = copy.deepcopy(expected)
    mutated["contrasts"]["075"]["diffs"][0] = 0.0
    with pytest.raises(SystemExit):
        v.compare(got, mutated)
