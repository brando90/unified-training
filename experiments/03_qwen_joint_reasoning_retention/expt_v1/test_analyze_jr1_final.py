"""Deterministic unit tests for analyze_jr1_final.py and the collected Exp 03/04 bundle."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_jr1_final as A


def test_exact_sign_flip_pvalue_all_positive_6():
    p = A.exact_sign_flip_pvalue([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    assert math.isclose(p, 2.0 / 64.0, rel_tol=0, abs_tol=1e-12)


def test_exact_sign_flip_pvalue_3_seeds():
    p = A.exact_sign_flip_pvalue([0.08, 0.12, 0.10])
    assert math.isclose(p, 2.0 / 8.0, rel_tol=0, abs_tol=1e-12)


def test_trapezoid_auc():
    assert math.isclose(A.trapezoid_auc([0.5, 0.5, 0.5, 0.5, 0.5]), 0.5, abs_tol=1e-12)
    assert math.isclose(A.trapezoid_auc([0.0, 0.25, 0.5, 0.75, 1.0]), 0.5, abs_tol=1e-12)


def test_collected_bundle_verifies_and_matches_analysis():
    data = json.loads(A.COLLECT_PATH.read_text())
    audit = A.verify_bundle(data)
    assert audit["exp03_cells"] == 37
    assert audit["exp04_cells"] == 6
    assert audit["all_verified"] is True

    res03 = A.analyze_exp03(data, audit)
    res04 = A.analyze_exp04(data, audit, res03["base"])
    assert len(res03["methods"]) == 6
    assert len(res04["orders"]) == 2
    assert res03["contrasts_vs_sequential"]["jr1"]["gsm8k"]["sign_flip_p"] == 2.0 / 64.0
    assert res03["resources"]["total_gpu_hours"] > 0
    assert res04["resources"]["total_gpu_hours"] > 0
