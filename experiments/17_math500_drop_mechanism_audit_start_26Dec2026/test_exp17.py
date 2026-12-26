"""CPU unit tests for Exp 17 MATH-500 drop-mechanism analyzer."""
from __future__ import annotations

import analyze_math500_drop as A


def test_hash4_extraction_and_rescue():
    base_rows = [
        {"id": "math500:test/algebra/1.json", "gold": "42", "correct": True, "hendrycks_correct": True, "boxed": "42", "truncated": False, "parse_fail": False, "gen_tokens": 100, "text": "Answer is \\boxed{42}."},
        {"id": "math500:test/algebra/2.json", "gold": "7", "correct": True, "hendrycks_correct": True, "boxed": "7", "truncated": False, "parse_fail": False, "gen_tokens": 120, "text": "Answer is \\boxed{7}."},
        {"id": "math500:test/geometry/3.json", "gold": "9", "correct": True, "hendrycks_correct": True, "boxed": "9", "truncated": False, "parse_fail": False, "gen_tokens": 200, "text": "Answer is \\boxed{9}."},
        {"id": "math500:test/geometry/4.json", "gold": "5", "correct": False, "hendrycks_correct": False, "boxed": "3", "truncated": False, "parse_fail": False, "gen_tokens": 150, "text": "Answer is \\boxed{3}."},
    ]
    trained_rows = [
        # Rescued by #### bleed-through (no \boxed{})
        {"id": "math500:test/algebra/1.json", "gold": "42", "correct": False, "hendrycks_correct": False, "boxed": None, "truncated": False, "parse_fail": True, "gen_tokens": 90, "text": "Reasoning...\n#### 42"},
        # Truncated failure
        {"id": "math500:test/algebra/2.json", "gold": "7", "correct": False, "hendrycks_correct": False, "boxed": None, "truncated": True, "parse_fail": True, "gen_tokens": 2048, "text": "Long loop..."},
        # Boxed non-truncated wrong (genuine reasoning error)
        {"id": "math500:test/geometry/3.json", "gold": "9", "correct": False, "hendrycks_correct": False, "boxed": "8", "truncated": False, "parse_fail": False, "gen_tokens": 180, "text": "Therefore \\boxed{8}."},
        # Gained item
        {"id": "math500:test/geometry/4.json", "gold": "5", "correct": True, "hendrycks_correct": True, "boxed": "5", "truncated": False, "parse_fail": False, "gen_tokens": 140, "text": "Therefore \\boxed{5}."},
    ]
    base_by_id = {r["id"]: r for r in base_rows}
    s = A.summarize_cell(trained_rows, base_by_id)
    assert s["math_verify_acc"] == 25.0
    assert s["lenient_hash4_acc"] == 50.0
    assert s["hash4_rescue_gain_pp"] == 25.0
    assert s["has_hash4_rate"] == 25.0
    assert s["hash4_without_boxed_rate"] == 25.0
    assert s["truncated_rate"] == 25.0
    flips = s["vs_base_flips"]
    assert flips["base_ok_trained_bad"] == 3
    assert flips["base_bad_trained_ok"] == 1
    assert flips["lost_truncated"] == 1
    assert flips["lost_nontrunc_no_box_hash4"] == 1
    assert flips["lost_nontrunc_no_box_plain"] == 0
    assert flips["lost_valid_boxed_nontrunc"] == 1
    # Disjoint partition sums exactly to base_ok_trained_bad
    assert (
        flips["lost_truncated"]
        + flips["lost_nontrunc_no_box_hash4"]
        + flips["lost_nontrunc_no_box_plain"]
        + flips["lost_valid_boxed_nontrunc"]
        == flips["base_ok_trained_bad"]
    )
    assert flips["gained_valid_boxed_nontrunc"] == 1
    assert flips["net_valid_boxed_nontrunc"] == 0
    assert s["cond_acc_valid_boxed_nontrunc"] == 50.0
