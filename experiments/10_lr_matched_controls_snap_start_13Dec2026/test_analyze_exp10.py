"""Tests for analyze_exp10.py, added 12-20-2026 after the four-reviewer QA of this repository.

    cd experiments/10_lr_matched_controls_snap_start_13Dec2026 && python3 -m pytest -q test_analyze_exp10.py

CPU only. Partial-data cases are built in a temporary directory from the committed Exp 03 reference cells. The
complete-data case reads the committed cells under collected/runs10 and writes only to a temporary path.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_exp10 as a  # noqa: E402

RUNS = os.path.join(HERE, "collected", "runs10")
COMMITTED_JSON = os.path.join(HERE, "analysis_output.json")


def ref_cell(method, seed=1101):
    return json.load(open(a.REF))["exp03"][f"{method}_s{seed}"]["full"]


def write_cell(runs, name, seed, accs):
    d = os.path.join(runs, f"{name}_s{seed}", "eval", "full_100")
    os.makedirs(d)
    with open(os.path.join(d, "summary.json"), "w") as fh:
        json.dump({b: {"acc": accs[b]} for b in a.B}, fh)
    open(os.path.join(runs, f"{name}_s{seed}", "CELL_DONE"), "w").close()


def anchor(method, delta_pp):
    """Accuracies (fractions) of an H200 anchor whose GSM8K differs from the H100 cell by delta_pp points."""
    full = ref_cell(method)
    accs = {b: full[b]["acc"] for b in a.B}
    accs["gsm8k"] += delta_pp / 100.0
    return accs


def run_main(runs, out_json=None):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        payload = a.main(runs, out_json=out_json)
    return buf.getvalue(), payload


class DriftFlagTest(unittest.TestCase):
    def test_missing_first_anchor_and_large_second_drift_is_unreliable_not_a_crash(self):
        # Before the fix this raised: unsupported operand type(s) for &=: 'NoneType' and 'bool'.
        with tempfile.TemporaryDirectory() as tmp:
            write_cell(tmp, "anchor_replay", 1101, anchor("replay", 3.0))
            text, _ = run_main(tmp, out_json=os.path.join(tmp, "out.json"))
        self.assertIn("anchor_seq1e6: MISSING", text)
        self.assertIn("cross-hardware contrasts: UNRELIABLE", text)

    def test_missing_anchor_with_small_drift_is_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_cell(tmp, "anchor_replay", 1101, anchor("replay", 0.5))
            text, _ = run_main(tmp, out_json=os.path.join(tmp, "out.json"))
        self.assertIn("cross-hardware contrasts: UNKNOWN (anchor missing)", text)

    def test_both_anchors_within_two_points_are_reliable(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_cell(tmp, "anchor_seq1e6", 1101, anchor("sequential", -1.0))
            write_cell(tmp, "anchor_replay", 1101, anchor("replay", 1.5))
            text, _ = run_main(tmp, out_json=os.path.join(tmp, "out.json"))
        self.assertIn("cross-hardware contrasts: RELIABLE", text)

    def test_either_anchor_beyond_two_points_is_unreliable(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_cell(tmp, "anchor_seq1e6", 1101, anchor("sequential", -1.0))
            write_cell(tmp, "anchor_replay", 1101, anchor("replay", -2.5))
            text, _ = run_main(tmp, out_json=os.path.join(tmp, "out.json"))
        self.assertIn("cross-hardware contrasts: UNRELIABLE", text)


class CommittedDataTest(unittest.TestCase):
    def test_committed_cells_give_direction_only_a1_and_interval_rule_b1(self):
        with tempfile.TemporaryDirectory() as tmp:
            text, payload = run_main(RUNS, out_json=os.path.join(tmp, "out.json"))
        self.assertIn("cross-hardware contrasts: UNRELIABLE", text)
        a1 = payload["H10_A1"]
        self.assertEqual((round(a1["mean"], 2), round(a1["lo"], 2), round(a1["hi"], 2), a1["n"]), (3.71, 0.43, 7.00, 6))
        self.assertTrue(a1["verdict_basis"].startswith("direction only"))
        line_a1 = next(l for l in text.splitlines() if l.strip().startswith("jr1") and "gsm8k" in l)
        self.assertIn("DIRECTION POSITIVE", line_a1)
        self.assertNotIn("SURVIVES", line_a1)
        line_b1 = next(l for l in text.splitlines() if l.strip().startswith("stage_sorted") and "gsm8k" in l)
        self.assertIn("WEAKENED", line_b1)
        self.assertIn("+7.51 [+3.90, +11.11]", line_b1)

    def test_partial_data_never_overwrites_the_committed_output(self):
        before = open(COMMITTED_JSON, "rb").read()
        with tempfile.TemporaryDirectory() as tmp:
            write_cell(tmp, "anchor_replay", 1101, anchor("replay", 3.0))
            text, _ = run_main(tmp)   # default output path: must be skipped for partial data
        self.assertIn("analysis_output.json not written", text)
        self.assertEqual(before, open(COMMITTED_JSON, "rb").read())


class SecondaryEndpointTest(unittest.TestCase):
    """analyze_exp10_secondary.py (WikiText NLL and compute accounting, added 12-20-2026)."""

    def setUp(self):
        sys.path.insert(0, HERE)
        import analyze_exp10_secondary as s
        self.s = s

    def run_s(self, runs, out_json=None):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = self.s.main(runs, out_json=out_json)
        return buf.getvalue(), out

    def test_committed_cells_reproduce_the_values_two_reviewers_computed_separately(self):
        # +0.001705 [+0.000573, +0.002837] and -0.014114 [-0.014453, -0.013775] were computed by the Codex review seat
        # (mega QA 12-20-2026) with its own code; this implementation must agree to six decimals.
        with tempfile.TemporaryDirectory() as tmp:
            _, out = self.run_s(RUNS, out_json=os.path.join(tmp, "o.json"))
        got = lambda c: tuple(round(c[k], 6) for k in ("mean", "lo", "hi"))
        self.assertEqual(got(out["A"]["jr1"]), (0.001705, 0.000573, 0.002837))
        self.assertEqual(got(out["B"]["stage_sorted"]), (-0.014114, -0.014453, -0.013775))
        self.assertEqual((out["A"]["jr1"]["n"], out["A"]["jr1"]["positive"]), (6, 6))
        self.assertEqual((out["B"]["stage_sorted"]["n"], out["B"]["stage_sorted"]["positive"]), (3, 0))
        self.assertLess(max(abs(v) for v in out["anchors"].values()), 1e-4)
        self.assertAlmostEqual(out["compute_h"]["all_cells_total_h"], 21.64, places=2)

    def test_partial_data_never_overwrites_the_committed_secondary_output(self):
        committed = os.path.join(HERE, "secondary_output.json")
        before = open(committed, "rb").read()
        with tempfile.TemporaryDirectory() as tmp:
            text, _ = self.run_s(tmp)   # empty runs directory: default output path must be skipped
        self.assertIn("secondary_output.json not written", text)
        self.assertEqual(before, open(committed, "rb").read())


if __name__ == "__main__":
    unittest.main()
