"""Tests for analyze_exp12.py, written before any Exp 12 result existed (PREREG.md rules H12-1, H12-2, H12-3).

    cd experiments/12_jr1_h200_same_hardware_control_start_21Dec2026 && python3 -m pytest -q test_analyze_exp12.py

CPU only. Synthetic Exp 12 cells are built in a temporary directory around the committed Exp 10 seq5e6 cells (S200) and the
pinned Exp 03 jr1 cells (J100), so every contrast has a known value. The committed-results test runs only once collected/runs12
and analysis_output.json exist and then recomputes into a temporary path.
"""
import contextlib
import io
import json
import os
import statistics as st
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_exp12 as a  # noqa: E402

SEEDS = a.SEEDS


def seq(seed):
    return json.load(open(os.path.join(a.SEQ_DIR, f"seq5e6_s{seed}", "eval", "full_100", "summary.json")))


def j100(seed):
    return json.load(open(a.REF))["exp03"][f"jr1_s{seed}"]["full"]


def write_cell(runs, seed, d_pp, device="NVIDIA H200 (cuda:0)", host="skampere2.stanford.edu", cfg=a.CFG_SHA, commit=a.CODE_COMMIT,
               status="complete", done=True, gsm_n=1319, gpu_name="NVIDIA H200", eval_complete=True):
    """A synthetic jr1h200 cell whose GSM8K is the seq5e6 value plus d_pp points (so D = d_pp exactly)."""
    base = seq(seed)
    d = os.path.join(runs, f"jr1h200_s{seed}")
    os.makedirs(os.path.join(d, "eval", "full_100"))
    summ = {"complete": eval_complete, "device": device, "wall_s": 2500.0}
    for b in a.B:
        summ[b] = {"acc": base[b]["acc"], "complete": True, "n": base[b]["n"], "correct": 0}
    summ["gsm8k"].update(acc=base["gsm8k"]["acc"] + d_pp / 100.0, n=gsm_n)
    summ["wikitext"] = {"complete": True, "nll_per_token": base["wikitext"]["nll_per_token"] + 0.001}
    json.dump(summ, open(os.path.join(d, "eval", "full_100", "summary.json"), "w"))
    json.dump({"status": status, "method": "jr1", "seed": seed, "config_sha256": cfg, "versions": {"repo_head": commit},
               "wall_s": 3000.0, "resumes": 0, "peak_memory_bytes": 35e9}, open(os.path.join(d, "receipt.json"), "w"))
    json.dump({"code_commit": commit, "host": host, "gpu": {"name": gpu_name}, "timestamp": "2026-12-21T23:00:00+00:00"},
              open(os.path.join(d, "env.json"), "w"))
    if done:
        open(os.path.join(d, "CELL_DONE"), "w").close()


def make_runs(tmp, d_pp, **kw):
    for s, d in zip(SEEDS, d_pp):
        write_cell(tmp, s, d, **kw)


def run_main(runs, out_json=None):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        payload = a.main(runs, out_json=out_json)
    return buf.getvalue(), payload


class StatisticsTest(unittest.TestCase):
    def test_exp10_cross_hardware_contrast_is_reproduced_from_pinned_files(self):
        C = [j100(s)["gsm8k"]["acc"] * 100 - seq(s)["gsm8k"]["acc"] * 100 for s in SEEDS]
        c = a.contrast(C)
        self.assertAlmostEqual(c["mean"], 3.7149, places=3)
        self.assertAlmostEqual(c["lo"], 0.43, places=2)
        self.assertAlmostEqual(c["hi"], 7.00, places=2)
        self.assertAlmostEqual(c["p"], 0.09375, places=6)
        self.assertEqual(c["positive"], 5)

    def test_signflip_needs_all_six_signs_equal_for_p_below_five_percent(self):
        self.assertAlmostEqual(a.signflip([1.0] * 6), 2 / 64)
        self.assertGreater(a.signflip([1, 1, 1, 1, 1, -0.1]), 0.05)
        self.assertGreater(a.signflip([1, 1, 1, 1, 1, 0.0]), 0.05)   # a zero blocks p <= 0.05 as well

    def test_t_interval_matches_hand_value(self):
        m, lo, hi = a.ci([1, 2, 3, 4, 5, 6])
        h = 2.570582 * st.stdev([1, 2, 3, 4, 5, 6]) / 6 ** 0.5
        self.assertAlmostEqual(m, 3.5); self.assertAlmostEqual(lo, 3.5 - h); self.assertAlmostEqual(hi, 3.5 + h)


class VerdictRulesTest(unittest.TestCase):
    def test_confirmed_needs_interval_above_zero_and_all_six_positive(self):
        self.assertEqual(a.primary_verdict([2, 3, 2.5, 3, 2, 3.5]), "SAME-HARDWARE CONFIRMED")

    def test_all_six_positive_but_interval_includes_zero_is_direction_only(self):
        d = [0.1, 0.1, 0.1, 0.1, 0.1, 8.0]
        self.assertLess(a.contrast(d)["lo"], 0)
        self.assertEqual(a.contrast(d)["positive"], 6)
        self.assertEqual(a.primary_verdict(d), "DIRECTION ONLY")

    def test_interval_above_zero_but_five_of_six_positive_is_direction_only(self):
        d = [3, 3, 3, 3, 3, -0.1]
        self.assertGreater(a.contrast(d)["lo"], 0)
        self.assertGreater(a.contrast(d)["p"], 0.05)
        self.assertEqual(a.primary_verdict(d), "DIRECTION ONLY")

    def test_four_of_six_positive_with_positive_mean_is_direction_only(self):
        self.assertEqual(a.primary_verdict([2, 2, 2, 2, -1, -1]), "DIRECTION ONLY")

    def test_three_of_six_positive_is_not_supported_even_with_positive_mean(self):
        self.assertEqual(a.primary_verdict([10, 10, 10, -0.1, -0.1, -0.1]), "NOT SUPPORTED")

    def test_zero_or_negative_mean_is_not_supported(self):
        self.assertEqual(a.primary_verdict([1, -1, 1, -1, 1, -1]), "NOT SUPPORTED")
        self.assertEqual(a.primary_verdict([1, -2, 1, -2, 1, -2]), "NOT SUPPORTED")

    def test_reversed_only_when_the_whole_interval_is_below_zero(self):
        self.assertEqual(a.primary_verdict([-2, -3, -2, -3, -2, -3]), "NOT SUPPORTED (REVERSED)")

    def test_drift_labels(self):
        self.assertEqual(a.drift_label([0.1, -0.1, 0.2, -0.2, 0.1, 0.0]), "WITHIN 2.0 PP; EQUIVALENT WITHIN ±2.0 PP")
        self.assertEqual(a.drift_label([4, -2, 3, -1, 2, 0]), "WITHIN 2.0 PP")
        self.assertEqual(a.drift_label([-3, -2.5, -3.5, -2.8, -3.2, -3]), "DRIFT PRESENT")

    def test_drift_equivalence_uses_the_90_percent_interval(self):
        # added after the light QA (12-22-2026): swapping the 90% t value for the 95% one used to pass every test.
        # Here the 95% upper bound is 2.16 (> 2.0) but the 90% upper bound is 1.91 (< 2.0), so only the 90% interval is EQUIVALENT.
        d = [-1.0, 0.5, 1.3, 1.5, 1.7, 2.0]
        c = a.contrast(d)
        m = sum(d) / 6
        se = (sum((x - m) ** 2 for x in d) / 5) ** 0.5 / 6 ** 0.5
        self.assertAlmostEqual(c["hi90"], m + 2.015048 * se, places=9)
        self.assertAlmostEqual(c["lo90"], m - 2.015048 * se, places=9)
        self.assertGreater(c["hi"], 2.0)
        self.assertLess(c["hi90"], 2.0)
        self.assertEqual(a.drift_label(d), "WITHIN 2.0 PP; EQUIVALENT WITHIN ±2.0 PP")

    def test_drift_threshold_is_2_pp_on_both_sides(self):
        # added after the light QA: any threshold between about 1.0 and 3.0 used to pass.
        self.assertEqual(a.drift_label([2.1, 1.9, 2.2, 2.0, 2.3, 2.1]), "DRIFT PRESENT")
        self.assertEqual(a.drift_label([-2.1, -1.9, -2.2, -2.0, -2.3, -2.1]), "DRIFT PRESENT")
        self.assertTrue(a.drift_label([1.9, 1.7, 2.0, 1.8, 1.9, 1.8]).startswith("WITHIN 2.0 PP"))
        self.assertTrue(a.drift_label([-1.9, -1.7, -2.0, -1.8, -1.9, -1.8]).startswith("WITHIN 2.0 PP"))


class SyntheticRunTest(unittest.TestCase):
    def check(self, d_pp, verdict):
        with tempfile.TemporaryDirectory() as tmp:
            runs = os.path.join(tmp, "runs12"); os.makedirs(runs); make_runs(runs, d_pp)
            out = os.path.join(tmp, "out.json")
            text, p = run_main(runs, out_json=out)
            self.assertTrue(p["complete"])
            self.assertIn(f"VERDICT: {verdict}", text)
            self.assertEqual(p["H12_1"]["verdict"], verdict)
            for got, want in zip(p["metrics"]["gsm8k"]["D"], d_pp):
                self.assertAlmostEqual(got, want, places=6)
            C = p["metrics"]["gsm8k"]["C"]
            for dd, dl, cc in zip(p["metrics"]["gsm8k"]["D"], p["metrics"]["gsm8k"]["delta"], C):
                self.assertAlmostEqual(cc, dd - dl, places=9)
            self.assertAlmostEqual(st.mean(p["metrics"]["gsm8k"]["D"]) - st.mean(p["metrics"]["gsm8k"]["delta"]), 3.7149, places=3)
            self.assertTrue(os.path.exists(out))
            self.assertEqual(json.load(open(out))["H12_1"]["verdict"], verdict)
            return text, p

    def test_complete_run_confirmed(self):
        self.check([3, 2, 4, 3, 2, 5], "SAME-HARDWARE CONFIRMED")

    def test_complete_run_direction_only(self):
        self.check([4, 3, -1, 5, 2, 1], "DIRECTION ONLY")

    def test_complete_run_not_supported(self):
        self.check([1, -1, 2, -2, 0.5, -0.5], "NOT SUPPORTED")

    def test_complete_run_reversed(self):
        self.check([-2, -3, -2, -3, -2, -3], "NOT SUPPORTED (REVERSED)")

    def test_drift_is_the_jr1_h200_minus_h100_difference(self):
        _, p = self.check([3, 2, 4, 3, 2, 5], "SAME-HARDWARE CONFIRMED")
        want = [(seq(s)["gsm8k"]["acc"] - j100(s)["gsm8k"]["acc"]) * 100 + d for s, d in zip(SEEDS, [3, 2, 4, 3, 2, 5])]
        for got, w in zip(p["metrics"]["gsm8k"]["delta"], want):
            self.assertAlmostEqual(got, w, places=6)

    def test_secondary_metrics_are_reported_for_all_three_contrasts(self):
        _, p = self.check([3, 2, 4, 3, 2, 5], "SAME-HARDWARE CONFIRMED")
        for b in ("math500", "mmlu", "arc_easy", "wikitext_nll"):
            self.assertEqual(set(p["H12_3"][b]), {"D", "delta", "C"})
        self.assertAlmostEqual(p["H12_3"]["wikitext_nll"]["D"]["mean"], 0.001, places=6)   # synthetic cells add 0.001 NLL
        self.assertAlmostEqual(p["H12_3"]["math500"]["D"]["mean"], 0.0, places=6)

    def test_output_records_pins_and_cell_accounting(self):
        _, p = self.check([3, 2, 4, 3, 2, 5], "SAME-HARDWARE CONFIRMED")
        self.assertEqual(p["pins"]["seq5e6_summaries_sha256"], a.SEQ_PIN)
        self.assertEqual(len(p["pins"]["jr1h200_summaries_sha256"]), 64)
        self.assertEqual(sorted(p["cells"]), [f"jr1h200_s{s}" for s in SEEDS])


class IncompleteRunTest(unittest.TestCase):
    def run_case(self, build, expect):
        with tempfile.TemporaryDirectory() as tmp:
            runs = os.path.join(tmp, "runs12"); os.makedirs(runs); build(runs)
            out = os.path.join(tmp, "out.json")
            text, p = run_main(runs, out_json=out)
            self.assertFalse(p["complete"])
            self.assertIn("INCOMPLETE", text)
            self.assertNotIn("VERDICT", text)
            self.assertIn(expect, text)
            self.assertFalse(os.path.exists(out), "analysis_output.json must never be written for an incomplete run")

    def test_missing_cell(self):
        def build(runs):
            for s, d in list(zip(SEEDS, [3] * 6))[:5]: write_cell(runs, s, d)
        self.run_case(build, "jr1h200_s1106: MISSING - not started")

    def test_unfinished_cell_without_cell_done(self):
        def build(runs):
            for s, d in zip(SEEDS, [3] * 6): write_cell(runs, s, d, done=(s != 1103))
        self.run_case(build, "jr1h200_s1103: MISSING - unfinished")

    def test_cell_trained_on_an_h100_is_invalid(self):
        def build(runs):
            for s, d in zip(SEEDS, [3] * 6): write_cell(runs, s, d, device="NVIDIA H100 80GB HBM3 (cuda:0)" if s == 1101 else "NVIDIA H200 (cuda:0)",
                                                      gpu_name="NVIDIA H100 80GB HBM3" if s == 1101 else "NVIDIA H200")
        self.run_case(build, "jr1h200_s1101: INVALID")

    def test_wrong_config_hash_is_invalid(self):
        def build(runs):
            for s, d in zip(SEEDS, [3] * 6): write_cell(runs, s, d, cfg="0" * 64 if s == 1102 else a.CFG_SHA)
        self.run_case(build, "config hash differs")

    def test_wrong_code_commit_is_invalid(self):
        def build(runs):
            for s, d in zip(SEEDS, [3] * 6): write_cell(runs, s, d, commit="a" * 40 if s == 1104 else a.CODE_COMMIT)
        self.run_case(build, "code commit differs")

    def test_wrong_host_is_invalid(self):
        def build(runs):
            for s, d in zip(SEEDS, [3] * 6): write_cell(runs, s, d, host="sherlock.stanford.edu" if s == 1105 else "skampere2.stanford.edu")
        self.run_case(build, "is not skampere2")

    def test_receipt_not_complete_is_invalid(self):
        def build(runs):
            for s, d in zip(SEEDS, [3] * 6): write_cell(runs, s, d, status="debug_stopped" if s == 1106 else "complete")
        self.run_case(build, "receipt status 'debug_stopped'")

    def test_partial_gsm8k_evaluation_is_invalid(self):
        def build(runs):
            for s, d in zip(SEEDS, [3] * 6): write_cell(runs, s, d, gsm_n=1000 if s == 1101 else 1319)
        self.run_case(build, "GSM8K n=1000")

    def test_incomplete_run_leaves_an_existing_analysis_output_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = os.path.join(tmp, "runs12"); os.makedirs(runs)
            for s, d in list(zip(SEEDS, [3] * 6))[:4]: write_cell(runs, s, d)
            out = os.path.join(tmp, "out.json"); open(out, "w").write("SENTINEL")
            run_main(runs, out_json=out)
            self.assertEqual(open(out).read(), "SENTINEL")

    def test_command_line_exit_code_is_3_when_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run([sys.executable, os.path.join(HERE, "analyze_exp12.py"), tmp], capture_output=True, text=True)
        self.assertEqual(r.returncode, 3)
        self.assertIn("INCOMPLETE", r.stdout)
        self.assertFalse(os.path.exists(os.path.join(tmp, "analysis_output.json")))


class PinTest(unittest.TestCase):
    def test_tampered_seq_pin_is_detected(self):
        old = a.SEQ_PIN; a.SEQ_PIN = "0" * 64
        try:
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(AssertionError):
                    run_main(tmp)
        finally:
            a.SEQ_PIN = old

    def test_tampered_reference_pin_is_detected(self):
        old = a.REF_SHA; a.REF_SHA = "0" * 64
        try:
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(AssertionError):
                    run_main(tmp)
        finally:
            a.REF_SHA = old

    def test_exp10_cross_check_catches_a_changed_committed_mean(self):
        old = a.EXP10_JSON
        with tempfile.TemporaryDirectory() as tmp:
            fake = os.path.join(tmp, "analysis_output.json"); json.dump({"H10_A1": {"mean": 9.99}}, open(fake, "w"))
            runs = os.path.join(tmp, "runs12"); os.makedirs(runs); make_runs(runs, [3] * 6)
            a.EXP10_JSON = fake
            try:
                with self.assertRaises(AssertionError):
                    run_main(runs)
            finally:
                a.EXP10_JSON = old

    def test_committed_seq5e6_cells_are_all_h200_on_skampere2(self):
        for s in SEEDS:
            env = json.load(open(os.path.join(a.SEQ_DIR, f"seq5e6_s{s}", "env.json")))
            self.assertIn("skampere2", env["host"]); self.assertIn("H200", json.dumps(env["gpu"]))
            self.assertEqual(env["code_commit"], a.CODE_COMMIT)


class CommittedResultsTest(unittest.TestCase):
    RUNS = os.path.join(HERE, "collected", "runs12")
    OUT = os.path.join(HERE, "analysis_output.json")

    @unittest.skipUnless(os.path.isdir(os.path.join(HERE, "collected", "runs12")) and os.path.exists(os.path.join(HERE, "analysis_output.json")),
                         "Exp 12 results not collected yet")
    def test_committed_analysis_output_matches_a_fresh_recomputation(self):
        with tempfile.TemporaryDirectory() as tmp:
            fresh = os.path.join(tmp, "fresh.json")
            run_main(self.RUNS, out_json=fresh)
            new, old = json.load(open(fresh)), json.load(open(self.OUT))
        self.assertEqual(new, old)


if __name__ == "__main__":
    unittest.main()
