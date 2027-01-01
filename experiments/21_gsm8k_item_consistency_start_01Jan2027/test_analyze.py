"""Deterministic tests with synthetic aggregate signs."""

import itertools
import random
import unittest
from collections import Counter
from unittest.mock import patch

import analyze


class HistogramTests(unittest.TestCase):
    def test_signed_contribution_keeps_losses_and_can_exceed_one(self):
        histogram = {(1, 1, 1): 2, (-1, -1, -1): 1, (1, 1, -1): 3,
                     (0, 0, 0): 4, (0, 1, 0): 1, (0, 0, -1): 2}
        counts, _ = analyze.count_panel(histogram)
        self.assertEqual(counts, {
            "unanimous_wins": 2, "unanimous_losses": 1, "reversals": 3,
            "all_ties": 4, "gain_only": 3, "loss_only": 3, "repeated_gain_items": 5,
            "repeated_gain_net": 9, "nonreversing_repeated_gain_net": 6, "overall_net": 5,
            "repeated_gain_share": {"numerator": 9, "denominator": 5, "value": 1.8},
        })

    def test_zero_and_negative_net_do_not_create_a_positive_share(self):
        balanced = {(1, 1, 0): 1, (-1, -1, 0): 1}
        negative = {(1, 1, 0): 1, (-1, -1, -1): 1}
        self.assertIsNone(analyze.count_panel(balanced)[0]["repeated_gain_share"]["value"])
        self.assertEqual(analyze.count_panel(negative)[0]["repeated_gain_share"]["value"], -2)

    def test_projection_merges_bins_and_retests_unanimity(self):
        histogram = {(1, 1, 0): 3, (1, 1, 1): 2, (1, -1, 0): 1}
        projected = analyze.drop_column(histogram, 2)
        self.assertEqual(projected, {(1, 1): 5, (1, -1): 1})
        self.assertEqual(analyze.count_panel(projected)[0]["unanimous_wins"], 5)

    def test_validation_rejects_invalid_inputs(self):
        valid = {name: {"000000": 1319} for name in analyze.CONTRASTS}
        data = {"files": 42, "items_per_file": 1319, "histograms": valid}
        self.assertEqual(analyze.validate(data)[analyze.CONTRASTS[0]], {(0,) * 6: 1319})
        for invalid in ({"000000": True}, {"000000": 1318}, {"000000": 1319, "++++++": 0},
                        {"00000": 1319}, {"00000x": 1319}, {"000000": 1319.0}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                analyze.validate({**data, "histograms": {**valid, analyze.CONTRASTS[0]: invalid}})
        for override in ({"files": 41}, {"items_per_file": 1318}, {"histograms": {}}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                analyze.validate({**data, **override})

    def test_load_rejects_wrong_digest(self):
        with patch("analyze.subprocess.check_output", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                analyze.load()


class PredictionTests(unittest.TestCase):
    def test_three_way_prediction_with_explicit_ties_and_coverage(self):
        panel = analyze.describe_panel({(1, 1, 0): 2, (-1, 1, 0): 3, (0, 0, 0): 1},
                                       (11, 12, 13))
        prediction = panel["prediction"]
        self.assertEqual(prediction["confusion"], [[0, 0, 3], [0, 6, 0], [3, 2, 4]])
        self.assertEqual(prediction["all_sign_agreement"]["value"], 10 / 18)
        self.assertEqual(prediction["coverage"]["value"], 12 / 18)
        self.assertEqual(prediction["nonzero_outcome_coverage"]["value"], 1)
        self.assertEqual(prediction["direction_agreement"]["value"], 4 / 10)
        self.assertEqual(prediction["global_baseline_direction_agreement"]["value"], 2 / 10)
        self.assertEqual(panel["prediction_folds"]["11"]["confusion"],
                         [[0, 0, 0], [0, 1, 0], [3, 0, 2]])

    def test_all_patterns_against_explicit_leave_out_oracle(self):
        patterns = list(itertools.product((-1, 0, 1), repeat=3))
        histogram = {row: i + 1 for i, row in enumerate(patterns)}
        actual = analyze.describe_panel(histogram, (11, 12, 13))["prediction_folds"]
        for held_out in range(3):
            expected = [[0] * 3 for _ in range(3)]
            for row, weight in histogram.items():
                voters = list(row)
                outcome = voters.pop(held_out)
                score = sum(voters)
                prediction_index = 0 if score < 0 else 2 if score > 0 else 1
                expected[prediction_index][outcome + 1] += weight
            self.assertEqual(actual[str(11 + held_out)]["confusion"], expected)

    def test_all_tied_predictions_have_zero_coverage_and_undefined_direction(self):
        summary = analyze.describe_panel({(0, 0, 0): 10}, (11, 12, 13))["prediction"]
        self.assertEqual(summary["all_sign_agreement"]["value"], 1)
        self.assertEqual(summary["coverage"]["value"], 0)
        self.assertIsNone(summary["nonzero_outcome_coverage"]["value"])
        self.assertIsNone(summary["direction_agreement"]["value"])

    def test_seed_deletion_removes_fold_and_uses_only_remaining_voters(self):
        histogram = {(1, 1, -1, 0, 0, 0): 1, (0,) * 6: 2}
        result = analyze.analyze_contrast(histogram, analyze.SEEDS, stream_seed=7, draws=3)
        full = result["observed"]["prediction_folds"]["1101"]
        deletion = result["leave_one_seed_out"]["1103"]["prediction_folds"]
        self.assertNotIn("1103", deletion)
        self.assertEqual(full["confusion"][1][2], 1)
        self.assertEqual(deletion["1101"]["confusion"][2][2], 1)
        self.assertEqual(result["deletion_ranges"]["paired_mean_pp"]["defined_deletions"], 6)


class ReferenceTests(unittest.TestCase):
    def test_every_permutation_preserves_each_ternary_margin(self):
        histogram = {(-1, 1, 0): 3, (1, 1, -1): 2, (0, -1, 1): 4}
        columns = analyze.margin_columns(histogram)
        rng = random.Random(61)
        expected = [Counter(column) for column in columns]
        draws = [analyze.permuted_histogram(columns, rng) for _ in range(20)]
        for draw in draws:
            self.assertEqual([Counter(col) for col in analyze.margin_columns(draw)], expected)
        self.assertGreater(len({tuple(sorted(draw.items())) for draw in draws}), 1)

    def test_tiny_null_has_known_support_and_reproducible_draws(self):
        histogram = {(1, 1): 1, (-1, -1): 1}
        items, folds = analyze.count_panel(histogram)
        observed = analyze.diagnostic_values(items, analyze.prediction_rates(analyze.pool_folds(folds)))
        result = analyze.permutation_reference(histogram, observed, 89, 100)
        self.assertEqual(result, analyze.permutation_reference(histogram, observed, 89, 100))
        self.assertEqual(result["unanimous_wins"]["reference95"], [0, 1])
        self.assertEqual(result["reversals"]["reference95"], [0, 2])
        self.assertEqual(result["direction_agreement"]["reference95"], [0, 1])
        self.assertEqual(result["coverage"]["reference95"], [1, 1])
        self.assertEqual(result["repeated_gain_share"]["defined_draws"], 0)
        self.assertIsNone(result["repeated_gain_share"]["p_two_sided"])

    def test_null_quantiles_inclusive_tails_and_undefined_draws(self):
        samples = [0] * 97 + [1] * 2 + [2] + [None]
        result = analyze.null_reference(2, samples)
        self.assertEqual(result["reference95"], [0, 1])
        self.assertEqual(result["p_two_sided"], 4 / 101)
        self.assertEqual(result["defined_draws"], 100)
        self.assertAlmostEqual(result["mean"], 0.04)
        self.assertEqual(analyze.null_reference(3, [3] * 100)["p_two_sided"], 1)

    def test_exact_paired_sign_flip_includes_ties(self):
        same = analyze.paired_uncertainty([2] * 6, 10)
        self.assertEqual(same["seed_sd_pp"], 0)
        self.assertEqual(same["paired_t95_pp"], [20, 20])
        self.assertEqual(same["exact_sign_flip_p"], 2 / 64)
        self.assertEqual(analyze.paired_uncertainty([2, 0, 0, 0, 0, 0], 10)["exact_sign_flip_p"], 1)
