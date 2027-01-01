"""Analyze the pinned Experiment 18 sign histograms offline."""

import hashlib
import itertools
import json
import math
import random
import statistics
import subprocess
from collections import Counter
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "00de6a563d826b690e44d36595e2bc53557add38"
SOURCE_PATH = "experiments/18_seed_item_uncertainty_start_30Dec2026/patterns.json"
SOURCE_DIGEST = "32018f35ed9189c0d0647e70dfde4fa28211a99c8d7c93abee3a80611e6a1bac"
CONTRASTS = ("fixed_joint-replay", "smooth_joint-replay", "jr1-replay",
             "aioli-replay", "stage_sorted-interleaved")
SEEDS = tuple(range(1101, 1107))
N_ITEMS = 1319
DRAWS = 4999
RANDOM_SEED = 20270101
SIGNS = "-0+"
PREDICTION_METRICS = ("all_sign_agreement", "coverage", "nonzero_outcome_coverage",
                      "direction_agreement")
T_95_DF5 = 2.570581835636314


def validate(data):
    if (data["files"], data["items_per_file"]) != (42, N_ITEMS):
        raise ValueError("unexpected Experiment 18 denominator")
    if set(data["histograms"]) != set(CONTRASTS):
        raise ValueError("unexpected Experiment 18 contrasts")
    result = {}
    for name in CONTRASTS:
        histogram = data["histograms"][name]
        if any(len(pattern) != len(SEEDS) or set(pattern) - set(SIGNS)
               or type(count) is not int or count <= 0
               for pattern, count in histogram.items()):
            raise ValueError(f"invalid pattern or count in {name}")
        if sum(histogram.values()) != N_ITEMS:
            raise ValueError(f"incomplete histogram in {name}")
        result[name] = {tuple(SIGNS.index(sign) - 1 for sign in pattern): count
                        for pattern, count in histogram.items()}
    return result


def load():
    raw = subprocess.check_output(["git", "show", f"{SOURCE}:{SOURCE_PATH}"], cwd=ROOT)
    if hashlib.sha256(raw).hexdigest() != SOURCE_DIGEST:
        raise ValueError("Experiment 18 aggregate digest mismatch")
    return validate(json.loads(raw))


def sign(value):
    return (value > 0) - (value < 0)


def rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


@cache
def pattern_properties(pattern):
    wins = pattern.count(1)
    losses = pattern.count(-1)
    net = wins - losses
    # Flatten a 3-by-3 table with prediction as row and actual sign as column.
    fold_cells = tuple(3 * (sign(net - actual) + 1) + actual + 1 for actual in pattern)
    return wins, losses, net, fold_cells


def count_panel(histogram):
    n_seeds = len(next(iter(histogram)))
    keys = ("unanimous_wins", "unanimous_losses", "reversals", "all_ties",
            "gain_only", "loss_only", "repeated_gain_items", "repeated_gain_net",
            "nonreversing_repeated_gain_net", "overall_net")
    counts = dict.fromkeys(keys, 0)
    fold_counts = [[0] * 9 for _ in range(n_seeds)]
    for pattern, frequency in histogram.items():
        wins, losses, net, fold_cells = pattern_properties(pattern)
        counts["overall_net"] += net * frequency
        if wins and losses:
            counts["reversals"] += frequency
        elif wins:
            counts["gain_only"] += frequency
            if wins == n_seeds:
                counts["unanimous_wins"] += frequency
        elif losses:
            counts["loss_only"] += frequency
            if losses == n_seeds:
                counts["unanimous_losses"] += frequency
        else:
            counts["all_ties"] += frequency
        if wins >= 2:
            counts["repeated_gain_items"] += frequency
            counts["repeated_gain_net"] += net * frequency
            if not losses:
                counts["nonreversing_repeated_gain_net"] += net * frequency
        for fold, cell in zip(fold_counts, fold_cells):
            fold[cell] += frequency
    counts["repeated_gain_share"] = rate(counts["repeated_gain_net"], counts["overall_net"])
    return counts, fold_counts


def prediction_rates(table):
    both_nonzero = table[0] + table[2] + table[6] + table[8]
    return {
        "all_sign_agreement": rate(table[0] + table[4] + table[8], sum(table)),
        "coverage": rate(sum(table[:3]) + sum(table[6:]), sum(table)),
        "nonzero_outcome_coverage": rate(both_nonzero, sum(table[::3]) + sum(table[2::3])),
        "direction_agreement": rate(table[0] + table[8], both_nonzero),
    }


def pool_folds(folds):
    return [sum(cell) for cell in zip(*folds)]


def describe_prediction(table):
    return {"confusion": [table[:3], table[3:6], table[6:]], **prediction_rates(table)}


def describe_panel(histogram, seeds):
    items, folds = count_panel(histogram)
    totals = [sum(table[2::3]) - sum(table[::3]) for table in folds]
    pooled = describe_prediction(pool_folds(folds))
    fold_results = {}
    baseline_hits = 0
    for seed, table, total in zip(seeds, folds, totals):
        baseline_sign = sign(items["overall_net"] - total)
        # Count outcomes of this sign where the item predictor made a call.
        hits = 0
        if baseline_sign:
            column = baseline_sign + 1
            hits = table[column] + table[6 + column]
        baseline_hits += hits
        fold = describe_prediction(table)
        fold["global_baseline_sign"] = SIGNS[baseline_sign + 1]
        fold["global_baseline_direction_agreement"] = rate(
            hits, fold["direction_agreement"]["denominator"])
        fold_results[str(seed)] = fold
    pooled["global_baseline_direction_agreement"] = rate(
        baseline_hits, pooled["direction_agreement"]["denominator"])
    n_items = sum(histogram.values())
    return {
        "paired_mean_pp": 100 * sum(totals) / (len(seeds) * n_items),
        "seed_totals": dict(zip(map(str, seeds), totals)),
        "items": items,
        "prediction": pooled,
        "prediction_folds": fold_results,
    }


def paired_uncertainty(totals, n_items):
    seed_pp = [100 * total / n_items for total in totals]
    sd = statistics.stdev(seed_pp)
    mean = statistics.fmean(seed_pp)
    half_width = T_95_DF5 * sd / math.sqrt(len(totals))
    extreme = sum(abs(sum(s * x for s, x in zip(signs, totals))) >= abs(sum(totals))
                  for signs in itertools.product((-1, 1), repeat=len(totals)))
    return {"seed_pp": seed_pp, "seed_sd_pp": sd,
            "paired_t95_pp": [mean - half_width, mean + half_width],
            "exact_sign_flip_p": extreme / 2 ** len(totals)}


def drop_column(histogram, omitted):
    projected = Counter()
    for pattern, count in histogram.items():
        projected[pattern[:omitted] + pattern[omitted + 1:]] += count
    return projected


def diagnostic_values(items, prediction):
    return {
        "unanimous_wins": items["unanimous_wins"],
        "unanimous_losses": items["unanimous_losses"],
        "reversals": items["reversals"],
        "repeated_gain_share": items["repeated_gain_share"]["value"],
        **{name: prediction[name]["value"] for name in PREDICTION_METRICS},
    }


def observed_values(panel):
    return diagnostic_values(panel["items"], panel["prediction"])


def deletion_ranges(panels):
    values = [{"paired_mean_pp": panel["paired_mean_pp"],
               **observed_values(panel)} for panel in panels.values()]
    ranges = {}
    for name in values[0]:
        defined = [row[name] for row in values if row[name] is not None]
        ranges[name] = {"range": [min(defined), max(defined)] if defined else None,
                        "defined_deletions": len(defined)}
    return ranges


def margin_columns(histogram):
    columns = []
    for column in zip(*histogram):
        margins = Counter()
        for outcome, count in zip(column, histogram.values()):
            margins[outcome] += count
        columns.append([outcome for outcome in (-1, 0, 1) for _ in range(margins[outcome])])
    return columns


def permuted_histogram(columns, rng):
    # Only synthetic columns assembled from margins enter this shuffle.
    for column in columns:
        rng.shuffle(column)
    return Counter(zip(*columns))


def null_reference(observed, samples):
    ordered = sorted(sample for sample in samples if sample is not None)
    size = len(ordered)
    interval = None
    mean = None
    p_value = None
    if size:
        interval = [ordered[math.ceil(size * q) - 1] for q in (0.025, 0.975)]
        mean = statistics.fmean(ordered)
        if observed is not None:
            lower = sum(sample <= observed for sample in ordered)
            upper = sum(sample >= observed for sample in ordered)
            p_value = min(1, 2 * (1 + min(lower, upper)) / (size + 1))
    return {"mean": mean, "reference95": interval, "p_two_sided": p_value,
            "defined_draws": size}


def permutation_reference(histogram, observed, stream_seed, draws):
    rng = random.Random(stream_seed)
    columns = margin_columns(histogram)
    samples = {name: [] for name in observed}
    for _ in range(draws):
        items, folds = count_panel(permuted_histogram(columns, rng))
        row = diagnostic_values(items, prediction_rates(pool_folds(folds)))
        for name, sample in row.items():
            samples[name].append(sample)
    return {name: null_reference(observed[name], values) for name, values in samples.items()}


def analyze_contrast(histogram, seeds, stream_seed, draws):
    panel = describe_panel(histogram, seeds)
    deletions = {str(seed): describe_panel(drop_column(histogram, index),
                                          seeds[:index] + seeds[index + 1:])
                 for index, seed in enumerate(seeds)}
    return {
        "observed": panel,
        "paired_uncertainty": paired_uncertainty(list(panel["seed_totals"].values()),
                                                 sum(histogram.values())),
        "permutation_null": permutation_reference(histogram, observed_values(panel),
                                                   stream_seed, draws),
        "leave_one_seed_out": deletions,
        "deletion_ranges": deletion_ranges(deletions),
    }


def main():
    histograms = load()
    result = {
        "source": {"commit": SOURCE, "path": SOURCE_PATH, "sha256": SOURCE_DIGEST},
        "items_per_contrast": N_ITEMS,
        "seeds": SEEDS,
        "confusion_axes": {"rows": SIGNS, "columns": SIGNS},
        "null_draws_per_contrast": DRAWS,
        "null_base_seed": RANDOM_SEED,
        "contrasts": {name: analyze_contrast(histograms[name], SEEDS, RANDOM_SEED + index, DRAWS)
                      for index, name in enumerate(CONTRASTS)},
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
