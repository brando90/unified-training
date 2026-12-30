"""Reproduce the five pre-specified sensitivity intervals from aggregate counts."""
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from extract import N, ORDER, manifest, pairs

HERE = Path(__file__).resolve().parent
DRAWS = 20_000
T5 = 2.5705818366147395


def unpack(histogram):
    patterns = {}
    for key, count in histogram.items():
        if (len(key) != 6 or set(key) - set("-0+")
                or type(count) is not int or count < 1):
            raise ValueError("invalid pattern or count")
        patterns[tuple("-0+".index(x) - 1 for x in key)] = count
    if sum(patterns.values()) != N:
        raise ValueError("question count mismatch")
    ordered = sorted(patterns)
    return np.array(ordered), np.array([patterns[k] for k in ordered])


def estimate(histogram, expected, index, draws=DRAWS):
    differences, counts = unpack(histogram)
    totals = counts @ differences
    if not np.array_equal(totals, expected):
        raise ValueError("seed totals differ from pinned greedy counts")
    seeds = totals * 100 / N
    mean = float(seeds.mean())
    sd = float(seeds.std(ddof=1))
    half = T5 * sd / math.sqrt(6)
    # Integer sums avoid rounding away tied permutations.
    signs = np.array(list(itertools.product((-1, 1), repeat=6)))
    p = float(np.mean(abs(signs @ totals) >= abs(sum(totals))))
    rng = np.random.Generator(np.random.PCG64(20261230 + index))
    prob = counts / N
    samples = np.empty(draws)
    for k in range(draws):
        cols = rng.integers(0, 6, size=6)
        freq = rng.multinomial(N, prob)
        # Sample the same questions for all columns and the same columns for all rows.
        samples[k] = (freq @ differences)[cols].sum() * 100 / (6 * N)
    return dict(seed_pp=seeds.tolist(), mean_pp=mean, sd_pp=sd,
                paired_t95=[mean - half, mean + half], sign_flip_p=p,
                crossed99=np.quantile(samples, [0.005, 0.995], method="linear").tolist())


def analyze(data, plan):
    if (data["files"] != 42 or data["items_per_file"] != N
            or set(data["histograms"]) != set(dict(pairs()))):
        raise ValueError("incomplete experiment")
    results = {}
    for i, (name, matched) in enumerate(pairs()):
        expected = [plan[a][1] - plan[b][1] for a, b in matched]
        results[name] = estimate(data["histograms"][name], expected, i)
    return {"contrasts": results, "draws": DRAWS, "numpy": np.__version__,
            "allows_two_pp": [name for name, r in results.items()
                              if name != ORDER and r["crossed99"][1] >= 2],
            "ordering_robust": results[ORDER]["crossed99"][0] > 0}


def reproduce():
    if np.__version__ != "2.2.6":
        raise RuntimeError("Use numpy==2.2.6 for the frozen resampling stream")
    plan = manifest(next(HERE.parent.glob("13_*/collected/corrected_v1/out")))
    data = (HERE / "patterns.json").read_bytes()
    output = analyze(json.loads(data), plan)
    output["patterns_sha256"] = hashlib.sha256(data).hexdigest()
    output["manifest_sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return output


if __name__ == "__main__":
    print(json.dumps(reproduce(), indent=2, allow_nan=False))
