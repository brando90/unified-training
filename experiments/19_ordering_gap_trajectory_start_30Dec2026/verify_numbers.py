#!/usr/bin/env python3
"""Recompute Experiment 19 contrasts from stored summaries."""
import json
import math
from pathlib import Path

import analyze as a

HERE = Path(__file__).resolve().parent
FIELDS = (
    "mean", "lo", "hi", "sd", "p_signflip", "pos", "neg", "zero",
    "n", "fraction", "replicates", "diffs",
)


def _finite(value):
    if isinstance(value, bool) or value is None:
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_finite(v) for v in value)
    return True


def compare(got, expected):
    for key in ("sanity_0pct", "H19_1", "H19_2", "H19_joint", "n_cells", "n_items"):
        if got[key] != expected[key]:
            raise SystemExit(f"mismatch {key}: {got[key]} != {expected[key]}")
    for frac in a.FRACTIONS:
        g = got["contrasts"][frac]
        e = expected["contrasts"][frac]
        for field in FIELDS:
            if field not in e or field not in g:
                raise SystemExit(f"missing {frac}.{field}")
            if not _finite(g[field]) or not _finite(e[field]):
                raise SystemExit(f"nonfinite {frac}.{field}")
            if field == "diffs":
                if len(g[field]) != len(e[field]) or any(
                    abs(x - y) > 1e-12 for x, y in zip(g[field], e[field])
                ):
                    raise SystemExit(f"mismatch {frac}.diffs")
            elif isinstance(g[field], float) or isinstance(e[field], float):
                if abs(g[field] - e[field]) > 1e-12:
                    raise SystemExit(f"mismatch {frac}.{field}")
            elif g[field] != e[field]:
                raise SystemExit(f"mismatch {frac}.{field}")
        if frac != "000":
            if "p_holm" not in g or "p_holm" not in e:
                raise SystemExit(f"missing {frac}.p_holm")
            if not _finite(g["p_holm"]) or not _finite(e["p_holm"]):
                raise SystemExit(f"nonfinite {frac}.p_holm")
            if abs(g["p_holm"] - e["p_holm"]) > 1e-12:
                raise SystemExit(f"mismatch {frac}.p_holm")


def main():
    payload = json.loads((HERE / "lc_summaries.json").read_text())
    expected = json.loads((HERE / "analysis.json").read_text())
    got = a.analyze(payload)
    compare(got, expected)
    print("PASS", got["H19_joint"], "n_rows", payload["n_rows"])


if __name__ == "__main__":
    main()
