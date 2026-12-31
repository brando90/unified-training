#!/usr/bin/env python3
"""Print a read-only Sherlock extractor for stored Exp 04/08 learning-curve summaries."""
from pathlib import Path

REMOTE = r'''
import hashlib, json, os
from pathlib import Path

SCRATCH = Path(os.environ["SCRATCH"]) / "ut_jr1"
FRACTIONS = ("000", "025", "050", "075", "100")
CELLS = []
for seed in (1101, 1102, 1103):
    CELLS.append(("exp04", "stage_sorted", seed, SCRATCH / "runs/04" / f"stage_sorted_s{seed}"))
    CELLS.append(("exp04", "interleaved", seed, SCRATCH / "runs/04" / f"interleaved_s{seed}"))
for seed in (1104, 1105, 1106):
    CELLS.append(("exp08", "stage_sorted", seed, SCRATCH / "exp08/runs" / f"stage_sorted_s{seed}"))
    CELLS.append(("exp08", "interleaved", seed, SCRATCH / "exp08/runs" / f"interleaved_s{seed}"))

rows = []
missing = []
for exp, arm, seed, root in CELLS:
    for frac in FRACTIONS:
        path = root / "eval" / f"lc_{frac}" / "summary.json"
        if not path.is_file():
            missing.append(str(path))
            continue
        raw = path.read_bytes()
        data = json.loads(raw)
        bench = data["lc_gsm8k"]
        if bench.get("n") != 256 or bench.get("complete") is not True:
            raise SystemExit(f"bad denominator {path}")
        acc = bench["acc"]
        correct = bench.get("correct")
        if correct is None:
            correct = int(round(acc * 256))
        if abs(acc - correct / 256) > 1e-12:
            raise SystemExit(f"inconsistent acc {path}")
        rows.append({
            "exp": exp,
            "arm": arm,
            "seed": seed,
            "fraction": frac,
            "n": 256,
            "correct": correct,
            "acc": acc,
            "device": data.get("device"),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "path": str(path),
        })
if missing:
    raise SystemExit("missing " + ",".join(missing))
print(json.dumps({"n_rows": len(rows), "rows": rows}, indent=2, sort_keys=True))
'''


def main():
    print(REMOTE)


if __name__ == "__main__":
    main()
