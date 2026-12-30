"""Verify stored results using the published cell summaries, or rerun all draws."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import statistics

from extract import ORDER, N, manifest, pairs

HERE = Path(__file__).resolve().parent
PIN = {
    "analysis.json": "d77c5febe01a271443a369d21fb378d78582574b11c99b64098af3eedac92f81",
    "patterns.json": "32018f35ed9189c0d0647e70dfde4fa28211a99c8d7c93abee3a80611e6a1bac",
}


def load(name):
    data = (HERE / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != PIN[name]:
        raise ValueError("changed input: " + name)
    return json.loads(data)


def check():
    out, data = load("analysis.json"), load("patterns.json")
    plan = manifest(next(HERE.parent.glob("13_*/collected/corrected_v1/out")))
    if hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() != out["manifest_sha256"]:
        raise ValueError("source manifest mismatch")
    if (data["files"], data["items_per_file"], out["patterns_sha256"]) != (42, N, PIN["patterns.json"]):
        raise ValueError("changed denominator or histogram")
    results = out["contrasts"]
    if set(results) != set(dict(pairs())) or set(data["histograms"]) != set(results):
        raise ValueError("contrast mismatch")
    for name, matched in pairs():
        counts = data["histograms"][name]
        if sum(counts.values()) != N:
            raise ValueError("wrong item count")
        r = results[name]
        for i, (a, b) in enumerate(matched):
            diff = plan[a][1] - plan[b][1]
            total = sum(("-0+".index(key[i]) - 1) * n for key, n in counts.items())
            if total != diff or not math.isclose(100 * diff / N, r["seed_pp"][i], abs_tol=1e-10):
                raise ValueError("paired total mismatch: " + name)
        if not math.isclose(statistics.fmean(r["seed_pp"]), r["mean_pp"], abs_tol=1e-10):
            raise ValueError("mean mismatch")
    return out


def table(out):
    rows = []
    labels = ("Fixed joint", "Smooth joint", "J-R1", "Aioli", "Staged $-$ interleaved")
    for label, (name, _) in zip(labels, pairs()):
        r = out["contrasts"][name]
        mean = r["mean_pp"]
        lo, hi = r["crossed99"]
        if name != ORDER:
            label += " $-$ replay"
        rows.append(f"{label} & {mean:+.2f} & [{lo:+.2f}, {hi:+.2f}] " + chr(92)*2)
    return "\n".join(rows) + "\n\\bottomrule\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write-table", action="store_true")
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args()
    result = check()
    if args.rerun:
        from analyze import reproduce
        if result != reproduce():
            raise ValueError("crossed resampling mismatch")
    path = HERE.parents[1] / "paper/exp18_rows.tex"
    if args.write_table:
        path.write_text(table(result))
    if path.read_text() != table(result):
        raise ValueError("stale manuscript table")
    print("OK: 42 cells, 1,319 questions, 30 paired differences, five intervals and TeX rows")
