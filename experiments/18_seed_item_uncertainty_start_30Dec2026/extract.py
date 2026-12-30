"""Read original greedy scores on Sherlock. Export only counts of paired patterns."""
import collections
import hashlib
import json
from pathlib import Path

SEEDS = range(1101, 1107)
METHODS = ("fixed_joint", "smooth_joint", "jr1", "aioli")
ORDER = "stage_sorted-interleaved"
N = 1319


def pairs():
    for method in METHODS:
        yield method + "-replay", [(f"exp03_{method}_s{s}", f"exp03_replay_s{s}") for s in SEEDS]
    order = []
    for s in SEEDS:
        exp = "exp04" if s < 1104 else "exp08"
        order.append((f"{exp}_stage_sorted_s{s}", f"{exp}_interleaved_s{s}"))
    yield ORDER, order


def manifest(directory):
    plan = {}
    for tag in sorted({t for _, ps in pairs() for pair in ps for t in pair}):
        m = json.loads((directory / tag / "metrics.json").read_text())
        audit = m["m0"]
        if (m["tag"] != tag or audit["item_rescore_matches"] != N
                or audit["item_rescore_total"] != N
                or audit["rescored_correct"] != audit["stored_summary_correct"]):
            raise ValueError("M0 parity failure: " + tag)
        plan[tag] = [audit["stored_items_sha256"], audit["stored_summary_correct"]]
    if len(plan) != 42:
        raise ValueError("incomplete manifest")
    return plan


def read_scores(data, expected, tag):
    if hashlib.sha256(data).hexdigest() != expected[0]:
        raise ValueError("source hash mismatch: " + tag)
    scores = {}
    for line in data.splitlines():
        r = json.loads(line)
        if r["id"] in scores or r["gold"] is None or type(r["correct"]) is not bool:
            raise ValueError("invalid item: " + tag)
        scores[r["id"]] = (r["gold"], int(r["correct"]))
    if len(scores) != N or sum(x[1] for x in scores.values()) != expected[1]:
        raise ValueError("count mismatch: " + tag)
    return scores


def collect(root, plan):
    gold, cells = None, {}
    for tag, expected in plan.items():
        exp, arm = tag.split("_", 1)
        folder = root / "exp08/runs" if exp == "exp08" else root / "runs" / exp[-2:]
        data = (folder / arm / "eval/full_100/items_gsm8k.jsonl").read_bytes()
        records = read_scores(data, expected, tag)
        current = {key: value[0] for key, value in records.items()}
        if gold is None:
            gold = current
        if gold != current:
            raise ValueError("question or gold mismatch: " + tag)
        cells[tag] = [records[key][1] for key in gold]

    result = {}
    for name, matched in pairs():
        diffs = [[x - y for x, y in zip(cells[a], cells[b])] for a, b in matched]
        # Encode -1, 0, +1 as -, 0, + without storing any question identifiers.
        counts = collections.Counter("".join("-0+"[x + 1] for x in row) for row in zip(*diffs))
        result[name] = dict(sorted(counts.items()))
    return {"files": len(cells), "items_per_file": len(gold), "histograms": result}


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    source = next(here.parent.glob("13_*/collected/corrected_v1/out"))
    # Run the same read-only collector on the private bridge with local evidence pins.
    print("set -eu\ncd \"$SCRATCH/ut_jr1\"\npython3 - <<'PYTHON'")
    print(Path(__file__).read_text().split('if __name__ == "__main__":')[0])
    print("print(json.dumps(collect(Path.cwd(),", repr(manifest(source)), "), separators=(',', ':')))")
    print("PYTHON")
