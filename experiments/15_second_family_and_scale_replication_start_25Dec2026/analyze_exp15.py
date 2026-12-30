#!/usr/bin/env python3
"""Report all Exp 15 cells and the six preregistered paired contrasts (Parts A–C)."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path
from typing import Any

CODE = "22e2a426a4bd40fa83e825f0b0d498af9a300ba0"
GPU = "NVIDIA H100 80GB HBM3"  # Sherlock H100_SXM5, as recorded by all initial cells
SEEDS = (1101, 1102, 1103)
T975_DF2 = 4.302652729911275
# The frozen evaluator leaves expected_n null on WikiText and UltraFeedback.
DENOMINATORS = {"gsm8k": 1319, "math500": 500, "arc_easy": 2376, "mmlu": 14042, "wikitext": 62, "pref": 1985}
SCHEDULE_SHA = "db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192"
UPDATES = {"pt": 352, "sft": 326, "dpo": 200, "rl": 401}
CONFIG_SHA = {
    "3b": "2283d34b5b79e45e72d9df9f7ee9cb0aaaccb9d4eb32804196a0d904642d04fd",
    "3b_lr1e-6": "74e1c783f3aa66850ecd7760c2b6a2313e5c754f15ca0a1a5df66ea9bb2dd60d",
    "granite_lr5e-6": "9b59d72291d84025604083bb59bcf7366beec069c6de0a93226d766ed07e243a",
    "granite_lr1e-6": "d471c38986e4371bd943e192e4e53ba818300bdf5717d2b3354b77a823fa4e6f",
}
PAIRS = (
    ("H15_A1", "stage_sorted_3b", "interleaved_3b"),
    ("H15_A2", "stage_sorted_3b", "interleaved_3b_lr1e-6"),
    ("H15_A3", "stage_sorted_3b_lr1e-6", "interleaved_3b_lr1e-6"),
    ("H15_B1", "stage_sorted_granite_lr5e-6", "interleaved_granite_lr5e-6"),
    ("H15_B2", "stage_sorted_granite_lr5e-6", "interleaved_granite_lr1e-6"),
    ("H15_B3", "stage_sorted_granite_lr1e-6", "interleaved_granite_lr1e-6"),
)


def _ci95(vals: list[float]) -> dict[str, Any]:
    n = len(vals)
    if n != len(SEEDS):
        raise ValueError("three paired differences required")
    m = statistics.fmean(vals)
    sd = statistics.stdev(vals)
    half = T975_DF2 * sd / math.sqrt(n)
    observed = abs(math.fsum(vals))
    hits = sum(
        abs(math.fsum(s * v for s, v in zip(signs, vals))) >= observed - 1e-12
        for signs in itertools.product((-1, 1), repeat=n)
    )
    return {"n": n, "diffs": vals, "mean": m, "sd": sd, "lo": m - half, "hi": m + half,
            "pos": sum(v > 0 for v in vals), "neg": sum(v < 0 for v in vals), "p_signflip": hits / (2**n)}


def _metrics(summary: dict) -> dict[str, float]:
    if summary["suite"] != "full" or summary["status"] != "complete" or summary["complete"] is not True:
        raise ValueError("incomplete full evaluation")
    metrics = {}
    for bench, n in DENOMINATORS.items():
        row = summary[bench]
        if row["complete"] is not True or row["n"] != n or row.get("expected_n") not in (None, n):
            raise ValueError(f"{bench}: incomplete or wrong denominator")
        if bench == "wikitext":
            nll = row["nll_per_token"]
            if type(row["tokens"]) is not int or row["tokens"] <= 0 or not math.isfinite(nll) or nll < 0:
                raise ValueError("invalid WikiText token count or NLL")
            metrics["wikitext_nll"] = nll
            continue
        if (type(row["correct"]) is not int or not 0 <= row["correct"] <= n
                or not math.isclose(row["acc"], row["correct"] / n, rel_tol=0, abs_tol=1e-12)):
            raise ValueError(f"{bench}: inconsistent accuracy")
        metrics[bench] = 100.0 * row["acc"]
    # jr1.evaluate stores the normalized ARC-Easy score as acc.
    raw = summary["arc_easy"]["acc_raw"]
    raw_count = raw * DENOMINATORS["arc_easy"]
    if not 0 <= raw <= 1 or not math.isclose(raw_count, round(raw_count), rel_tol=0, abs_tol=1e-10):
        raise ValueError("invalid ARC-Easy raw accuracy")
    metrics["arc_easy_raw"] = 100.0 * raw
    return metrics


def _training(receipt: dict, arm: str, seed: int) -> dict:
    order = "stage_sorted" if arm.startswith("stage_sorted_") else "interleaved"
    config = arm.removeprefix(order + "_")
    if receipt["status"] != "complete" or receipt.get("error") or receipt.get("debug_stop"):
        raise ValueError("incomplete training receipt")
    if any(not math.isfinite(receipt[k]) or receipt[k] <= 0 for k in ("work_total", "wall_s")):
        raise ValueError("invalid training work or wall time")
    if (receipt["seed"] != seed or receipt["config_sha256"] != CONFIG_SHA[config]
            or receipt["replay"]["order"] != order or receipt["replay"]["schedule_sha256"] != SCHEDULE_SHA):
        raise ValueError("wrong seed, config, order or schedule")
    if receipt["precision"]["compute"] != "bf16" or receipt["precision"]["master"] != "fp32":
        raise ValueError("unexpected precision")
    exposure = receipt["exposure"]
    if set(exposure) != set(UPDATES):
        raise ValueError("expected PT, SFT, DPO and RL exposure")
    for objective, expected in UPDATES.items():
        counts = exposure[objective]
        batch = 8 if objective in ("pt", "sft") else 4
        if counts["updates"] != expected or counts["examples"] != batch * expected:
            raise ValueError(f"{objective}: incomplete schedule")
        if any(type(v) is not int or v < 0 for v in counts.values()) or counts["tokens"] < counts["target_tokens"]:
            raise ValueError(f"{objective}: invalid exposure counts")
        if objective != "rl" and counts["optimizer_steps"] != expected:
            raise ValueError(f"{objective}: missing optimizer step")
    rl = exposure["rl"]
    steps = rl["optimizer_steps"]
    if (steps > rl["updates"] or not steps <= rl["informative_groups"] <= 4 * steps
            or rl["informative_groups"] + rl["zero_variance_groups"] != rl["examples"]
            or rl["rollouts"] != 8 * rl["examples"] or rl["generated_tokens"] < rl["target_tokens"]):
        raise ValueError("inconsistent RL exposure")
    if (receipt["updates"] != sum(UPDATES.values())
            or receipt["optimizer_steps"] != sum(exposure[k]["optimizer_steps"] for k in UPDATES)):
        raise ValueError("inconsistent training totals")
    return {k: receipt[k] for k in ("exposure", "work_total", "wall_s")}


def _verdict(g: dict[str, Any], n: int) -> str:
    if g["pos"] == n and g["lo"] > 0.0:
        return "REPLICATES"
    if g["neg"] == n and g["hi"] < 0.0:
        return "REVERSES"
    return "ATTENUATED_OR_INCONCLUSIVE"


def analyze(runs_root: Path, seeds: list[int]) -> dict[str, Any]:
    if tuple(seeds) != SEEDS:
        raise ValueError("Exp 15 requires exactly seeds 1101 1102 1103 in order")
    arms = {f"{order}_{cfg}": {} for cfg in CONFIG_SHA for order in ("interleaved", "stage_sorted")}
    bases, ledger = {}, {}
    plan = [(name, None) for name in ("base_3b", "base_granite")]
    plan.extend(itertools.product(arms, seeds))
    for arm, seed in plan:
        name = arm if seed is None else f"{arm}_s{seed}"
        cell = runs_root / name
        if not (cell / "CELL_DONE").is_file():
            ledger[name] = {"status": "missing_cell_done"}
            continue
        try:
            suite = "full_000" if seed is None else "full_100"
            summary = json.loads((cell / "eval" / suite / "summary.json").read_text())
            env = json.loads((cell / "env.json").read_text())
            if env["code_commit"] != CODE or env["gpu"]["name"] != GPU:
                raise ValueError("wrong code or accelerator")
            metrics = _metrics(summary)
            training = {}
            if seed is not None:
                receipt = json.loads((cell / "receipt.json").read_text())
                training = _training(receipt, arm, seed)
                arms[arm][seed] = metrics
            else:
                bases[arm] = metrics
            ledger[name] = {"status": "complete", "code": CODE, "gpu": env["gpu"]["name"], **training}
        except (AttributeError, KeyError, OSError, OverflowError, TypeError, ValueError) as exc:
            ledger[name] = {"status": "invalid", "reason": str(exc)}

    out = {"seeds": seeds, "bases": bases, "arms": arms, "contrasts": {}, "verdicts": {},
           "ledger": ledger, "n_planned": len(plan), "denominators": DENOMINATORS,
           "n_complete": sum(row["status"] == "complete" for row in ledger.values()),
           "inference": "Descriptive paired 95% Student t intervals and exact two-sided sign flips, unadjusted."}
    for hid, left, right in PAIRS:
        if all(s in arms[left] and s in arms[right] for s in seeds):
            contrast = {m: _ci95([arms[left][s][m] - arms[right][s][m] for s in seeds])
                        for m in arms[left][seeds[0]]}
            out["contrasts"][hid] = contrast
            out["verdicts"][hid] = _verdict(contrast["gsm8k"], len(seeds))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    res = analyze(a.runs_root, a.seeds)
    txt = json.dumps(res, indent=2, allow_nan=False)
    if a.out:
        a.out.write_text(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
