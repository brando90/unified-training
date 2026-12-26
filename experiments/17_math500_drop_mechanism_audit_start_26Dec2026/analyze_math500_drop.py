#!/usr/bin/env python3
"""Exp 17: Deterministic CPU-only mechanistic audit of MATH-500 drops below base.

Reads retained items_math500.jsonl files on Sherlock scratch and outputs ONLY aggregate
statistics, error-taxonomy counts, lenient ####-rescue accuracy, subject breakdowns,
paired contrasts, and SHA-256 input hashes (NEVER writes raw completions).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

T_CRIT_95 = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118487916806,
}

try:
    from math_verify import parse as mv_parse, verify as mv_verify  # type: ignore
    HAS_MATH_VERIFY = True
except Exception:
    HAS_MATH_VERIFY = False


EXP03_ARMS = ("sequential", "replay", "fixed_joint", "smooth_joint", "aioli", "jr1")
EXP03_SEEDS = (1101, 1102, 1103, 1104, 1105, 1106)
EXP04_ARMS = ("interleaved", "stage_sorted")
EXP04_SEEDS = (1101, 1102, 1103)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_hash4_candidate(text: str) -> str | None:
    """Extract the first line/token span after the last '####' marker."""
    if "####" not in text:
        return None
    tail = text.rsplit("####", 1)[-1].strip()
    if not tail:
        return None
    first_line = tail.splitlines()[0].strip()
    first_line = first_line.rstrip(".")
    return first_line or None


def _norm_basic(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").replace(" ", "")
    if s.startswith("\\boxed{") and s.endswith("}"):
        s = s[7:-1]
    return s


def check_candidate_equiv(cand: str | None, gold: str) -> bool:
    """Check if a post-#### candidate matches gold using math-verify (else normalized match)."""
    if not cand:
        return False
    if HAS_MATH_VERIFY:
        try:
            g = mv_parse(f"\\boxed{{{gold}}}")
            p = mv_parse(f"\\boxed{{{cand}}}")
            if mv_verify(g, p):
                return True
        except Exception:
            pass
    c_norm = _norm_basic(cand)
    g_norm = _norm_basic(gold)
    if c_norm == g_norm:
        return True
    try:
        return abs(float(c_norm) - float(g_norm)) < 1e-9
    except Exception:
        return False


def subject_from_id(item_id: str) -> str:
    # e.g. "math500:test/precalculus/807.json" -> "precalculus"
    m = re.search(r"test/([^/]+)/", item_id)
    return m.group(1) if m else "unknown"


def load_items(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def summarize_cell(rows: list[dict[str, Any]], base_by_id: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    n = len(rows)
    mv_ok = 0
    hy_ok = 0
    lenient_hash4_ok = 0
    rescued_by_hash4 = 0
    has_boxed = 0
    has_hash4 = 0
    hash4_no_boxed = 0
    truncated = 0
    parse_fail = 0
    gen_tokens_sum = 0

    b_ok_t_bad = 0
    b_bad_t_ok = 0
    lost_no_boxed = 0
    lost_has_hash4 = 0
    lost_hash4_rescued = 0
    lost_truncated = 0
    lost_boxed_nontrunc_wrong = 0

    subj_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [correct, total]

    for r in rows:
        text = str(r.get("text", ""))
        gold = str(r.get("gold", ""))
        c_mv = bool(r.get("correct", False))
        c_hy = bool(r.get("hendrycks_correct", False))
        boxed_val = r.get("boxed")
        is_boxed = bool(boxed_val is not None and str(boxed_val).strip() != "") or ("\\boxed{" in text)
        is_hash4 = "####" in text
        is_trunc = bool(r.get("truncated", False))
        is_pf = bool(r.get("parse_fail", False))

        mv_ok += int(c_mv)
        hy_ok += int(c_hy)
        has_boxed += int(is_boxed)
        has_hash4 += int(is_hash4)
        hash4_no_boxed += int(is_hash4 and not is_boxed)
        truncated += int(is_trunc)
        parse_fail += int(is_pf)
        gen_tokens_sum += int(r.get("gen_tokens", 0))

        rescued = False
        if c_mv:
            lenient_hash4_ok += 1
        elif is_hash4:
            cand = extract_hash4_candidate(text)
            if check_candidate_equiv(cand, gold):
                rescued = True
                rescued_by_hash4 += 1
                lenient_hash4_ok += 1

        subj = subject_from_id(str(r.get("id", "")))
        subj_counts[subj][0] += int(c_mv)
        subj_counts[subj][1] += 1

        if base_by_id is not None:
            b = base_by_id.get(str(r.get("id", "")))
            if b is not None:
                b_mv = bool(b.get("correct", False))
                if b_mv and not c_mv:
                    b_ok_t_bad += 1
                    if not is_boxed:
                        lost_no_boxed += 1
                    if is_hash4:
                        lost_has_hash4 += 1
                    if rescued:
                        lost_hash4_rescued += 1
                    if is_trunc:
                        lost_truncated += 1
                    if is_boxed and not is_trunc:
                        lost_boxed_nontrunc_wrong += 1
                elif (not b_mv) and c_mv:
                    b_bad_t_ok += 1

    pct = lambda k: 100.0 * k / max(1, n)
    out: dict[str, Any] = {
        "n": n,
        "math_verify_acc": pct(mv_ok),
        "hendrycks_acc": pct(hy_ok),
        "lenient_hash4_acc": pct(lenient_hash4_ok),
        "hash4_rescue_gain_pp": pct(rescued_by_hash4),
        "rescued_by_hash4_count": rescued_by_hash4,
        "has_boxed_rate": pct(has_boxed),
        "has_hash4_rate": pct(has_hash4),
        "hash4_without_boxed_rate": pct(hash4_no_boxed),
        "truncated_rate": pct(truncated),
        "parse_fail_rate": pct(parse_fail),
        "mean_gen_tokens": gen_tokens_sum / max(1, n),
        "by_subject_acc": {s: round(100.0 * c / max(1, t), 2) for s, (c, t) in sorted(subj_counts.items())},
    }
    if base_by_id is not None:
        out["vs_base_flips"] = {
            "base_ok_trained_bad": b_ok_t_bad,
            "base_bad_trained_ok": b_bad_t_ok,
            "net_items": b_bad_t_ok - b_ok_t_bad,
            "lost_no_boxed": lost_no_boxed,
            "lost_has_hash4": lost_has_hash4,
            "lost_hash4_rescued": lost_hash4_rescued,
            "lost_truncated": lost_truncated,
            "lost_boxed_nontrunc_wrong": lost_boxed_nontrunc_wrong,
        }
    return out


def _ci95(vals: list[float]) -> dict[str, Any]:
    n = len(vals)
    mean = statistics.fmean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tcrit = T_CRIT_95[n - 1] if n > 1 else 0.0
    return {"n": n, "mean": mean, "sd": sd, "lo": mean - tcrit * se, "hi": mean + tcrit * se}


def _signflip_p(diffs: list[float]) -> float:
    n = len(diffs)
    obs = abs(statistics.fmean(diffs))
    ge = 0
    for mask in range(1 << n):
        s = sum(diffs[i] if ((mask >> i) & 1) else -diffs[i] for i in range(n))
        if abs(s / n) >= obs - 1e-12:
            ge += 1
    return ge / (1 << n)


def analyze_runs_root(runs_root: Path) -> dict[str, Any]:
    base_path = runs_root / "03" / "base" / "eval" / "full_000" / "items_math500.jsonl"
    base_rows = load_items(base_path)
    base_by_id = {str(r["id"]): r for r in base_rows}

    manifest: dict[str, str] = {"exp03_base": sha256_file(base_path)}
    cells: dict[str, dict[str, Any]] = {"exp03_base": summarize_cell(base_rows, None)}

    for arm in EXP03_ARMS:
        for s in EXP03_SEEDS:
            p = runs_root / "03" / f"{arm}_s{s}" / "eval" / "full_100" / "items_math500.jsonl"
            key = f"exp03_{arm}_s{s}"
            manifest[key] = sha256_file(p)
            cells[key] = summarize_cell(load_items(p), base_by_id)

    for arm in EXP04_ARMS:
        for s in EXP04_SEEDS:
            p = runs_root / "04" / f"{arm}_s{s}" / "eval" / "full_100" / "items_math500.jsonl"
            key = f"exp04_{arm}_s{s}"
            manifest[key] = sha256_file(p)
            cells[key] = summarize_cell(load_items(p), base_by_id)

    metrics = (
        "math_verify_acc",
        "hendrycks_acc",
        "lenient_hash4_acc",
        "hash4_rescue_gain_pp",
        "has_boxed_rate",
        "has_hash4_rate",
        "hash4_without_boxed_rate",
        "truncated_rate",
        "parse_fail_rate",
        "mean_gen_tokens",
    )

    arm_summaries: dict[str, Any] = {"exp03_base": {m: cells["exp03_base"][m] for m in metrics}}
    for prefix, arms, seeds in (("exp03", EXP03_ARMS, EXP03_SEEDS), ("exp04", EXP04_ARMS, EXP04_SEEDS)):
        for arm in arms:
            arm_cells = [cells[f"{prefix}_{arm}_s{s}"] for s in seeds]
            sdict = {m: _ci95([c[m] for c in arm_cells]) for m in metrics}
            flip_keys = list(arm_cells[0]["vs_base_flips"].keys())
            sdict["vs_base_flips_mean"] = {
                fk: statistics.fmean([c["vs_base_flips"][fk] for c in arm_cells]) for fk in flip_keys
            }
            arm_summaries[f"{prefix}_{arm}"] = sdict

    # Paired contrast: exp04 stage_sorted - interleaved (n=3)
    exp04_contrast: dict[str, Any] = {}
    for m in metrics:
        diffs = [
            cells[f"exp04_stage_sorted_s{s}"][m] - cells[f"exp04_interleaved_s{s}"][m]
            for s in EXP04_SEEDS
        ]
        exp04_contrast[m] = {**_ci95(diffs), "p_signflip": _signflip_p(diffs)}

    return {
        "n_cells": len(cells),
        "has_math_verify": HAS_MATH_VERIFY,
        "sha256_manifest": manifest,
        "arm_summaries": arm_summaries,
        "exp04_stage_sorted_minus_interleaved": exp04_contrast,
        "cells": cells,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, default=Path("/scratch/users/brando9/ut_jr1/runs"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = analyze_runs_root(a.runs_root)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {a.out} (n_cells={res['n_cells']}, has_math_verify={res['has_math_verify']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
