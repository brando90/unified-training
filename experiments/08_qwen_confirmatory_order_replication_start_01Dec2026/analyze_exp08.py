#!/usr/bin/env python3
"""Exp 08 collection summarizer and fail-closed pooled n=6 / fresh n=3 analysis + plots."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
EXP03 = ROOT.parent / "03_qwen_joint_reasoning_retention"
EXP07 = ROOT.parent / "07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026"
DEFAULT_COLLECT = ROOT / "collect" / "cell_metrics.json"
DEFAULT_OUT_DIR = ROOT / "analysis"

ARMS = ("interleaved", "stage_sorted", "joint_prefix_rl_tail")
HIST_SEEDS = (1101, 1102, 1103)
FRESH_SEEDS = (1104, 1105, 1106)
POOLED_SEEDS = (1101, 1102, 1103, 1104, 1105, 1106)
METHODS_03 = ("sequential", "replay", "fixed_joint", "smooth_joint", "aioli", "jr1")
LCS = ("000", "025", "050", "075", "100")
REPORT_METRICS = ("gsm8k", "math500", "mmlu", "arc_easy", "wikitext_nll", "pref", "lc_gsm8k_auc")
BASE_METRICS = ("gsm8k", "math500", "mmlu", "arc_easy", "wikitext_nll", "pref")
FULL_DENOMS = {"gsm8k": 1319, "math500": 500, "mmlu": 14042, "arc_easy": 2376, "wikitext": 62, "pref": 1985}
LC_DENOMS = {"lc_gsm8k": 256, "lc_mmlu": 512}

EXPECTED_EXP03_04_SHA256 = "b3d66983ecf3409a18677b9cb36c072c6e90c919d0a029de80b7d7dd81525816"
EXPECTED_EXP07_SHA256 = "395e733376a7347be9ca0eae6557264da38993bf4cb6ad8b757c2551fb0c6fd1"
EXPECTED_CODE_COMMIT = "22e2a426a4bd40fa83e825f0b0d498af9a300ba0"
PINNED_ARM_SPECS = {
    "interleaved": {
        "schedule_sha256": "db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192",
        "config_sha256": "00a61b20bf7dfb5659902f6b8033030c346233aedeeae4136da8549412298b05",
        "order": "interleaved",
    },
    "stage_sorted": {
        "schedule_sha256": "db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192",
        "config_sha256": "00a61b20bf7dfb5659902f6b8033030c346233aedeeae4136da8549412298b05",
        "order": "stage_sorted",
    },
    "joint_prefix_rl_tail": {
        "schedule_sha256": "94891c27ccd2dea076eb47ba03a38e7dd6a664035de9ae364ad1b18d82d58ae6",
        "config_sha256": "25f63f7c2f90983a4e32beac446914f17e4960f317810c7aaedb58cdf070fac3",
        "order": "interleaved",
    },
}
METRIC_SPEC = {
    "gsm8k": ("GSM8K acc %", "eval/gsm8k_test", 1319, "higher is better", True),
    "math500": ("MATH-500 acc %", "eval/math500", 500, "higher is better", True),
    "mmlu": ("MMLU acc %", "eval/mmlu_test", 14042, "higher is better", True),
    "arc_easy": ("ARC-Easy acc %", "eval/arc_easy_test", 2376, "higher is better", True),
    "wikitext_nll": ("WikiText NLL/tok", "pt/test", 62, "lower is better", False),
    "pref": ("Preference acc %", "pref/test", 1985, "higher is better", True),
    "lc_gsm8k_auc": ("lc_gsm8k AUC %", "eval/lc_gsm8k", 256, "higher is better", True),
}
PLOT_COLORS = {
    "interleaved": "#2563eb",
    "stage_sorted": "#d97706",
    "joint_prefix_rl_tail": "#059669",
    "base": "#4b5563",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def mean(xs: list[float]) -> float:
    if not xs:
        raise ValueError("mean requires at least one observation")
    return sum(xs) / len(xs)


def sample_sd(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def t_interval(xs: list[float], confidence: float = 0.95) -> dict[str, Any]:
    from scipy import stats

    n = len(xs)
    if n < 2:
        raise ValueError(f"t_interval requires n >= 2, got {n}")
    m = mean(xs)
    sd = sample_sd(xs)
    se = sd / math.sqrt(n)
    df = n - 1
    half = float(stats.t.ppf(0.5 + confidence / 2.0, df=df)) * se
    return {"n": n, "df": df, "mean": m, "sd": sd, "se": se, "ci_lo": m - half, "ci_hi": m + half}


def exact_sign_flip_pvalue(diffs: list[float]) -> float:
    n = len(diffs)
    observed = abs(sum(diffs))
    scale = max([observed, *(abs(d) for d in diffs), 1.0])
    tol = 1e-12 * scale
    extreme = sum(1 for signs in itertools.product((-1.0, 1.0), repeat=n)
                  if abs(sum(s * d for s, d in zip(signs, diffs))) >= observed - tol)
    return extreme / (2 ** n)


def trapezoid_auc(ys: list[float]) -> float:
    if len(ys) != 5:
        raise ValueError(f"trapezoid_auc expects 5 checkpoints, got {len(ys)}")
    return (0.5 * ys[0] + ys[1] + ys[2] + ys[3] + 0.5 * ys[4]) / 4.0


def _read_json_opt(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _query_sacct_elapsed(job_id: str | None) -> str | None:
    if not job_id:
        return None
    try:
        res = subprocess.run(
            ["sacct", "-j", str(job_id), "-n", "-P", "-o", "JobIDRaw,Elapsed"],
            capture_output=True, text=True, timeout=15, check=False,
        )
    except OSError:
        return None
    for line in res.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) == 2 and "." not in parts[0] and parts[1]:
            return parts[1]
    return None


def _extract_bench_block(full: dict[str, Any] | None) -> dict[str, Any] | None:
    if not full or not full.get("complete"):
        return None
    out: dict[str, Any] = {}
    for b in FULL_DENOMS:
        row = full[b]
        out[b] = {
            "n": int(row["n"]),
            "complete": bool(row.get("complete", True)),
            "acc": None if b == "wikitext" else float(row["acc"]),
            "correct": None if b == "wikitext" else int(row["correct"]),
            "nll_per_token": float(row["nll_per_token"]) if b == "wikitext" else None,
            "bits_per_byte": float(row["bits_per_byte"]) if b == "wikitext" and row.get("bits_per_byte") is not None else None,
            "parse_fail": int(row.get("parse_fail", 0)),
            "truncated": int(row.get("truncated", 0)),
        }
    return out


def _extract_lc_block(cell_dir: Path) -> tuple[dict[str, Any] | None, float]:
    lc_out: dict[str, Any] = {}
    eval_wall = 0.0
    for ck in LCS:
        s = _read_json_opt(cell_dir / "eval" / f"lc_{ck}" / "summary.json")
        if not s or not s.get("complete"):
            return None, 0.0
        g = s["lc_gsm8k"] if "lc_gsm8k" in s else s["benches"]["lc_gsm8k"]
        m = s["lc_mmlu"] if "lc_mmlu" in s else s["benches"]["lc_mmlu"]
        lc_out[ck] = {"lc_gsm8k": float(g["acc"]), "lc_mmlu": float(m["acc"]), "n_gsm": int(g["n"]), "n_mmlu": int(m["n"])}
        eval_wall += float(s.get("wall_s", 0.0))
    return lc_out, eval_wall


def _resolve_cell_status(done_txt: str | None, rec: dict[str, Any], benches: Any, lc: Any, full: Any) -> str:
    if done_txt and rec.get("status") == "complete" and benches is not None and lc is not None:
        return "complete"
    if rec.get("status"):
        return str(rec["status"])
    return "evaluating" if (full is not None or lc is not None) else "unstarted"


def _read_dict(path: Path) -> dict[str, Any]:
    data = _read_json_opt(path)
    return data if data is not None else {}


def _collect_one_cell(runs_dir: Path, idx: int) -> dict[str, Any]:
    seed, arm = FRESH_SEEDS[idx // 3], ARMS[idx % 3]
    d = runs_dir / f"{arm}_s{seed}"
    rec, env, slurm = _read_dict(d / "receipt.json"), _read_dict(d / "env.json"), _read_dict(d / "slurm.json")
    full = _read_json_opt(d / "eval" / "full_100" / "summary.json")
    benches = _extract_bench_block(full)
    lc, lc_wall = _extract_lc_block(d)
    done_txt = (d / "CELL_DONE").read_text(encoding="utf-8").strip() if (d / "CELL_DONE").exists() else None
    starts = slurm.get("starts", [])
    job_id = starts[-1].get("slurm_job_id") if starts else None
    status = _resolve_cell_status(done_txt, rec, benches, lc, full)
    replay = rec.get("replay", {}) or {}
    eval_wall = (float(full.get("wall_s", 0.0)) + lc_wall) if (full is not None and lc is not None) else None
    return {
        "array_index": idx, "arm": arm, "seed": seed, "name": f"{arm}_s{seed}", "status": status,
        "cell_done": done_txt, "slurm_job_id": job_id, "sacct_elapsed": _query_sacct_elapsed(job_id),
        "gpu_sku_requested": env.get("gpu_sku_requested"), "gpu_sku_match": env.get("gpu_sku_match"),
        "code_commit": env.get("code_commit"), "device": rec.get("device"), "protocol": rec.get("protocol"),
        "config_sha256": rec.get("config_sha256"), "schedule_sha256": replay.get("schedule_sha256"),
        "replay_order": replay.get("order"), "actions": rec.get("actions"), "work_total": rec.get("work_total"),
        "wall_s_train": rec.get("wall_s"), "wall_s_eval": eval_wall, "exposure": rec.get("exposure"),
        "benches": benches, "lc": lc,
    }


def _check_no_historical_dirs(runs_dir: Path) -> None:
    if not runs_dir.exists():
        return
    hist_suffixes = tuple(f"_s{s}" for s in HIST_SEEDS)
    bad = [p.name for p in sorted(runs_dir.iterdir()) if p.is_dir() and p.name.endswith(hist_suffixes)]
    if bad:
        raise SystemExit(f"REFUSED: historical seed directory present under Exp 08 runs: {bad}")


def collect_runs(runs_dir: Path, out_metrics: Path) -> dict[str, Any]:
    """Build complete-denominator collect/cell_metrics.json (9 fresh cells) using Python stdlib only."""
    _check_no_historical_dirs(runs_dir)
    cells = [_collect_one_cell(runs_dir, idx) for idx in range(9)]
    always_keys = {"complete", "failed", "interrupted", "unstarted"}
    counts: dict[str, int] = {}
    for st in ("complete", "failed", "interrupted", "running", "evaluating", "unstarted"):
        c = sum(row["status"] == st for row in cells)
        if c > 0 or st in always_keys:
            counts[st] = c
    payload = {"planned_cells": 9, "status_counts": counts, "cells": cells}
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _flatten_summary_cell(cell: dict[str, Any], is_base: bool = False) -> dict[str, Any]:
    full, lc = cell["full"], cell["lc"]
    cks = ("000",) if is_base else LCS
    lc_g = [float(lc[ck]["lc_gsm8k"]["acc"]) for ck in cks]
    return {
        "status": "complete",
        "gsm8k": float(full["gsm8k"]["acc"]),
        "math500": float(full["math500"]["acc"]),
        "mmlu": float(full["mmlu"]["acc"]),
        "arc_easy": float(full["arc_easy"]["acc"]),
        "wikitext_nll": float(full["wikitext"]["nll_per_token"]),
        "pref": float(full["pref"]["acc"]),
        "lc_gsm8k": lc_g,
        "lc_gsm8k_auc": None if is_base else trapezoid_auc(lc_g),
        "work_total": (cell.get("receipt") or {}).get("work_total"),
        "trunc_gsm8k": int(full["gsm8k"].get("truncated", 0)),
    }


def load_historical_baselines(exp03_04_path: Path, exp07_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load and SHA-verify sealed Exp 03 (n=6), Exp 04 (1101-1103), and Exp 07 joint_prefix_rl_tail (1101-1103)."""
    raw03 = exp03_04_path.read_bytes()
    if sha256_bytes(raw03) != EXPECTED_EXP03_04_SHA256:
        raise ValueError(f"Exp 03/04 summary sha256 mismatch: {sha256_bytes(raw03)}")
    raw07 = exp07_path.read_bytes()
    if sha256_bytes(raw07) != EXPECTED_EXP07_SHA256:
        raise ValueError(f"Exp 07 metrics sha256 mismatch: {sha256_bytes(raw07)}")
    d03 = json.loads(raw03)
    d07 = json.loads(raw07)
    base = _flatten_summary_cell(d03["exp03"]["base"], is_base=True)
    exp03_cells = {k: _flatten_summary_cell(v) for k, v in d03["exp03"].items() if k != "base"}
    hist_cells = {k: _flatten_summary_cell(v) for k, v in d03["exp04"].items()}
    for c in d07["cells"]:
        if c["arm"] == "joint_prefix_rl_tail":
            seed = int(c["seed"])
            b = c["benches"]
            curve = [float(c["lc"][ck]["lc_gsm8k"]) for ck in LCS]
            hist_cells[f"joint_prefix_rl_tail_s{seed}"] = {
                "status": "complete", "arm": "joint_prefix_rl_tail", "seed": seed,
                "gsm8k": float(b["gsm8k"]["acc"]), "math500": float(b["math500"]["acc"]),
                "mmlu": float(b["mmlu"]["acc"]), "arc_easy": float(b["arc_easy"]["acc"]),
                "wikitext_nll": float(b["wikitext"]["nll_per_token"]), "pref": float(b["pref"]["acc"]),
                "lc_gsm8k": curve, "lc_gsm8k_auc": trapezoid_auc(curve),
                "work_total": c["work_total"], "trunc_gsm8k": int(b["gsm8k"]["truncated"]),
            }
    return base, exp03_cells, hist_cells


def _check_cell_pins(c: dict[str, Any], key: str, spec: dict[str, str]) -> None:
    expected = (
        ("config_sha256", c.get("config_sha256"), spec["config_sha256"]),
        ("schedule_sha256", c.get("schedule_sha256"), spec["schedule_sha256"]),
        ("replay_order", c.get("replay_order"), spec["order"]),
        ("code_commit", c.get("code_commit"), EXPECTED_CODE_COMMIT),
        ("gpu_sku_requested", c.get("gpu_sku_requested"), "H100_SXM5"),
        ("gpu_sku_match", c.get("gpu_sku_match"), True),
        ("actions", c.get("actions"), 1279),
    )
    for field, got, want in expected:
        if got != want:
            raise ValueError(f"{key}: {field} mismatch {got!r} != {want!r}")
    if not c.get("cell_done"):
        raise ValueError(f"{key}: missing CELL_DONE")


def _check_cell_denoms(c: dict[str, Any], key: str) -> None:
    b = c["benches"]
    for bname, exp_n in FULL_DENOMS.items():
        if int(b[bname]["n"]) != exp_n or not b[bname].get("complete", True):
            raise ValueError(f"{key}: bench {bname} incomplete or n={b[bname]['n']} != {exp_n}")
    for ck in LCS:
        if int(c["lc"][ck]["n_gsm"]) != 256 or int(c["lc"][ck]["n_mmlu"]) != 512:
            raise ValueError(f"{key}: lc_{ck} denominator mismatch")


def _validate_complete_exp08_cell(c: dict[str, Any], key: str) -> dict[str, Any]:
    arm, seed = c["arm"], int(c["seed"])
    _check_cell_pins(c, key, PINNED_ARM_SPECS[arm])
    _check_cell_denoms(c, key)
    b = c["benches"]
    curve = [float(c["lc"][ck]["lc_gsm8k"]) for ck in LCS]
    return {
        "status": "complete", "arm": arm, "seed": seed, "name": key,
        "gsm8k": float(b["gsm8k"]["acc"]), "math500": float(b["math500"]["acc"]),
        "mmlu": float(b["mmlu"]["acc"]), "arc_easy": float(b["arc_easy"]["acc"]),
        "wikitext_nll": float(b["wikitext"]["nll_per_token"]), "pref": float(b["pref"]["acc"]),
        "lc_gsm8k": curve, "lc_gsm8k_auc": trapezoid_auc(curve),
        "work_total": c.get("work_total"), "wall_s_train": c.get("wall_s_train"),
        "wall_s_eval": c.get("wall_s_eval"), "sacct_elapsed": c.get("sacct_elapsed"),
        "slurm_job_id": c.get("slurm_job_id"), "trunc_gsm8k": int(b["gsm8k"]["truncated"]),
    }


def _parse_one_exp08_row(c: dict[str, Any]) -> tuple[tuple[str, int], str, dict[str, Any]]:
    arm, seed = str(c["arm"]), int(c["seed"])
    if (seed not in FRESH_SEEDS) or (arm not in PINNED_ARM_SPECS):
        raise ValueError(f"Forbidden Exp 08 cell ({arm}, {seed}); only fresh seeds 1104..1106 allowed")
    key = f"{arm}_s{seed}"
    if c.get("status") == "complete":
        return (arm, seed), key, _validate_complete_exp08_cell(c, key)
    st = str(c.get("status") if c.get("status") else "unstarted")
    return (arm, seed), key, {"status": st, "arm": arm, "seed": seed, "name": key,
                              "slurm_job_id": c.get("slurm_job_id"), "sacct_elapsed": c.get("sacct_elapsed")}


EXPECTED_PAIRS = frozenset((arm, seed) for seed in FRESH_SEEDS for arm in ARMS)


def load_exp08_cells(exp08_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load and fail-closed validate all 9 prospective Exp 08 cells without shrinking denominators."""
    raw = json.loads(exp08_path.read_text(encoding="utf-8"))
    rows = raw.get("cells")
    if not isinstance(rows, list) or len(rows) != 9:
        raise ValueError("Exp 08 denominator must be a 9-element cells list")
    parsed = [_parse_one_exp08_row(c) for c in rows]
    if {pair for pair, _, _ in parsed} != EXPECTED_PAIRS:
        raise ValueError("Exp 08 cell manifest mismatch against fresh 3x3 matrix")
    cells = {key: val for _, key, val in parsed}
    counts = {st: sum(v["status"] == st for v in cells.values())
              for st in ("complete", "failed", "interrupted", "running", "evaluating", "unstarted")}
    return cells, {"planned_cells": 9, "status_counts": counts, "all_9_complete": counts["complete"] == 9}


def _interval_fields(vals: list[float]) -> dict[str, Any]:
    if len(vals) >= 2:
        return t_interval(vals)
    if len(vals) == 1:
        return {"n": 1, "df": 0, "mean": vals[0], "sd": None, "se": None, "ci_lo": None, "ci_hi": None}
    return {"n": 0, "df": None, "mean": None, "sd": None, "se": None, "ci_lo": None, "ci_hi": None}


def _arm_metric_record(all_cells: dict[str, dict[str, Any]], arm: str, seeds: tuple[int, ...],
                       complete_seeds: list[int], metric: str) -> dict[str, Any]:
    planned = len(seeds)
    vals = [float(all_cells[f"{arm}_s{s}"][metric]) for s in complete_seeds]
    per_s = {str(s): (all_cells[f"{arm}_s{s}"].get(metric) if s in complete_seeds else None) for s in seeds}
    rec: dict[str, Any] = {"n_planned": planned, "n_complete": len(vals), "p_val": "n/a", "per_seed": per_s, **_interval_fields(vals)}
    if len(vals) < planned and METRIC_SPEC[metric][4]:
        miss = planned - len(vals)
        rec["worst_case_mean_bounds"] = [sum(vals) / planned, (sum(vals) + 1.0 * miss) / planned]
    return rec


def _summarize_arm_cohort(all_cells: dict[str, dict[str, Any]], arm: str, seeds: tuple[int, ...]) -> dict[str, Any]:
    planned = len(seeds)
    complete_seeds = [s for s in seeds if all_cells[f"{arm}_s{s}"]["status"] == "complete"]
    metrics = {m: _arm_metric_record(all_cells, arm, seeds, complete_seeds, m) for m in REPORT_METRICS}
    out: dict[str, Any] = {"n_planned": planned, "n_complete": len(complete_seeds), "complete": len(complete_seeds) == planned, "metrics": metrics}
    if complete_seeds:
        out["lc_gsm8k_curve_mean"] = [mean([all_cells[f"{arm}_s{s}"]["lc_gsm8k"][i] for s in complete_seeds]) for i in range(5)]
        out["lc_gsm8k_curve_sd"] = [sample_sd([all_cells[f"{arm}_s{s}"]["lc_gsm8k"][i] for s in complete_seeds]) for i in range(5)]
    return out


def _diff_record(diffs: list[float], per_seed: dict[str, float | None], planned: int,
                 order_lbl: str, metric: str, confirmatory_metric: str | None) -> dict[str, Any]:
    sf_p = exact_sign_flip_pvalue(diffs) if len(diffs) == 6 else None
    rec: dict[str, Any] = {
        "subtraction_order": order_lbl, "n_planned": planned, "n_complete": len(diffs), "per_seed": per_seed,
        "n_pos": sum(1 for d in diffs if d > 0.0), "n_neg": sum(1 for d in diffs if d < 0.0),
        **_interval_fields(diffs), "exact_sign_flip_p": sf_p,
        "p_val": (sf_p if (sf_p is not None and metric == confirmatory_metric) else "n/a"),
    }
    if len(diffs) < planned and METRIC_SPEC[metric][4]:
        miss = planned - len(diffs)
        rec["worst_case_mean_bounds"] = [(sum(diffs) - 1.0 * miss) / planned, (sum(diffs) + 1.0 * miss) / planned]
    return rec


def _paired_contrast(lhs_cells: dict[str, dict[str, Any]], rhs_cells: dict[str, dict[str, Any]],
                     lhs: str, rhs: str, seeds: tuple[int, ...], confirmatory_metric: str | None = None) -> dict[str, Any]:
    planned = len(seeds)
    valid = [s for s in seeds if lhs_cells[f"{lhs}_s{s}"]["status"] == "complete" and rhs_cells[f"{rhs}_s{s}"]["status"] == "complete"]
    out: dict[str, Any] = {"n_planned": planned, "n_complete": len(valid), "complete": len(valid) == planned, "metrics": {}}
    for m in REPORT_METRICS:
        diffs = [float(lhs_cells[f"{lhs}_s{s}"][m]) - float(rhs_cells[f"{rhs}_s{s}"][m]) for s in valid]
        per_s = {str(s): (float(lhs_cells[f"{lhs}_s{s}"][m]) - float(rhs_cells[f"{rhs}_s{s}"][m]) if s in valid else None) for s in seeds}
        out["metrics"][m] = _diff_record(diffs, per_s, planned, f"{lhs} minus {rhs}", m, confirmatory_metric)
    return out


def _vs_base_contrast(all_cells: dict[str, dict[str, Any]], arm: str, seeds: tuple[int, ...], base: dict[str, Any]) -> dict[str, Any]:
    planned = len(seeds)
    valid = [s for s in seeds if all_cells[f"{arm}_s{s}"]["status"] == "complete"]
    out: dict[str, Any] = {"n_planned": planned, "n_complete": len(valid), "complete": len(valid) == planned, "metrics": {}}
    for m in BASE_METRICS:
        diffs = [float(all_cells[f"{arm}_s{s}"][m]) - float(base[m]) for s in valid]
        per_s = {str(s): (float(all_cells[f"{arm}_s{s}"][m]) - float(base[m]) if s in valid else None) for s in seeds}
        out["metrics"][m] = _diff_record(diffs, per_s, planned, f"{arm} minus untouched_base", m, None)
    return out


def _h8_verdict_label(fresh_pass: bool, pooled_pass: bool, pg: dict[str, Any]) -> str:
    if fresh_pass and pooled_pass:
        return "CONFIRMED"
    if pg["n_pos"] == 6 and pg["ci_lo"] > 0.0 and pg["exact_sign_flip_p"] <= 0.05:
        return "POOLED_ONLY_ATTENUATED"
    return "FAILED_TO_REPLICATE"


def _eval_h8_primary(fresh_c: dict[str, Any], pooled_c: dict[str, Any]) -> dict[str, Any]:
    fg, pg = fresh_c["metrics"]["gsm8k"], pooled_c["metrics"]["gsm8k"]
    if not (fresh_c["complete"] and pooled_c["complete"]):
        return {"verdict": "INCOMPLETE", "fresh_pass": False, "pooled_pass": False,
                "fresh_n_complete": fg["n_complete"], "pooled_n_complete": pg["n_complete"]}
    fresh_pass = bool(fg["n_pos"] == 3 and fg["mean"] >= 0.05 and fg["ci_lo"] > 0.0)
    pooled_pass = bool(pg["n_pos"] == 6 and pg["mean"] >= 0.05 and pg["ci_lo"] >= 0.02)
    pooled_pass = pooled_pass and bool(pg["exact_sign_flip_p"] <= 0.05)
    return {
        "verdict": _h8_verdict_label(fresh_pass, pooled_pass, pg), "fresh_pass": fresh_pass, "pooled_pass": pooled_pass,
        "fresh_mean_pp": fg["mean"] * 100.0, "fresh_ci_pp": [fg["ci_lo"] * 100.0, fg["ci_hi"] * 100.0],
        "pooled_mean_pp": pg["mean"] * 100.0, "pooled_ci_pp": [pg["ci_lo"] * 100.0, pg["ci_hi"] * 100.0],
        "pooled_sign_flip_p": pg["exact_sign_flip_p"], "pooled_n_pos": pg["n_pos"],
    }


def _classify_retention(st: dict[str, Any], tol: float, pass_lbl: str, mid_lbl: str) -> str:
    if st["n_complete"] < st["n_planned"]:
        return "INCOMPLETE"
    if st["ci_lo"] >= tol:
        return pass_lbl
    if st["ci_hi"] < 0.0 and st["mean"] <= tol and st["n_neg"] == 6:
        return "FORGETTING_CONFIRMED"
    return mid_lbl


def _rl_tail_dominant(jp_int: dict[str, Any]) -> str | None:
    if not jp_int["complete"]:
        return "INCOMPLETE"
    g_gain = jp_int["metrics"]["gsm8k"]
    if g_gain["mean"] >= 0.05 and g_gain["ci_lo"] > 0.0 and g_gain["n_pos"] == 6:
        return "RL_TAIL_DOMINANT_BUT_WIDE"
    return None


def _eval_s81_verdict(g_ni: dict[str, Any], jp_int: dict[str, Any]) -> str:
    if g_ni["ci_lo"] >= -0.02 and g_ni["mean"] >= -0.02:
        return "NON_INFERIOR_CONFIRMED"
    if g_ni["mean"] >= -0.025:
        dom = _rl_tail_dominant(jp_int)
        if dom is not None:
            return dom
    if g_ni["ci_hi"] < 0.0 and g_ni["mean"] < -0.02:
        return "INFERIOR_TO_STAGE_SORTED"
    return "INCONCLUSIVE"


def _eval_s8_1(fresh_pair: dict[str, Any], pooled_pair: dict[str, Any]) -> dict[str, Any]:
    f_pair = fresh_pair["joint_prefix_rl_tail_minus_stage_sorted"]
    f_ni = f_pair["metrics"]["gsm8k"]
    fresh_ok = bool(f_pair["complete"])
    fresh_ge_m2 = bool(f_ni["mean"] >= -0.02) if fresh_ok else None
    fresh_mean_pp = (f_ni["mean"] * 100.0) if fresh_ok else None
    jp_ss = pooled_pair["joint_prefix_rl_tail_minus_stage_sorted"]
    jp_int = pooled_pair["joint_prefix_rl_tail_minus_interleaved"]
    g_ni = jp_ss["metrics"]["gsm8k"]
    if not jp_ss["complete"]:
        return {"verdict": "INCOMPLETE", "n_complete": g_ni["n_complete"],
                "fresh_mean_ge_minus_2pp": fresh_ge_m2, "fresh_mean_pp": fresh_mean_pp}
    return {
        "verdict": _eval_s81_verdict(g_ni, jp_int),
        "mean_pp": g_ni["mean"] * 100.0,
        "ci_pp": [g_ni["ci_lo"] * 100.0, g_ni["ci_hi"] * 100.0],
        "fresh_mean_ge_minus_2pp": fresh_ge_m2,
        "fresh_mean_pp": fresh_mean_pp,
    }


def _diff_arc_forgetting(pair_obj: dict[str, Any]) -> tuple[float | None, bool | str]:
    if not pair_obj["complete"]:
        return None, "INCOMPLETE"
    st = pair_obj["metrics"]["arc_easy"]
    return st["ci_hi"] * 100.0, bool(st["ci_hi"] < 0.0 and st["n_neg"] == 6)


def _eval_s8_2(pooled_pair: dict[str, Any], pooled_base: dict[str, Any]) -> dict[str, Any]:
    arc_by_arm = {a: _classify_retention(pooled_base[a]["metrics"]["arc_easy"], -0.01, "RETENTION_PASS", "BORDERLINE_LOSS") for a in ARMS}
    ss_hi, ss_forg = _diff_arc_forgetting(pooled_pair["stage_sorted_minus_interleaved"])
    jp_hi, jp_forg = _diff_arc_forgetting(pooled_pair["joint_prefix_rl_tail_minus_stage_sorted"])
    return {
        "arc_vs_base": arc_by_arm,
        "ss_minus_int_ci_hi_pp": ss_hi,
        "ss_minus_int_forgetting_confirmed": ss_forg,
        "jp_minus_ss_ci_hi_pp": jp_hi,
        "jp_minus_ss_forgetting_confirmed": jp_forg,
    }


def _eval_s8_3(pooled_pair: dict[str, Any], pooled_base: dict[str, Any]) -> dict[str, Any]:
    math_by_arm = {a: _classify_retention(pooled_base[a]["metrics"]["math500"], -0.02, "RETENTION_WITHIN_2PP", "MODERATE_LOSS") for a in ARMS}
    ss_int = pooled_pair["stage_sorted_minus_interleaved"]
    if not ss_int["complete"]:
        return {"math500_vs_base": math_by_arm, "stage_minus_interleaved_pass": "INCOMPLETE", "stage_minus_interleaved_mean_pp": None}
    m_ord = ss_int["metrics"]["math500"]
    math_order_pass = bool(m_ord["mean"] >= 0.03 and m_ord["ci_lo"] > 0.0 and m_ord["n_pos"] == 6)
    return {
        "math500_vs_base": math_by_arm,
        "stage_minus_interleaved_pass": math_order_pass,
        "stage_minus_interleaved_mean_pp": m_ord["mean"] * 100.0,
    }


def _eval_secondary_gates(fresh_pair: dict[str, Any], pooled_pair: dict[str, Any], pooled_base: dict[str, Any]) -> dict[str, Any]:
    return {
        "S8_1": _eval_s8_1(fresh_pair, pooled_pair),
        "S8_2": _eval_s8_2(pooled_pair, pooled_base),
        "S8_3": _eval_s8_3(pooled_pair, pooled_base),
    }


def _fmt_incomplete_note(rec: dict[str, Any], scale: float, digits: int, signed: bool) -> str:
    if rec["n_complete"] >= rec["n_planned"]:
        return ""
    n_tag = f"n={rec['n_complete']}/{rec['n_planned']}"
    wc = rec.get("worst_case_mean_bounds")
    if wc is None:
        return f" ({n_tag})"
    fmt = f"+.{digits}f" if signed else f".{digits}f"
    return f" ({n_tag}; wc [{wc[0]*scale:{fmt}}, {wc[1]*scale:{fmt}}])"


def _fmt_pval_note(rec: dict[str, Any]) -> str:
    pval = rec.get("p_val")
    if pval not in (None, "n/a"):
        return f" (p-val={pval:.5f})"
    sf = rec.get("exact_sign_flip_p")
    if sf is not None:
        return f" (p-val=n/a, unadjusted sign-flip p={sf:.5f})"
    return ""


def _fmt_stat(rec: dict[str, Any], is_pct: bool) -> str:
    scale = 100.0 if is_pct else 1.0
    digits = 2 if is_pct else 4
    note = _fmt_incomplete_note(rec, scale, digits, signed=False)
    if rec.get("mean") is None:
        return f"INCOMPLETE{note}"
    m = rec["mean"] * scale
    if rec.get("ci_lo") is None:
        return f"{m:.{digits}f}{note}"
    lo, hi = rec["ci_lo"] * scale, rec["ci_hi"] * scale
    return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]{note}"


def _fmt_diff(rec: dict[str, Any], is_pct: bool) -> str:
    scale = 100.0 if is_pct else 1.0
    digits = 2 if is_pct else 4
    note = _fmt_incomplete_note(rec, scale, digits, signed=True)
    if rec.get("mean") is None:
        return f"INCOMPLETE{note}"
    m = rec["mean"] * scale
    if rec.get("ci_lo") is None:
        return f"{m:+.{digits}f}{note}"
    lo, hi = rec["ci_lo"] * scale, rec["ci_hi"] * scale
    return f"{m:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]{_fmt_pval_note(rec)}{note}"


COHORT_LABELS = (
    ("historical_n3", "Historical (`1101-1103`, `n=3`, `df=2`, `p-val=n/a`)"),
    ("fresh_n3", "Fresh Exp 08 (`1104-1106`, `n=3`, `df=2`, `p-val=n/a`)"),
    ("pooled_n6", "Pooled (`1101-1106`, `n=6`, `df=5`)"),
)
PAIR_LABELS = (
    ("stage_sorted_minus_interleaved", "`stage_sorted minus interleaved`"),
    ("joint_prefix_rl_tail_minus_stage_sorted", "`joint_prefix_rl_tail minus stage_sorted`"),
    ("joint_prefix_rl_tail_minus_interleaved", "`joint_prefix_rl_tail minus interleaved`"),
)


def _render_summary_section(res: dict[str, Any]) -> list[str]:
    b = res["base"]
    lines = [
        "## 1. Condition Summaries Across All 7 Metrics (Mean [95% Student t CI])",
        "",
        "| Cohort (seeds, df) | Schedule condition | GSM8K % (eval/gsm8k_test, n=1,319, higher better) | MATH-500 % (eval/math500, n=500, higher better) | MMLU % (eval/mmlu_test, n=14,042, higher better) | ARC-Easy % (eval/arc_easy_test, n=2,376, higher better) | WikiText NLL (pt/test, n=62, lower better) | Pref % (pref/test, n=1,985, higher better) | lc_gsm8k AUC % (eval/lc_gsm8k, n=256, higher better) |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| Untouched base (`ckpt_000`, `n=1`) | `untouched_base` | {b['gsm8k']*100:.2f} | {b['math500']*100:.2f} | "
        f"{b['mmlu']*100:.2f} | {b['arc_easy']*100:.2f} | {b['wikitext_nll']:.4f} | {b['pref']*100:.2f} | n/a |",
    ]
    for ckey, clabel in COHORT_LABELS:
        for arm in ARMS:
            ms = res["cohorts"][ckey]["arms"][arm]["metrics"]
            lines.append(f"| {clabel} | `{arm}` | " + " | ".join(_fmt_stat(ms[m], METRIC_SPEC[m][4]) for m in REPORT_METRICS) + " |")
    return lines


def _render_contrasts_section(res: dict[str, Any]) -> list[str]:
    lines = [
        "## 2. Paired Schedule Contrasts (95% Paired Student t CI; Only H8-primary Pooled GSM8K Claims Confirmatory p-val)",
        "",
        "| Cohort (seeds, df) | Contrast (explicit subtraction order) | GSM8K diff pp (n=1,319) | MATH-500 diff pp (n=500) | MMLU diff pp (n=14,042) | ARC-Easy diff pp (n=2,376) | WikiText NLL diff (n=62, neg=better) | Pref diff pp (n=1,985) | lc_gsm8k AUC diff pp (n=256) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for ckey, clabel in COHORT_LABELS:
        for pkey, plabel in PAIR_LABELS:
            ms = res["cohorts"][ckey]["pairwise"][pkey]["metrics"]
            row = [_fmt_diff(ms[m], METRIC_SPEC[m][4]) for m in REPORT_METRICS]
            lines.append(f"| {clabel} | {plabel} | " + " | ".join(row) + " |")
    lines += [
        "",
        "## 3. Pooled `n = 6` (`1101-1106`, `df = 5`) Contrasts Minus Untouched Base (`ckpt_000`)",
        "",
        "| Contrast (explicit subtraction order) | GSM8K diff pp (n=1,319) | MATH-500 diff pp (n=500) | MMLU diff pp (n=14,042) | ARC-Easy diff pp (n=2,376) | WikiText NLL diff (n=62) | Pref diff pp (n=1,985) |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm in ARMS:
        ms = res["cohorts"]["pooled_n6"]["vs_base"][arm]["metrics"]
        lines.append(f"| `{arm} minus untouched_base` | " + " | ".join(_fmt_diff(ms[m], METRIC_SPEC[m][4]) for m in BASE_METRICS) + " |")
    return lines


def _render_exp03_section(res: dict[str, Any]) -> list[str]:
    lines = [
        "## 4. Pooled `n = 6` (`1101-1106`, `df = 5`) Paired Contrasts vs Exp 03 Methods (`S8-4`, Descriptive)",
        "",
        "| Contrast (explicit subtraction order, seeds `1101-1106`, `df = 5`) | GSM8K diff pp (eval/gsm8k_test, n=1,319) | MATH-500 diff pp (eval/math500, n=500) | MMLU diff pp (eval/mmlu_test, n=14,042) | ARC-Easy diff pp (eval/arc_easy_test, n=2,376) | WikiText NLL diff (pt/test, n=62, neg=better) | Pref diff pp (pref/test, n=1,985) | lc_gsm8k AUC diff pp (eval/lc_gsm8k, n=256) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    vs03 = res["contrasts_vs_exp03_pooled_n6"]
    for arm in ("stage_sorted", "joint_prefix_rl_tail"):
        for m03 in METHODS_03:
            ms = vs03[f"{arm}_minus_exp03_{m03}"]["metrics"]
            row = [_fmt_diff(ms[m], METRIC_SPEC[m][4]) for m in REPORT_METRICS]
            lines.append(f"| `{arm} minus exp03_{m03}` | " + " | ".join(row) + " |")
    return lines


def _render_tables_md(res: dict[str, Any]) -> str:
    sc = res["audit"]["status_counts"]
    header = [
        "# Exp 08 Pooled and Fresh-Seed Statistical Tables (12-01-2026)",
        "",
        f"- Prospective fresh Exp 08 denominator: `{sc['complete']}/9` complete "
        f"(failed: `{sc['failed']}`, interrupted: `{sc['interrupted']}`, unstarted: `{sc['unstarted']}`).",
        f"- Primary contrast (`H8-primary`, `stage_sorted minus interleaved` GSM8K pp): **{res['decisions']['H8_primary']['verdict']}**.",
        "",
    ]
    sections = _render_summary_section(res) + [""] + _render_contrasts_section(res) + [""] + _render_exp03_section(res)
    return "\n".join(header + sections) + "\n"


def _draw_endpoint_bar_panel(ax: Any, res: dict[str, Any], metric: str, ylabel: str, ylim: tuple[float, float]) -> None:
    cohorts = [("historical_n3", "1101-1103 (n=3, df=2)", -0.24), ("fresh_n3", "1104-1106 (n=3, df=2)", 0.0), ("pooled_n6", "Pooled 1101-1106 (n=6, df=5)", 0.24)]
    for c_idx, (ckey, clbl, offset) in enumerate(cohorts):
        xs, ys, los, his = [], [], [], []
        for a_idx, arm in enumerate(ARMS):
            st = res["cohorts"][ckey]["arms"][arm]["metrics"][metric]
            if st.get("mean") is not None:
                xs.append(a_idx + offset)
                ys.append(st["mean"] * 100.0)
                los.append((st["mean"] - (st["ci_lo"] if st.get("ci_lo") is not None else st["mean"])) * 100.0)
                his.append(((st["ci_hi"] if st.get("ci_hi") is not None else st["mean"]) - st["mean"]) * 100.0)
        if xs:
            ax.bar(xs, ys, width=0.22, yerr=[los, his], capsize=3, alpha=0.55 + 0.2 * c_idx, label=clbl, edgecolor="black", linewidth=0.5)
    ax.axhline(res["base"][metric] * 100.0, color=PLOT_COLORS["base"], linestyle="--", linewidth=1.1, label=f"Untouched base ({res['base'][metric]*100:.2f}%)")
    ax.set_xticks([0, 1, 2], list(ARMS), fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.set_xlabel("Schedule condition (matched 1,279 microbatches; subtraction order: stage_sorted minus interleaved)", fontsize=8)
    ax.set_ylim(*ylim)
    ax.grid(True, linestyle=":", alpha=0.65)
    ax.legend(fontsize=7.5, loc="best")


def _draw_frontier_panel(ax_tr: Any, res: dict[str, Any], exp03_summary: dict[str, Any]) -> None:
    ax_tr.axvline(res["base"]["arc_easy"] * 100.0, color=PLOT_COLORS["base"], linestyle="--", linewidth=1.0, label="Untouched base")
    ax_tr.axhline(res["base"]["gsm8k"] * 100.0, color=PLOT_COLORS["base"], linestyle="--", linewidth=1.0)
    for arm in ARMS:
        g = res["cohorts"]["pooled_n6"]["arms"][arm]["metrics"]["gsm8k"]
        a = res["cohorts"]["pooled_n6"]["arms"][arm]["metrics"]["arc_easy"]
        if g.get("mean") is not None and a.get("mean") is not None:
            xerr = (a["ci_hi"] - a["mean"]) * 100.0 if a.get("ci_hi") is not None else 0.0
            yerr = (g["ci_hi"] - g["mean"]) * 100.0 if g.get("ci_hi") is not None else 0.0
            ax_tr.errorbar(a["mean"] * 100.0, g["mean"] * 100.0, xerr=xerr, yerr=yerr, fmt="o", markersize=8, capsize=4, color=PLOT_COLORS[arm], label=f"{arm} (pooled n=6)")
    for m03 in ("replay", "aioli", "jr1"):
        g, a = exp03_summary[m03]["metrics"]["gsm8k"], exp03_summary[m03]["metrics"]["arc_easy"]
        ax_tr.errorbar(a["mean"] * 100.0, g["mean"] * 100.0, xerr=(a["ci_hi"] - a["mean"]) * 100.0, yerr=(g["ci_hi"] - g["mean"]) * 100.0, fmt="s", markersize=6, capsize=3, alpha=0.75, label=f"Exp03 {m03} (n=6)")
    ax_tr.set_xlabel("ARC-Easy Test Accuracy (%, eval/arc_easy_test, n=2,376, n=6, df=5; subtraction: condition minus untouched_base)", fontsize=8)
    ax_tr.set_ylabel("GSM8K Test Accuracy (%, eval/gsm8k_test, n=1,319, n=6, df=5; subtraction: condition minus untouched_base)", fontsize=8)
    ax_tr.set_title("Reasoning vs Retention Frontier (95% Student t CI)", fontsize=9.5)
    ax_tr.grid(True, linestyle=":", alpha=0.65)
    ax_tr.legend(fontsize=7.5, loc="best")


def _plot_pooled_endpoints(res: dict[str, Any], exp03_summary: dict[str, Any], out_path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=240)
    _draw_endpoint_bar_panel(axes[0, 0], res, "gsm8k", "GSM8K Test Accuracy (%, eval/gsm8k_test, n=1,319, higher is better)", (55, 80))
    _draw_endpoint_bar_panel(axes[0, 1], res, "math500", "MATH-500 Test Accuracy (%, eval/math500, n=500, higher is better)", (28, 52))
    _draw_endpoint_bar_panel(axes[1, 0], res, "arc_easy", "ARC-Easy Test Accuracy (%, eval/arc_easy_test, n=2,376, higher is better)", (56, 78))
    _draw_frontier_panel(axes[1, 1], res, exp03_summary)
    fig.suptitle("Exp 08 Confirmatory Replication: Historical (1101-1103), Fresh (1104-1106), and Pooled (n=6) Endpoints", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    return out_path


def _scatter_seed_dots(ax: Any, x_pos: float, per_seed: dict[str, float | None]) -> None:
    for s_str, d_val in per_seed.items():
        if d_val is not None:
            mk = "o" if int(s_str) in HIST_SEEDS else "^"
            ax.scatter(x_pos, d_val * 100.0, color="black", marker=mk, s=18, zorder=4, alpha=0.75)


def _ci_err_pair(st: dict[str, Any]) -> tuple[float, float]:
    m = st["mean"]
    lo = (m - st["ci_lo"]) * 100.0 if st.get("ci_lo") is not None else 0.0
    hi = (st["ci_hi"] - m) * 100.0 if st.get("ci_hi") is not None else 0.0
    return lo, hi


def _draw_grouped_diffs(ax: Any, groups: dict[str, Any], keys: list[str], benches: list[tuple[str, str, float, str]], scatter_seeds: bool) -> None:
    for b_key, b_lbl, off, col in benches:
        xs, ms, los, his = [], [], [], []
        for idx, k in enumerate(keys):
            st = groups[k]["metrics"][b_key]
            if st.get("mean") is not None:
                xs.append(idx + off)
                ms.append(st["mean"] * 100.0)
                lo, hi = _ci_err_pair(st)
                los.append(lo)
                his.append(hi)
                if scatter_seeds:
                    _scatter_seed_dots(ax, idx + off, st["per_seed"])
        if xs:
            ax.bar(xs, ms, width=0.22, yerr=[los, his], capsize=3, color=col, alpha=0.8, label=b_lbl, edgecolor="black", linewidth=0.5)


def _seed_span_label(counts: list[int], planned: int = 6) -> str:
    lo, hi = min(counts), max(counts)
    if lo == hi == planned:
        return f"n={planned}/{planned} seeds, df={planned - 1}"
    if lo == hi:
        return f"n={lo}/{planned} seeds"
    return f"n={lo}-{hi}/{planned} seeds"


def _plot_paired_contrasts(res: dict[str, Any], out_path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=240)
    pkeys = ["stage_sorted_minus_interleaved", "joint_prefix_rl_tail_minus_stage_sorted", "joint_prefix_rl_tail_minus_interleaved"]
    plbls = ["stage_sorted\nminus interleaved", "joint_prefix_rl_tail\nminus stage_sorted", "joint_prefix_rl_tail\nminus interleaved"]
    benches = [("gsm8k", "GSM8K (eval/gsm8k_test, n=1,319)", -0.25, "#1d4ed8"),
               ("math500", "MATH-500 (eval/math500, n=500)", 0.0, "#7c3aed"),
               ("arc_easy", "ARC-Easy (eval/arc_easy_test, n=2,376)", 0.25, "#059669")]
    splits_lbl = "eval/gsm8k_test n=1,319, eval/math500 n=500, eval/arc_easy_test n=2,376"
    pw, vb = res["cohorts"]["pooled_n6"]["pairwise"], res["cohorts"]["pooled_n6"]["vs_base"]
    _draw_grouped_diffs(ax1, pw, pkeys, benches, scatter_seeds=True)
    ax1.axhline(0.0, color="black", linewidth=0.9)
    ax1.axhline(-2.0, color="#dc2626", linestyle=":", linewidth=0.9, label="-2.0 pp non-inferiority margin")
    ax1.set_xticks([0, 1, 2], plbls, fontsize=8.5)
    ax1.set_xlabel("Paired contrast (LHS minus RHS, e.g. stage_sorted minus interleaved; circles=1101-1103, triangles=1104-1106)", fontsize=8)
    ax1.set_ylabel(f"Paired Accuracy Diff (pp; {splits_lbl}; 95% paired t CI, {_seed_span_label([pw[k]['n_complete'] for k in pkeys])})", fontsize=7.2)
    ax1.set_title("Pairwise Schedule Contrasts (LHS minus RHS)", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.65)
    ax1.legend(fontsize=7.5, loc="best")
    _draw_grouped_diffs(ax2, vb, list(ARMS), benches, scatter_seeds=False)
    ax2.axhline(0.0, color="black", linewidth=0.9)
    ax2.axhline(-1.0, color="#dc2626", linestyle="--", linewidth=0.9, label="-1.0 pp ARC-Easy retention gate")
    ax2.set_xticks([0, 1, 2], [f"{a}\nminus base" for a in ARMS], fontsize=8.5)
    ax2.set_xlabel(f"Vs-base subtraction order: condition minus untouched_base ({_seed_span_label([vb[a]['n_complete'] for a in ARMS])})", fontsize=8)
    ax2.set_ylabel(f"Diff vs Untouched Base (pp; {splits_lbl}; 95% t CI, {_seed_span_label([vb[a]['n_complete'] for a in ARMS])})", fontsize=7.2)
    ax2.set_title("Gains and Forgetting Relative to Untouched Base", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.65)
    ax2.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    return out_path


def _plot_lc_curves(res: dict[str, Any], out_path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=240)
    xs = [0, 25, 50, 75, 100]
    arms_d = res["cohorts"]["pooled_n6"]["arms"]
    for arm in ARMS:
        st = arms_d[arm]
        if "lc_gsm8k_curve_mean" in st:
            ys = [v * 100.0 for v in st["lc_gsm8k_curve_mean"]]
            sds = [v * 100.0 for v in st["lc_gsm8k_curve_sd"]]
            ax.errorbar(xs, ys, yerr=sds, marker="o", capsize=3, linewidth=2.0, color=PLOT_COLORS[arm],
                        label=f"{arm} (n={st['n_complete']}/6 complete)")
    seed_lbl = _seed_span_label([arms_d[a]["n_complete"] for a in ARMS])
    ax.axvline(68.6, color="#6b7280", linestyle="--", linewidth=1.0, label="RL tail start (action 878/1,279 = 68.6%)")
    ax.set_xticks(xs)
    ax.set_xlabel("Scheduled Actions Completed (%, 1,279 actions; eval/lc_gsm8k split, n=256 items)", fontsize=9)
    ax.set_ylabel(f"lc_gsm8k Accuracy (%, eval/lc_gsm8k, n=256, mean +/- sample SD, {seed_lbl}; subtraction: stage_sorted minus interleaved)", fontsize=8)
    ax.set_title("Exp 08 Pooled Action-Indexed lc_gsm8k Trajectory (Seeds 1101-1106)", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.65)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    return out_path


def _build_cohorts(all_cells: dict[str, dict[str, Any]], base: dict[str, Any]) -> dict[str, Any]:
    cohorts: dict[str, Any] = {}
    for cname, seeds in (("historical_n3", HIST_SEEDS), ("fresh_n3", FRESH_SEEDS), ("pooled_n6", POOLED_SEEDS)):
        conf_m = "gsm8k" if cname == "pooled_n6" else None
        cohorts[cname] = {
            "seeds": list(seeds),
            "arms": {arm: _summarize_arm_cohort(all_cells, arm, seeds) for arm in ARMS},
            "pairwise": {
                "stage_sorted_minus_interleaved": _paired_contrast(all_cells, all_cells, "stage_sorted", "interleaved", seeds, conf_m),
                "joint_prefix_rl_tail_minus_stage_sorted": _paired_contrast(all_cells, all_cells, "joint_prefix_rl_tail", "stage_sorted", seeds),
                "joint_prefix_rl_tail_minus_interleaved": _paired_contrast(all_cells, all_cells, "joint_prefix_rl_tail", "interleaved", seeds),
            },
            "vs_base": {arm: _vs_base_contrast(all_cells, arm, seeds, base) for arm in ARMS},
        }
    return cohorts


def run_analysis(exp08_metrics_path: Path, out_dir: Path,
                 exp03_04_path: Path | None = None, exp07_path: Path | None = None) -> dict[str, Any]:
    """Run fail-closed pooled n=6 and fresh n=3 Exp 08 statistical analysis, tables, and plots."""
    p03 = exp03_04_path or (EXP03 / "collect" / "cell_summaries_final.json")
    p07 = exp07_path or (EXP07 / "collect" / "cell_metrics.json")
    base, exp03_cells, hist_cells = load_historical_baselines(p03, p07)
    fresh_cells, audit = load_exp08_cells(exp08_metrics_path)
    all_cells = {**hist_cells, **fresh_cells}
    cohorts = _build_cohorts(all_cells, base)
    exp03_summary = {m: _summarize_arm_cohort(exp03_cells, m, POOLED_SEEDS) for m in METHODS_03}
    vs_exp03 = {f"{arm}_minus_exp03_{m}": _paired_contrast(all_cells, exp03_cells, arm, m, POOLED_SEEDS)
                for arm in ("stage_sorted", "joint_prefix_rl_tail") for m in METHODS_03}
    decisions = {
        "H8_primary": _eval_h8_primary(cohorts["fresh_n3"]["pairwise"]["stage_sorted_minus_interleaved"],
                                       cohorts["pooled_n6"]["pairwise"]["stage_sorted_minus_interleaved"]),
        **_eval_secondary_gates(cohorts["fresh_n3"]["pairwise"], cohorts["pooled_n6"]["pairwise"], cohorts["pooled_n6"]["vs_base"]),
    }
    res = {
        "audit": {**audit, "gpu_sku": "H100_SXM5", "trainer_code_commit": EXPECTED_CODE_COMMIT,
                  "exp03_04_collect_sha256": EXPECTED_EXP03_04_SHA256, "exp07_collect_sha256": EXPECTED_EXP07_SHA256,
                  "exp08_metrics_sha256": sha256_bytes(exp08_metrics_path.read_bytes()), "pinned_arm_specs": PINNED_ARM_SPECS},
        "base": base, "cohorts": cohorts, "contrasts_vs_exp03_pooled_n6": vs_exp03,
        "decisions": decisions, "fresh_cells": fresh_cells, "historical_cells": hist_cells,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis_final.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "tables.md").write_text(_render_tables_md(res), encoding="utf-8")
    _plot_pooled_endpoints(res, exp03_summary, out_dir / "exp08_pooled_endpoints.png")
    _plot_paired_contrasts(res, out_dir / "exp08_paired_contrasts.png")
    _plot_lc_curves(res, out_dir / "exp08_lc_gsm8k.png")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Collect or analyze Exp 08 confirmatory replication")
    ap.add_argument("--collect-runs", type=Path, default=None, help="Summarize Sherlock runs/ directory into cell_metrics.json")
    ap.add_argument("--out-metrics", type=Path, default=DEFAULT_COLLECT, help="Output path for --collect-runs")
    ap.add_argument("--exp08-metrics", type=Path, default=DEFAULT_COLLECT, help="Input cell_metrics.json for analysis")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output analysis directory")
    a = ap.parse_args(argv)
    if a.collect_runs is not None:
        payload = collect_runs(a.collect_runs, a.out_metrics)
        print(json.dumps({"planned_cells": payload["planned_cells"], "status_counts": payload["status_counts"]}, sort_keys=True))
        return 0
    res = run_analysis(a.exp08_metrics, a.out_dir)
    print(json.dumps({"audit": res["audit"], "decisions": res["decisions"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
