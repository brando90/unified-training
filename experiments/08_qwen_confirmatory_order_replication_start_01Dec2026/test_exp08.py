"""Deterministic CPU unit checks for Exp 08 schedules, configs, SLURM scripts, and pooled n=6 analysis."""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import math
import os
import platform
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

EXP08 = Path(__file__).resolve().parent
REPO = EXP08.parents[1]
EXP03_EXPT = REPO / "experiments/03_qwen_joint_reasoning_retention/expt_v1"
EXP07_DIR = REPO / "experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026"
LEAK_RE = re.compile(r"/(?:lfs|dfs|Users|home)/|(?<!\\)\.(?:gemini|claude)/")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = _load_module("exp08_analyze", EXP08 / "analyze_exp08.py")
B = _load_module("exp08_build_schedules", EXP08 / "build_schedules.py")


def _synthetic_raw_schedule_text() -> tuple[str, list[dict]]:
    objs = (["pt"] * 352) + (["sft"] * 326) + (["dpo"] * 200) + (["rl"] * 401)
    rows = [
        {"i": idx, "objective": obj, "ids": [f"{obj}_{idx}_0", f"{obj}_{idx}_1"], "purpose": "train", "progress": 0.0, "lr": 5e-6}
        for idx, obj in enumerate(objs)
    ]
    rows.sort(key=lambda r: ((r["i"] * 2654435761) % 9973, r["i"]))
    for pos, r in enumerate(rows):
        r["progress"] = round((pos + 1) / len(rows), 6)
    # Deliberately serialize in unsorted jr1.train insertion order to verify raw byte copy fidelity.
    raw_text = "".join(json.dumps(r, sort_keys=False) + "\n" for r in rows)
    return raw_text, rows


def _synthetic_complete_cell(arm: str, seed: int, gsm8k: float, math500: float = 0.42, arc_easy: float = 0.67) -> dict:
    spec = A.PINNED_ARM_SPECS[arm]
    return {
        "array_index": (seed - 1104) * 3 + A.ARMS.index(arm),
        "arm": arm,
        "seed": seed,
        "name": f"{arm}_s{seed}",
        "status": "complete",
        "cell_done": "2026-12-01T20:00:00-08:00",
        "slurm_job_id": f"5500000{seed - 1104}",
        "sacct_elapsed": "01:18:00",
        "gpu_sku_requested": "H100_SXM5",
        "gpu_sku_match": True,
        "code_commit": A.EXPECTED_CODE_COMMIT,
        "device": "NVIDIA H100 80GB HBM3",
        "protocol": "frozen",
        "config_sha256": spec["config_sha256"],
        "schedule_sha256": spec["schedule_sha256"],
        "replay_order": spec["order"],
        "actions": 1279,
        "work_total": 27500000,
        "wall_s_train": 2700.0,
        "wall_s_eval": 1950.0,
        "benches": {
            "gsm8k": {"n": 1319, "complete": True, "acc": gsm8k, "correct": int(round(gsm8k * 1319)), "truncated": 2},
            "math500": {"n": 500, "complete": True, "acc": math500, "correct": int(round(math500 * 500)), "truncated": 20},
            "mmlu": {"n": 14042, "complete": True, "acc": 0.6085, "correct": 8545, "truncated": 0},
            "arc_easy": {"n": 2376, "complete": True, "acc": arc_easy, "correct": int(round(arc_easy * 2376)), "truncated": 0},
            "wikitext": {"n": 62, "complete": True, "acc": None, "correct": None, "nll_per_token": 2.1050, "truncated": 0},
            "pref": {"n": 1985, "complete": True, "acc": 0.4811, "correct": 955, "truncated": 102},
        },
        "lc": {
            ck: {"lc_gsm8k": 0.62 + 0.03 * i, "lc_mmlu": 0.59, "n_gsm": 256, "n_mmlu": 512}
            for i, ck in enumerate(A.LCS)
        },
    }


def _build_synthetic_exp08_payload() -> dict:
    cells = []
    for seed_idx, seed in enumerate(A.FRESH_SEEDS):
        cells.append(_synthetic_complete_cell("interleaved", seed, 0.6300 + 0.002 * seed_idx, math500=0.360, arc_easy=0.690))
        cells.append(_synthetic_complete_cell("stage_sorted", seed, 0.7320 + 0.003 * seed_idx, math500=0.434, arc_easy=0.668))
        cells.append(_synthetic_complete_cell("joint_prefix_rl_tail", seed, 0.7240 + 0.002 * seed_idx, math500=0.414, arc_easy=0.620))
    return {"planned_cells": 9, "status_counts": {"complete": 9, "failed": 0, "interrupted": 0, "unstarted": 0}, "cells": cells}


def test_frozen_configs_hashes_and_equivalence():
    jr1_path = EXP08 / "configs" / "jr1.json"
    cos_path = EXP08 / "configs" / "exp07_cosine.json"
    assert B.sha256_file(jr1_path) == "00a61b20bf7dfb5659902f6b8033030c346233aedeeae4136da8549412298b05"
    assert B.sha256_file(cos_path) == "25f63f7c2f90983a4e32beac446914f17e4960f317810c7aaedb58cdf070fac3"

    jr1_cfg = json.loads(jr1_path.read_text(encoding="utf-8"))
    cos_cfg = json.loads(cos_path.read_text(encoding="utf-8"))
    assert {k: v for k, v in jr1_cfg.items() if k != "protocol"} == {k: v for k, v in cos_cfg.items() if k != "protocol"}
    assert jr1_cfg["optimizer"]["lr"] == 5e-6 and jr1_cfg["optimizer"]["schedule"] == "cosine"

    for cfg_p in (jr1_path, cos_path):
        res = subprocess.run(
            [sys.executable, "-m", "jr1.sherlock.tools", "check-frozen", "--config", str(cfg_p)],
            cwd=str(EXP03_EXPT), capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, res.stderr


def test_schedule_staging_preserves_raw_bytes_and_matches_exp07(tmp_path: Path):
    raw_text, orig = _synthetic_raw_schedule_text()
    src = tmp_path / "schedule_jr1_9001.jsonl"
    src.write_text(raw_text, encoding="utf-8")
    raw_sha = B.sha256_file(src)

    exp07_b = _load_module("exp07_build_schedules", EXP07_DIR / "build_schedules.py")
    exp07_out = tmp_path / "exp07_out"
    exp07_b.build_all(src, exp07_out, expected_sha256=None)
    exp07_jp = exp07_out / "schedule_joint_prefix_rl_tail.jsonl"

    out_dir = tmp_path / "exp08_schedules"
    manifest = B.stage_schedules(src, out_dir, expected_source_sha256=raw_sha,
                                 expected_jp_sha256=B.sha256_file(exp07_jp), existing_jp=exp07_jp)
    assert manifest["total_actions"] == 1279
    assert manifest["objective_counts"] == {"pt": 352, "sft": 326, "dpo": 200, "rl": 401}
    assert B.sha256_file(out_dir / "schedule_jr1_9001.jsonl") == raw_sha
    assert (out_dir / "schedule_joint_prefix_rl_tail.jsonl").read_bytes() == exp07_jp.read_bytes()

    jp_rows = B.read_jsonl(out_dir / "schedule_joint_prefix_rl_tail.jsonl")
    assert all(r["objective"] != "rl" for r in jp_rows[:878])
    assert all(r["objective"] == "rl" for r in jp_rows[878:])
    assert Counter((r["objective"], r["i"], tuple(r["ids"])) for r in jp_rows) == Counter((r["objective"], r["i"], tuple(r["ids"])) for r in orig)

    with pytest.raises(ValueError, match="sha256 mismatch"):
        B.stage_schedules(src, tmp_path / "bad_out", expected_source_sha256="0" * 64, expected_jp_sha256=None)


def test_cpu_tiny_replay_equivalence_across_three_arms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(EXP03_EXPT))
    from jr1 import train as T
    from jr1.tiny import write_synthetic_data

    data_dir = tmp_path / "data"
    write_synthetic_data(data_dir)
    tiny_cfg = T.load_config(str(EXP03_EXPT / "jr1/configs/tiny_cpu.json"))[0]
    tiny_cfg = T.deep_merge(tiny_cfg, {"data": {"root": str(data_dir)}, "optimizer": {"lr": 5e-6, "schedule": "cosine"}})
    splits = tiny_cfg["data"]["splits"]
    rows = [
        {"i": 0, "ids": [B.read_jsonl(data_dir / f"{splits['rl']}.jsonl")[0]["id"]], "objective": "rl", "progress": 0.25},
        {"i": 1, "ids": [B.read_jsonl(data_dir / f"{splits['sft']}.jsonl")[0]["id"]], "objective": "sft", "progress": 0.50},
        {"i": 2, "ids": [B.read_jsonl(data_dir / f"{splits['pt']}.jsonl")[0]["id"]], "objective": "pt", "progress": 0.75},
        {"i": 3, "ids": [B.read_jsonl(data_dir / f"{splits['dpo']}.jsonl")[0]["id"]], "objective": "dpo", "progress": 1.00},
    ]
    src = tmp_path / "src.jsonl"
    B.write_jsonl(src, rows)
    sched_dir = tmp_path / "schedules"
    B.stage_schedules(src, sched_dir, expected_source_sha256=None, expected_jp_sha256=None)

    runs = (
        ("interleaved", sched_dir / "schedule_jr1_9001.jsonl", "interleaved", ["rl", "sft", "pt", "dpo"], "replay_interleaved"),
        ("stage_sorted", sched_dir / "schedule_jr1_9001.jsonl", "stage_sorted", ["pt", "sft", "dpo", "rl"], "replay_stage_sorted"),
        ("joint_prefix_rl_tail", sched_dir / "schedule_joint_prefix_rl_tail.jsonl", "interleaved", ["sft", "pt", "dpo", "rl"], "replay_interleaved"),
    )
    for name, spath, order, exp_objs, exp_method in runs:
        out_cell = tmp_path / f"cell_{name}"
        tr = T.Trainer(tiny_cfg, out_cell, 1104, replay=spath, order=order)
        assert tr.device.type == "cpu"
        rec = tr.run()
        assert rec["status"] == "complete" and rec["method"] == exp_method and rec["actions"] == 4
        logged_objs = [r["objective"] for r in B.read_jsonl(out_cell / "log.jsonl") if r["action"] == "update"]
        assert logged_objs == exp_objs


def test_sbatch_and_shell_scripts_invariants():
    for script in ("cells08.sbatch", "submit_exp08.sh", "collect_exp08.sh"):
        res = subprocess.run(["bash", "-n", str(EXP08 / script)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{script}: {res.stderr}"

    sbatch_text = (EXP08 / "cells08.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH -C GPU_SKU:H100_SXM5" in sbatch_text
    assert "#SBATCH --mail-type=END,FAIL" in sbatch_text
    assert "#SBATCH --mail-user=brando.science@gmail.com" in sbatch_text
    assert 'GPU_SKU" = "H100_SXM5"' in sbatch_text
    assert "EXP08_FREEZE_COMMIT" in (EXP08 / "submit_exp08.sh").read_text(encoding="utf-8")
    collect_text = (EXP08 / "collect_exp08.sh").read_text(encoding="utf-8")
    assert "EXP08_FREEZE_COMMIT" in collect_text and "squeue_launch.txt" in collect_text

    mapped = {(1104 + i // 3, A.ARMS[i % 3]) for i in range(9)}
    assert mapped == {(s, a) for s in (1104, 1105, 1106) for a in A.ARMS}
    assert all(s >= 1104 for s, _ in mapped)

    bad_gpu = subprocess.run(
        ["bash", str(EXP08 / "submit_exp08.sh")],
        env={**os.environ, "GPU_SKU": "L40S"}, capture_output=True, text=True, check=False,
    )
    assert bad_gpu.returncode == 9 and "H100_SXM5" in bad_gpu.stderr


def test_collect_runs_and_confirmed_verdict(tmp_path: Path):
    col = A.collect_runs(tmp_path / "empty_runs", tmp_path / "empty_metrics.json")
    assert col["planned_cells"] == 9 and col["status_counts"]["unstarted"] == 9

    bad_runs = tmp_path / "bad_runs"
    (bad_runs / "stage_sorted_s1101").mkdir(parents=True)
    with pytest.raises(SystemExit):
        A.collect_runs(bad_runs, tmp_path / "never.json")

    ok_path = tmp_path / "ok_metrics.json"
    ok_path.write_text(json.dumps(_build_synthetic_exp08_payload()), encoding="utf-8")
    out_ok = tmp_path / "analysis_ok"
    res_ok = A.run_analysis(ok_path, out_ok)
    assert res_ok["decisions"]["H8_primary"]["verdict"] == "CONFIRMED"
    assert math.isclose(res_ok["decisions"]["H8_primary"]["pooled_sign_flip_p"], 2.0 / 64.0, abs_tol=1e-12)
    assert res_ok["cohorts"]["fresh_n3"]["pairwise"]["stage_sorted_minus_interleaved"]["metrics"]["gsm8k"]["df"] == 2
    assert res_ok["cohorts"]["pooled_n6"]["pairwise"]["stage_sorted_minus_interleaved"]["metrics"]["gsm8k"]["df"] == 5
    assert res_ok["decisions"]["S8_1"]["fresh_mean_ge_minus_2pp"] is True
    assert res_ok["decisions"]["S8_2"]["ss_minus_int_forgetting_confirmed"] is True
    assert res_ok["decisions"]["S8_2"]["jp_minus_ss_forgetting_confirmed"] is True
    assert res_ok["decisions"]["S8_3"]["math500_vs_base"]["interleaved"] == "FORGETTING_CONFIRMED"
    tables_txt = (out_ok / "tables.md").read_text(encoding="utf-8")
    assert "unadjusted sign-flip p=" in tables_txt and "stage_sorted minus exp03_replay" in tables_txt
    for fname in ("analysis_final.json", "tables.md", "exp08_pooled_endpoints.png", "exp08_paired_contrasts.png", "exp08_lc_gsm8k.png"):
        assert (out_ok / fname).exists() and (out_ok / fname).stat().st_size > 0


def test_failed_to_replicate_and_partial_gate_isolation(tmp_path: Path):
    base_payload = _build_synthetic_exp08_payload()
    rev_payload = copy.deepcopy(base_payload)
    for c in rev_payload["cells"]:
        if c["arm"] == "stage_sorted" and c["seed"] == 1105:
            c["benches"]["gsm8k"]["acc"] = 0.6100
    rev_path = tmp_path / "rev_metrics.json"
    rev_path.write_text(json.dumps(rev_payload), encoding="utf-8")
    res_rev = A.run_analysis(rev_path, tmp_path / "analysis_rev")
    assert res_rev["decisions"]["H8_primary"]["verdict"] == "FAILED_TO_REPLICATE"
    assert res_rev["decisions"]["H8_primary"]["pooled_sign_flip_p"] >= 4.0 / 64.0

    # Unstarted joint_prefix_rl_tail cell must not wipe out complete interleaved/stage_sorted gates.
    jp_inc = copy.deepcopy(base_payload)
    jp_inc["cells"][8] = {"arm": "joint_prefix_rl_tail", "seed": 1106, "status": "unstarted"}
    jp_path = tmp_path / "jp_inc.json"
    jp_path.write_text(json.dumps(jp_inc), encoding="utf-8")
    out_jp = tmp_path / "analysis_jp_inc"
    res_jp = A.run_analysis(jp_path, out_jp)
    assert res_jp["decisions"]["H8_primary"]["verdict"] == "CONFIRMED"
    assert res_jp["decisions"]["S8_1"]["verdict"] == "INCOMPLETE"
    assert res_jp["decisions"]["S8_2"]["ss_minus_int_forgetting_confirmed"] is True
    assert res_jp["decisions"]["S8_2"]["jp_minus_ss_forgetting_confirmed"] == "INCOMPLETE"
    assert res_jp["decisions"]["S8_3"]["stage_minus_interleaved_pass"] is True
    assert "wc [" in (out_jp / "tables.md").read_text(encoding="utf-8")


def test_incomplete_denominators_and_tamper_guards(tmp_path: Path):
    ok_payload = _build_synthetic_exp08_payload()
    inc_payload = copy.deepcopy(ok_payload)
    inc_payload["cells"][1] = {"arm": "stage_sorted", "seed": 1104, "status": "failed"}
    inc_payload["cells"][8] = {"arm": "joint_prefix_rl_tail", "seed": 1106, "status": "unstarted"}
    inc_path = tmp_path / "inc_metrics.json"
    inc_path.write_text(json.dumps(inc_payload), encoding="utf-8")
    res_inc = A.run_analysis(inc_path, tmp_path / "analysis_inc")
    assert res_inc["audit"]["planned_cells"] == 9
    assert res_inc["audit"]["status_counts"]["complete"] == 7
    assert res_inc["audit"]["status_counts"]["failed"] == 1
    assert res_inc["audit"]["status_counts"]["unstarted"] == 1
    assert res_inc["decisions"]["H8_primary"]["verdict"] == "INCOMPLETE"
    assert "worst_case_mean_bounds" in res_inc["cohorts"]["fresh_n3"]["arms"]["stage_sorted"]["metrics"]["gsm8k"]

    bad_payload = copy.deepcopy(ok_payload)
    bad_payload["cells"][0]["schedule_sha256"] = "f" * 64
    bad_path = tmp_path / "bad_sha.json"
    bad_path.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="schedule_sha256 mismatch"):
        A.run_analysis(bad_path, tmp_path / "analysis_bad")


def test_plot_grid_and_axis_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import matplotlib.pyplot as plt

    captured_axes: list[tuple[str, str, str, bool]] = []
    orig_savefig = plt.Figure.savefig

    def spy_savefig(fig, fname, *args, **kwargs):
        for ax in fig.axes:
            grid_on = any(gl.get_visible() for gl in ax.get_xgridlines() + ax.get_ygridlines())
            captured_axes.append((Path(fname).name, ax.get_xlabel(), ax.get_ylabel(), grid_on))
        return orig_savefig(fig, fname, *args, **kwargs)

    monkeypatch.setattr(plt.Figure, "savefig", spy_savefig)
    inc_payload = _build_synthetic_exp08_payload()
    inc_payload["cells"][8] = {"arm": "joint_prefix_rl_tail", "seed": 1106, "status": "unstarted"}
    inc_path = tmp_path / "inc_plot.json"
    inc_path.write_text(json.dumps(inc_payload), encoding="utf-8")
    A.run_analysis(inc_path, tmp_path / "plots_check")

    assert len(captured_axes) == 7
    for fig_name, xlabel, ylabel, grid_on in captured_axes:
        assert grid_on, f"{fig_name} subplot missing ax.grid(True)"
        assert "n=" in f"{xlabel} {ylabel}" and "minus" in f"{xlabel} {ylabel}"
        if fig_name == "exp08_paired_contrasts.png":
            assert "eval/gsm8k_test n=1,319" in ylabel and "eval/math500 n=500" in ylabel and "eval/arc_easy_test n=2,376" in ylabel
        if fig_name == "exp08_lc_gsm8k.png":
            assert "n=5-6/6 seeds" in ylabel


def _cyclomatic_complexity(node: ast.FunctionDef) -> int:
    branch_types = (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.With, ast.IfExp, ast.comprehension)
    score = 1
    for child in ast.walk(node):
        if isinstance(child, branch_types):
            score += 1
        elif isinstance(child, ast.BoolOp):
            score += len(child.values) - 1
    return score


def _runtime_leak_tokens() -> list[str]:
    toks: list[str] = []
    host = platform.node().split(".")[0].rstrip("0123456789")
    if len(host) >= 4 and "sherlock" not in host.lower():
        toks.append(host)
    ws = REPO.parent.name
    if REPO.parent != Path.home() and len(ws) >= 4 and ws not in ("users", "scratch", "home", "repos", "work"):
        toks.append(ws)
    return toks


def _assert_no_prose_or_path_leaks(exp08_paths: list[Path], readme_path: Path) -> None:
    dyn_toks = _runtime_leak_tokens()
    for p in [*exp08_paths, readme_path]:
        txt = p.read_text(encoding="utf-8")
        rel = p.relative_to(REPO)
        assert not LEAK_RE.search(txt), f"local path pattern leaked in {rel}"
        for tok in dyn_toks:
            assert tok not in txt, f"runtime host/workspace token {tok!r} leaked in {rel}"
        check_txt = txt if p != readme_path else "\n".join(ln for ln in txt.splitlines() if "08_qwen" in ln or "Exp 08" in ln)
        assert "\u2014" not in check_txt, f"em dash found in {rel}"


def _assert_ast_limits(py_names: tuple[str, ...]) -> None:
    for py_name in py_names:
        tree = ast.parse((EXP08 / py_name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                length = (node.end_lineno or node.lineno) - node.lineno + 1
                cc = _cyclomatic_complexity(node)
                assert length <= 40, f"{py_name}:{node.name} length {length} > 40"
                assert cc <= 10, f"{py_name}:{node.name} cyclomatic complexity {cc} > 10"


def test_prose_hygiene_and_ast_limits():
    assert (REPO / "AGENTS.md").read_bytes() == (REPO / "CLAUDE.md").read_bytes()
    if "build_schedules" in sys.modules:
        assert Path(sys.modules["build_schedules"].__file__).resolve().parent != EXP08
    exp08_files = [p for p in sorted(EXP08.rglob("*")) if p.is_file() and p.suffix in (".md", ".py", ".sh", ".sbatch")]
    _assert_no_prose_or_path_leaks(exp08_files, REPO / "experiments" / "README.md")
    _assert_ast_limits(("build_schedules.py", "analyze_exp08.py", "test_exp08.py"))
