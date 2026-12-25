"""Deterministic CPU unit tests for Exp 14 schedule builder and analyzer."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import build_schedules_exp14 as B
import analyze_exp14 as A


def test_smooth_joint_schedule_deterministic_and_distinct(tmp_path: Path):
    pools = {
        "pt": [f"pt:{i}" for i in range(500)],
        "sft": [f"sft:{i}" for i in range(500)],
        "dpo": [f"dpo:{i}" for i in range(500)],
        "rl": [f"rl:{i}" for i in range(500)],
    }
    r1 = B.build_smooth_joint_schedule(pools, n_actions=1279, seed=9002)
    r2 = B.build_smooth_joint_schedule(pools, n_actions=1279, seed=9002)
    assert r1 == r2
    assert len(r1) == 1279
    counts = Counter(r["objective"] for r in r1)
    # Smooth ramp average weights: pt 0.45, sft 0.20, dpo 0.10, rl 0.25
    assert 560 <= counts["pt"] <= 590
    assert 245 <= counts["sft"] <= 265
    assert 120 <= counts["dpo"] <= 135
    assert 310 <= counts["rl"] <= 330
    assert counts["rl"] != 401  # distinct from schedule_jr1_9001.jsonl
    assert [r["i"] for r in r1] == list(range(1279))
    assert r1[0]["progress"] == 0.0
    assert r1[-1]["progress"] == 1278 / 1279


def test_stage_exp14_schedules_writes_pins(tmp_path: Path):
    s1 = tmp_path / "s1.jsonl"
    s1.write_text('{"i":0,"ids":["pt:0"],"objective":"pt","progress":0.0}\n', encoding="utf-8")
    data = tmp_path / "data"
    for rel, prefix in [("pt/train.jsonl", "pt"), ("sft/train.jsonl", "sft"), ("pref/train.jsonl", "dpo"), ("rl/train.jsonl", "rl")]:
        p = data / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps({"id": f"{prefix}:{i}"}) + "\n" for i in range(200)), encoding="utf-8")
    out = tmp_path / "out"
    m = B.stage_exp14_schedules(s1, data, out, expected_s1_sha=None, n_actions=100, seed=9002)
    assert (out / "schedule_jr1_9001.jsonl.sha256").exists()
    assert (out / "schedule_smooth_joint_9002.jsonl.sha256").exists()
    assert m["schedule_2"]["total_actions"] == 100


def test_paired_stats_and_verdict():
    s = A.paired_summary([10.0, 12.0, 8.0])
    assert abs(s["mean"] - 10.0) < 1e-9
    assert s["n"] == 3
    assert s["n_pos"] == 3
    assert abs(s["p_signflip"] - 0.25) < 1e-9
    assert s["lo"] > 0
    assert len(A.EXPECTED_TAGS) == 16
    s6 = A.paired_summary([8.0, 7.5, 9.0, 8.5, 7.0, 8.0])
    assert abs(s6["p_signflip"] - 0.03125) < 1e-9
    assert A._verdict_4pp(s6, require_p05=True) == "CONFIRMED"
