"""Deterministic unit tests for Exp 07 schedule builder and frozen configs."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

EXP07 = Path(__file__).resolve().parent
EXP03_EXPT = Path(os.environ["JR1_EXPT"]) if os.environ.get("JR1_EXPT") else (EXP07.parent / "03_qwen_joint_reasoning_retention/expt_v1")
sys.path.insert(0, str(EXP07))
import build_schedules as B


def _synthetic_schedule() -> list[dict]:
    """Build a synthetic 1,279-row schedule with exact Exp 04 counts (352 PT, 326 SFT, 200 DPO, 401 RL)."""
    objs = (["pt"] * 352) + (["sft"] * 326) + (["dpo"] * 200) + (["rl"] * 401)
    # Deterministic interleave by stride
    rows = []
    for idx, obj in enumerate(objs):
        rows.append({
            "i": idx,
            "ids": [f"{obj}_{idx}_0", f"{obj}_{idx}_1"],
            "objective": obj,
            "progress": round((idx + 1) / len(objs), 6),
        })
    # Shuffle deterministically by sorting on a hash key so it mimics interleaved order
    rows.sort(key=lambda r: ((r["i"] * 2654435761) % 9973, r["i"]))
    for pos, r in enumerate(rows):
        r["progress"] = round((pos + 1) / len(rows), 6)
    return rows


def test_build_all_invariants(tmp_path: Path):
    orig = _synthetic_schedule()
    src = tmp_path / "schedule_jr1_9001.jsonl"
    B.write_jsonl(src, orig)
    out = tmp_path / "out"
    manifest = B.build_all(src, out, expected_sha256=None)

    assert manifest["total_actions"] == 1279
    assert manifest["objective_counts"] == {"pt": 352, "sft": 326, "dpo": 200, "rl": 401}
    assert set(manifest["arms"].keys()) == set(B.ARM_NAMES)

    orig_sig = Counter((r["objective"], r["i"], tuple(r["ids"])) for r in orig)
    orig_prog = [r["progress"] for r in orig]

    for arm in B.ARM_NAMES:
        rows = B.read_jsonl(out / f"schedule_{arm}.jsonl")
        assert len(rows) == 1279
        assert Counter((r["objective"], r["i"], tuple(r["ids"])) for r in rows) == orig_sig
        assert [r["progress"] for r in rows] == orig_prog

    # 1. joint_prefix_rl_tail: first 878 non-rl in original relative order, last 401 all rl
    jp = B.read_jsonl(out / "schedule_joint_prefix_rl_tail.jsonl")
    assert all(r["objective"] != "rl" for r in jp[:878])
    assert all(r["objective"] == "rl" for r in jp[878:])
    assert [r["i"] for r in jp[:878]] == [r["i"] for r in orig if r["objective"] != "rl"]

    # 2. rl_first_then_joint_suffix: first 401 all rl, last 878 non-rl in original relative order
    rf = B.read_jsonl(out / "schedule_rl_first_then_joint_suffix.jsonl")
    assert all(r["objective"] == "rl" for r in rf[:401])
    assert all(r["objective"] != "rl" for r in rf[401:])
    assert [r["i"] for r in rf[401:]] == [r["i"] for r in orig if r["objective"] != "rl"]

    # 3. stage_sorted_const_lr: PT -> SFT -> DPO -> RL
    sc = B.read_jsonl(out / "schedule_stage_sorted_const_lr.jsonl")
    assert [r["objective"] for r in sc[:352]] == ["pt"] * 352
    assert [r["objective"] for r in sc[352:678]] == ["sft"] * 326
    assert [r["objective"] for r in sc[678:878]] == ["dpo"] * 200
    assert [r["objective"] for r in sc[878:]] == ["rl"] * 401

    # 4. stage_sorted_rl_pt_replay: 264 PT -> 326 SFT -> 200 DPO -> 489 uniform (88 PT + 401 RL)
    rp = B.read_jsonl(out / "schedule_stage_sorted_rl_pt_replay.jsonl")
    assert [r["objective"] for r in rp[:264]] == ["pt"] * 264
    assert [r["objective"] for r in rp[264:590]] == ["sft"] * 326
    assert [r["objective"] for r in rp[590:790]] == ["dpo"] * 200
    tail_objs = [r["objective"] for r in rp[790:]]
    assert Counter(tail_objs) == {"pt": 88, "rl": 401}
    # Check uniform spacing: PT indices in tail should have max gap <= 6
    pt_pos = [idx for idx, o in enumerate(tail_objs) if o == "pt"]
    gaps = [b - a for a, b in zip(pt_pos, pt_pos[1:])]
    assert min(gaps) >= 5 and max(gaps) <= 6


def test_frozen_configs_pass_tools_check():
    for name in ("exp07_cosine.json", "exp07_constant.json"):
        cfg_path = EXP07 / "configs" / name
        cfg = json.loads(cfg_path.read_text())
        assert "FROZEN" in cfg["protocol"] and "UNFROZEN" not in cfg["protocol"]
        res = subprocess.run(
            [sys.executable, "-m", "jr1.sherlock.tools", "check-frozen", "--config", str(cfg_path)],
            cwd=str(EXP03_EXPT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
    cos = json.loads((EXP07 / "configs/exp07_cosine.json").read_text())
    con = json.loads((EXP07 / "configs/exp07_constant.json").read_text())
    assert cos["optimizer"]["schedule"] == "cosine"
    assert con["optimizer"]["schedule"] == "constant"
    assert cos["optimizer"]["lr"] == 5e-6 and con["optimizer"]["lr"] == 5e-6
