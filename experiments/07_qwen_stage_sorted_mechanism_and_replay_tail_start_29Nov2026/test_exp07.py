"""Deterministic unit tests for Exp 07 schedule builder, frozen configs, and constant-LR replay."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

EXP07 = Path(__file__).resolve().parent
EXP03_EXPT = Path(os.environ["JR1_EXPT"]) if os.environ.get("JR1_EXPT") else (EXP07.parent / "03_qwen_joint_reasoning_retention/expt_v1")
sys.path.insert(0, str(EXP07))
sys.path.insert(0, str(EXP03_EXPT))
import build_schedules as B
from jr1 import train as T
from jr1.tiny import write_synthetic_data


def _synthetic_schedule() -> list[dict]:
    """Build a synthetic 1,279-row schedule with exact Exp 04 counts (352 PT, 326 SFT, 200 DPO, 401 RL)."""
    objs = (["pt"] * 352) + (["sft"] * 326) + (["dpo"] * 200) + (["rl"] * 401)
    rows = [{"i": idx, "ids": [f"{obj}_{idx}_0", f"{obj}_{idx}_1"], "objective": obj, "progress": 0.0}
            for idx, obj in enumerate(objs)]
    rows.sort(key=lambda r: ((r["i"] * 2654435761) % 9973, r["i"]))
    for pos, r in enumerate(rows):
        r["progress"] = round((pos + 1) / len(rows), 6)
    return rows


def test_multiset_and_progress_clock_invariants(tmp_path: Path):
    orig = _synthetic_schedule()
    src = tmp_path / "schedule_jr1_9001.jsonl"
    B.write_jsonl(src, orig)
    manifest = B.build_all(src, tmp_path / "out", expected_sha256=None)
    assert manifest["total_actions"] == 1279
    assert manifest["objective_counts"] == {"pt": 352, "sft": 326, "dpo": 200, "rl": 401}
    orig_sig = Counter((r["objective"], r["i"], tuple(r["ids"])) for r in orig)
    orig_prog = [r["progress"] for r in orig]
    for arm in B.ARM_NAMES:
        rows = B.read_jsonl(tmp_path / "out" / f"schedule_{arm}.jsonl")
        assert Counter((r["objective"], r["i"], tuple(r["ids"])) for r in rows) == orig_sig
        assert [r["progress"] for r in rows] == orig_prog


def test_joint_prefix_and_rl_first_orders():
    orig = _synthetic_schedule()
    jp = B.build_arm_rows(orig, "joint_prefix_rl_tail")
    assert all(r["objective"] != "rl" for r in jp[:878]) and all(r["objective"] == "rl" for r in jp[878:])
    assert [r["i"] for r in jp[:878]] == [r["i"] for r in orig if r["objective"] != "rl"]

    rf = B.build_arm_rows(orig, "rl_first_then_joint_suffix")
    assert all(r["objective"] == "rl" for r in rf[:401]) and all(r["objective"] != "rl" for r in rf[401:])
    assert [r["i"] for r in rf[401:]] == [r["i"] for r in orig if r["objective"] != "rl"]


def test_stage_sorted_and_replay_tail_orders():
    orig = _synthetic_schedule()
    sc = B.build_arm_rows(orig, "stage_sorted_const_lr")
    assert [r["objective"] for r in sc[:352]] == ["pt"] * 352
    assert [r["objective"] for r in sc[352:678]] == ["sft"] * 326
    assert [r["objective"] for r in sc[678:878]] == ["dpo"] * 200
    assert [r["objective"] for r in sc[878:]] == ["rl"] * 401

    rp = B.build_arm_rows(orig, "stage_sorted_rl_pt_replay")
    assert [r["objective"] for r in rp[:264]] == ["pt"] * 264
    assert [r["objective"] for r in rp[264:590]] == ["sft"] * 326
    assert [r["objective"] for r in rp[590:790]] == ["dpo"] * 200
    tail_objs = [r["objective"] for r in rp[790:]]
    assert Counter(tail_objs) == {"pt": 88, "rl": 401}
    pt_pos = [idx for idx, o in enumerate(tail_objs) if o == "pt"]
    gaps = [b - a for a, b in zip(pt_pos, pt_pos[1:])]
    assert min(gaps) >= 5 and max(gaps) <= 6


def test_frozen_configs_pass_tools_check():
    for name, expected_sched in (("exp07_cosine.json", "cosine"), ("exp07_constant.json", "constant")):
        cfg_path = EXP07 / "configs" / name
        cfg = json.loads(cfg_path.read_text())
        assert "FROZEN" in cfg["protocol"] and "UNFROZEN" not in cfg["protocol"]
        assert cfg["optimizer"]["schedule"] == expected_sched
        assert cfg["optimizer"]["lr"] == 5e-6
        res = subprocess.run(
            [sys.executable, "-m", "jr1.sherlock.tools", "check-frozen", "--config", str(cfg_path)],
            cwd=str(EXP03_EXPT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr


def test_trainer_constant_vs_cosine_replay_lr_smoke(tmp_path: Path):
    data_dir = tmp_path / "data"
    write_synthetic_data(data_dir)
    tiny_cfg = T.load_config(str(EXP03_EXPT / "jr1/configs/tiny_cpu.json"))[0]
    tiny_cfg = T.deep_merge(tiny_cfg, {"data": {"root": str(data_dir)}})
    pt_id = B.read_jsonl(data_dir / f"{tiny_cfg['data']['splits']['pt']}.jsonl")[0]["id"]
    sft_id = B.read_jsonl(data_dir / f"{tiny_cfg['data']['splits']['sft']}.jsonl")[0]["id"]
    sched_rows = [{"i": 0, "ids": [pt_id], "objective": "pt", "progress": 0.2},
                  {"i": 1, "ids": [sft_id], "objective": "sft", "progress": 0.9}]
    sched_path = tmp_path / "sched.jsonl"
    B.write_jsonl(sched_path, sched_rows)

    const_cfg = T.deep_merge(tiny_cfg, {"optimizer": {"schedule": "constant", "lr": 5e-6, "warmup_fraction": 0.02}})
    cos_cfg = T.deep_merge(tiny_cfg, {"optimizer": {"schedule": "cosine", "lr": 5e-6, "warmup_fraction": 0.02}})
    t_const = T.Trainer(const_cfg, tmp_path / "out_const", 1101, replay=sched_path, order="interleaved")
    t_cos = T.Trainer(cos_cfg, tmp_path / "out_cos", 1101, replay=sched_path, order="interleaved")
    assert math.isclose(t_const.lr_at(0.9), 5e-6, rel_tol=1e-9)
    assert t_cos.lr_at(0.9) < 5e-6 * 0.2
    rec = t_const.run(max_updates=2)
    assert rec["actions"] == 2
