"""CPU unit tests for Exp 16 MechTrainer (within-RL LR override, KL penalty, entropy/KL trace logging)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
JR1_EXPT = REPO_ROOT / "experiments" / "03_qwen_joint_reasoning_retention" / "expt_v1"
if str(JR1_EXPT) not in sys.path:
    sys.path.insert(0, str(JR1_EXPT))

from jr1 import train as T  # noqa: E402
import run_mech_exp16 as M  # noqa: E402


def _make_tiny_env(tmp_path: Path):
    data = tmp_path / "data"
    for rel, rows in {
        "pt/train.jsonl": [{"id": f"pt:{i}", "text": f"hello world number {i} " * 4} for i in range(16)],
        "sft/train.jsonl": [{"id": f"sft:{i}", "prompt": "Q: 1+1\nA:", "response": " 2\n#### 2"} for i in range(16)],
        "pref/train.jsonl": [{"id": f"dpo:{i}", "prompt": "Hi", "chosen": " good", "rejected": " bad"} for i in range(16)],
        "rl/train.jsonl": [{"id": f"rl:{i}", "prompt": "Q: 1+1\nA:", "answer": "#### 2"} for i in range(16)],
    }.items():
        p = data / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    sched = tmp_path / "sched.jsonl"
    sched_rows = [
        {"i": 0, "ids": ["pt:0", "pt:1"], "objective": "pt", "progress": 0.1},
        {"i": 1, "ids": ["sft:0", "sft:1"], "objective": "sft", "progress": 0.4},
        {"i": 2, "ids": ["rl:0", "rl:1"], "objective": "rl", "progress": 0.8},
    ]
    sched.write_text("".join(json.dumps(r) + "\n" for r in sched_rows), encoding="utf-8")

    cfg = T.deep_merge(T.DEFAULTS, {
        "model": {"source": "tiny", "tiny": {"vocab_size": 320, "hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2}},
        "precision": {"master": "fp32", "compute": "fp32", "reference": "master", "checkpoint": "fp32"},
        "data": {"root": str(data)},
        "optimizer": {"lr": 5e-4, "schedule": "cosine", "warmup_fraction": 0.0, "min_lr_ratio": 0.1},
        "objectives": {
            "pt": {"batch_size": 2, "max_len": 32},
            "sft": {"batch_size": 2, "max_len": 32},
            "dpo": {"batch_size": 2, "max_len": 32, "beta": 0.1},
            "rl": {"prompts": 2, "group_size": 2, "max_new_tokens": 8, "max_prompt_len": 16, "temperature": 1.0, "reward": "alt_test", "backend": "hf"},
        },
        "work": {"target": 1e6},
        "checkpoints": {"fractions": [0.0, 1.0], "state_every_actions": 100, "state_every_seconds": 3600},
    })
    return cfg, sched


def test_rl_lr_override_changes_only_rl_and_logs_kl_and_nll(tmp_path: Path):
    calls = {"n": 0}
    def alt_reward(text, ans):
        calls["n"] += 1
        return float(calls["n"] % 2)  # alternating 1,0 guarantees nonzero group variance

    T.REWARDS["alt_test"] = alt_reward
    cfg, sched = _make_tiny_env(tmp_path)

    tr = M.MechTrainer(cfg=cfg, out=tmp_path / "run_lr", seed=7, replay=sched, order="stage_sorted", rl_lr_override=5e-4, rl_kl_beta=0.02)
    rec = tr.run()
    assert rec["status"] == "complete"
    logs = [json.loads(l) for l in (tmp_path / "run_lr" / "log.jsonl").read_text().splitlines()]
    by_obj = {r["objective"]: r for r in logs}
    # PT at progress 0.1 and SFT at progress 0.4 must follow cosine decay (< 5e-4)
    assert by_obj["pt"]["lr"] < 5e-4
    assert by_obj["sft"]["lr"] < by_obj["pt"]["lr"]
    # RL at progress 0.8 must be overridden to exact 5e-4
    assert abs(by_obj["rl"]["lr"] - 5e-4) < 1e-12
    # KL and policy NLL must be logged and finite
    assert by_obj["rl"]["rl_policy_nll_mean"] is not None and by_obj["rl"]["rl_policy_nll_mean"] > 0
    assert by_obj["rl"]["rl_kl_to_ref_mean"] is not None
    trace = [json.loads(l) for l in (tmp_path / "run_lr" / "mech_trace.jsonl").read_text().splitlines()]
    assert len(trace) == 1 and trace[0]["rl_kl_beta"] == 0.02
