"""CPU unit tests for Exp 15 readiness gate thresholds and BOS prompt encoder."""
from __future__ import annotations

import readiness_exp15 as R


def test_readiness_gate_passes_and_rejects():
    good = {
        "eval_modes": {
            "no_bos": {"mode": "no_bos", "dev_gsm8k_acc_pct": 8.0, "rl_informative_frac": 0.1},
            "with_bos": {"mode": "with_bos", "dev_gsm8k_acc_pct": 22.0, "rl_informative_frac": 0.5},
        },
        "vram_tests": {
            "dpo_8x1024": {"ok": True, "peak_gb": 48.0},
            "rl_32x1024": {"ok": True, "peak_gb": 62.0},
            "rl_32x1536": {"ok": True, "peak_gb": 68.0},
        },
    }
    res = R.evaluate_readiness_gate(good)
    assert res["passed"] is True
    assert res["no_bos_passed"] is False
    assert res["best_mode"] == "with_bos"

    oom = {
        "eval_modes": {"no_bos": {"mode": "no_bos", "dev_gsm8k_acc_pct": 55.0, "rl_informative_frac": 0.7}},
        "vram_tests": {
            "dpo_8x1024": {"ok": True, "peak_gb": 71.0},
            "rl_32x1024": {"ok": False, "peak_gb": 79.5},
        },
    }
    res_oom = R.evaluate_readiness_gate(oom)
    assert res_oom["passed"] is False
    assert res_oom["checks"]["rl_32x1024_ok"] is False


def test_row_prompt_handles_prompt_only_and_question_only():
    class _DummyC:
        @staticmethod
        def prompt(q: str) -> str:
            return f"PROMPT:{q}"

    assert R._row_prompt({"id": "rl:0", "prompt": "PREFORMATTED", "answer": "#### 4"}, _DummyC) == "PREFORMATTED"
    assert R._row_prompt({"id": "ev:0", "question": "2+2", "answer": "#### 4"}, _DummyC) == "PROMPT:2+2"
