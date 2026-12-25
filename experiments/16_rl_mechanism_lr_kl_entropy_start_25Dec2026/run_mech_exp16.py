#!/usr/bin/env python3
"""Exp 16 mechanistic trainer wrapper: subclasses frozen jr1.train.Trainer without modifying it.

Adds three strictly opt-in mechanistic capabilities:
  1. --rl-lr-override <float>: overrides LR ONLY on RL updates while keeping PT/SFT/DPO cosine LR identical.
  2. --rl-kl-beta <float>: adds token-mean KL penalty beta * mean(log pi - log pi_ref) against frozen ckpt_000 in RL.
  3. Always logs exact per-update RL KL-to-ref (rl_kl_to_ref_mean) and sampled rollout token NLL / MC entropy
     (rl_policy_nll_mean) into log.jsonl and mech_trace.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
JR1_EXPT = REPO_ROOT / "experiments" / "03_qwen_joint_reasoning_retention" / "expt_v1"
if str(JR1_EXPT) not in sys.path:
    sys.path.insert(0, str(JR1_EXPT))

from jr1 import common as C  # noqa: E402
from jr1.train import Trainer, load_config  # noqa: E402


class MechTrainer(Trainer):
    def __init__(
        self,
        *args,
        rl_lr_override: float | None = None,
        rl_kl_beta: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.rl_lr_override = None if rl_lr_override is None else float(rl_lr_override)
        self.rl_kl_beta = float(rl_kl_beta)
        self.mech_trace_path = self.out / "mech_trace.jsonl"
        self._current_obj: str | None = None

    def lr_at(self, progress: float) -> float:
        if self._current_obj == "rl" and self.rl_lr_override is not None:
            return self.rl_lr_override
        return super().lr_at(progress)

    def update(self, obj: str, rows: list[dict] | None, purpose: str, progress: float | None = None) -> dict:
        self._current_obj = obj
        try:
            rec = super().update(obj, rows, purpose, progress=progress)
        finally:
            self._current_obj = None
        if obj == "rl":
            trace = {
                "update": rec["update"],
                "progress": rec["progress"],
                "lr": rec["lr"],
                "optimizer_step": rec["optimizer_step"],
                "reward_mean": rec.get("reward_mean"),
                "informative_groups": rec.get("informative_groups"),
                "generated_tokens": rec.get("generated_tokens"),
                "rl_policy_nll_mean": rec.get("rl_policy_nll_mean"),
                "rl_kl_to_ref_mean": rec.get("rl_kl_to_ref_mean"),
                "rl_kl_beta": self.rl_kl_beta,
            }
            C.append_jsonl(self.mech_trace_path, trace)
        return rec

    def loss_rl(self, rows, purpose):
        c = self.cfg["objectives"]["rl"]
        g = c["group_size"]
        prompts = [self.encode(r["prompt"])[-c["max_prompt_len"] :] for r in rows for _ in range(g)]
        answers = [r["answer"] for r in rows for _ in range(g)]
        generated, truncated = self.generate(prompts, c["max_new_tokens"], True, purpose)
        texts = self.tok.batch_decode(generated, skip_special_tokens=True)
        rewards = torch.tensor([self.reward_fn(t, a) for t, a in zip(texts, answers)], dtype=torch.float32)
        adv = C.loo_advantages(rewards, g)
        informative = rewards.view(-1, g).var(1, unbiased=False) > 0
        meta = {
            "rollouts": len(rewards),
            "reward_mean": float(rewards.mean()),
            "reward_sum": float(rewards.sum()),
            "groups": len(rows),
            "informative_groups": int(informative.sum()),
            "zero_variance_groups": int((~informative).sum()),
            "truncated": int(sum(truncated)),
            "generated_tokens": int(sum(map(len, generated))),
            "advantage_estimator": "leave_one_out",
            "rl_policy_nll_mean": None,
            "rl_kl_to_ref_mean": None,
        }
        if not bool(informative.any()):
            return None, 0, meta
        keep = [i for i in range(len(rewards)) if informative[i // g]]
        seqs = [prompts[i] + generated[i] for i in keep]
        starts = [len(prompts[i]) for i in keep]
        lp, valid, n = self._forward(self.model, seqs, starts, purpose, "forward")

        if self.reference is None:
            self._load_reference()
        with torch.no_grad():
            ref_lp, _, _ = self._forward(self.reference, seqs, starts, purpose, "reference")

        denom = valid.sum().clamp_min(1)
        kl_mean = ((lp - ref_lp) * valid).sum() / denom
        pol_nll_mean = (-lp.detach() * valid).sum() / denom
        pg_loss = -(adv[keep].to(lp.device) * lp.sum(-1)).sum() / len(rewards)
        loss = pg_loss + (self.rl_kl_beta * kl_mean if self.rl_kl_beta > 0.0 else 0.0)

        meta["target_tokens"] = int(valid.sum())
        meta["rl_policy_nll_mean"] = float(pol_nll_mean.item())
        meta["rl_kl_to_ref_mean"] = float(kl_mean.detach().item())
        meta["rl_pg_loss"] = float(pg_loss.detach().item())
        return loss, n, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay-schedule", type=Path, required=True)
    ap.add_argument("--order", choices=("interleaved", "stage_sorted"), default="stage_sorted")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rl-lr-override", type=float, default=None)
    ap.add_argument("--rl-kl-beta", type=float, default=0.0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    cfg, cfg_sha = load_config(str(a.config))
    trainer = MechTrainer(
        cfg=cfg,
        out=a.out,
        seed=a.seed,
        config_sha=cfg_sha,
        replay=a.replay_schedule,
        order=a.order,
        rl_lr_override=a.rl_lr_override,
        rl_kl_beta=a.rl_kl_beta,
    )
    receipt = trainer.run(resume=a.resume)
    print(json.dumps({"status": receipt["status"], "updates": receipt["updates"], "rl_kl_beta": a.rl_kl_beta, "rl_lr_override": a.rl_lr_override}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
