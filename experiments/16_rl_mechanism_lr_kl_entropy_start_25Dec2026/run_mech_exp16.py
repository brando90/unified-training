#!/usr/bin/env python3
"""Exp 16 mechanistic trainer wrapper: subclasses frozen jr1.train.Trainer without modifying it.

Adds three strictly opt-in mechanistic capabilities (hardened per 2-stage agy Mid QA):
  1. --rl-lr-override <float>: overrides LR ONLY on RL updates while keeping PT/SFT/DPO cosine LR identical.
  2. --rl-kl-beta <float>: adds Schulman's non-negative k3 KL penalty
       kl_tok = exp(ref_lp - lp) - (ref_lp - lp) - 1
     sequence-summed and divided by len(rewards) to match pg_loss's exact units, against frozen ckpt_000.
  3. Always logs exact per-update RL KL-to-ref (k1 and k3) and sampled rollout token NLL / MC entropy
     over ALL generated rollouts (not just informative groups) without charging 'reference' work when beta==0.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for _cand in (
    REPO_ROOT / "experiments" / "03_qwen_joint_reasoning_retention" / "expt_v1",
    Path("/scratch/users/brando9/ut_jr1/code/experiments/03_qwen_joint_reasoning_retention/expt_v1"),
):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from jr1 import common as C  # noqa: E402
from jr1.train import Trainer, load_config  # noqa: E402


def schulman_k3_kl(lp: torch.Tensor, ref_lp: torch.Tensor) -> torch.Tensor:
    """Non-negative unbiased k3 KL estimator: exp(ref - lp) - (ref - lp) - 1.

    Gradient w.r.t. lp is (1 - exp(ref_lp - lp)), properly anchored to ref_lp.
    """
    log_ratio = (ref_lp - lp).clamp(-20.0, 20.0)
    return torch.exp(log_ratio) - log_ratio - 1.0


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

    def _diagnostic_logps_no_work(self, model, seqs: list[list[int]], starts: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute token logps under no_grad WITHOUT charging self.work (for beta==0 diagnostics)."""
        ids, attn, labels = C.pack(seqs, starts, self.pad, self.device)
        with torch.no_grad():
            with C.autocast(self.device, self.compute):
                decoder = getattr(model, model.base_model_prefix)
                hidden = decoder(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
            dtype = None if self.compute == "fp32" else {"bf16": torch.bfloat16, "fp16": torch.float16}[self.compute]
            lp, valid = C.head_token_logps(hidden, model.get_output_embeddings(), labels, dtype)
        return lp, valid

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
                "rl_kl_k3_mean": rec.get("rl_kl_k3_mean"),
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

        # Always log KL (k1, k3) and policy NLL over ALL generated rollouts without charging work
        all_seqs = [p + gen for p, gen in zip(prompts, generated)]
        all_starts = [len(p) for p in prompts]
        if self.reference is None:
            self._load_reference()
        diag_lp, diag_valid = self._diagnostic_logps_no_work(self.model, all_seqs, all_starts)
        diag_ref_lp, _ = self._diagnostic_logps_no_work(self.reference, all_seqs, all_starts)
        diag_denom = diag_valid.sum().clamp_min(1)
        diag_k1 = float((((diag_lp - diag_ref_lp) * diag_valid).sum() / diag_denom).item())
        diag_k3 = float(((schulman_k3_kl(diag_lp, diag_ref_lp) * diag_valid).sum() / diag_denom).item())
        diag_pol_nll = float(((-diag_lp * diag_valid).sum() / diag_denom).item())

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
            "rl_policy_nll_mean": diag_pol_nll,
            "rl_kl_to_ref_mean": diag_k1,
            "rl_kl_k3_mean": diag_k3,
        }
        if not bool(informative.any()):
            return None, 0, meta

        keep = [i for i in range(len(rewards)) if informative[i // g]]
        seqs = [prompts[i] + generated[i] for i in keep]
        starts = [len(prompts[i]) for i in keep]
        lp, valid, n = self._forward(self.model, seqs, starts, purpose, "forward")

        pg_loss = -(adv[keep].to(lp.device) * lp.sum(-1)).sum() / len(rewards)
        if self.rl_kl_beta > 0.0:
            with torch.no_grad():
                ref_lp, _, _ = self._forward(self.reference, seqs, starts, purpose, "reference")
            kl_k3_tok = schulman_k3_kl(lp, ref_lp)
            # Sequence-summed and divided by len(rewards) to match pg_loss's exact units
            kl_loss = (kl_k3_tok * valid).sum() / len(rewards)
            loss = pg_loss + self.rl_kl_beta * kl_loss
            meta["rl_kl_loss"] = float(kl_loss.detach().item())
        else:
            loss = pg_loss
            meta["rl_kl_loss"] = 0.0

        meta["target_tokens"] = int(valid.sum())
        meta["rl_pg_loss"] = float(pg_loss.detach().item())
        return loss, n, meta


def eval_m1_nll(ckpt_dir: Path, gsm8k_jsonl: Path, m1_out: Path, batch_size: int = 8) -> dict:
    """Compute teacher-forced item-mean per-token gold rationale NLL (M1) on GSM8K test."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compute = "bf16" if device.type == "cuda" else "fp32"
    dtype = torch.bfloat16 if compute == "bf16" else torch.float32
    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir, torch_dtype=dtype).to(device).eval()
    decoder = getattr(model, model.base_model_prefix)
    rows = [json.loads(line) for line in gsm8k_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    item_nlls: list[float] = []
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            batch = rows[i : i + batch_size]
            seqs, starts = [], []
            for r in batch:
                p = tok.encode(C.prompt(r["question"]), add_special_tokens=False)
                a = tok.encode(r["answer"], add_special_tokens=False) + [tok.eos_token_id]
                seqs.append(p + a)
                starts.append(len(p))
            ids, attn, labels = C.pack(seqs, starts, tok.pad_token_id, device)
            with C.autocast(device, compute):
                hidden = decoder(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
            lp, valid = C.head_token_logps(hidden, model.get_output_embeddings(), labels, None if compute == "fp32" else dtype)
            per_item = (-lp * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1)
            item_nlls.extend(float(v) for v in per_item.detach().cpu().tolist())
    res = {
        "n_items": len(item_nlls),
        "nll_tok_mean": sum(item_nlls) / max(1, len(item_nlls)),
        "ckpt": str(ckpt_dir),
    }
    m1_out.parent.mkdir(parents=True, exist_ok=True)
    m1_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-m1-only", action="store_true")
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--gsm8k-jsonl", type=Path, default=None)
    ap.add_argument("--m1-out", type=Path, default=None)
    ap.add_argument("--replay-schedule", type=Path, default=None)
    ap.add_argument("--order", choices=("interleaved", "stage_sorted"), default="stage_sorted")
    ap.add_argument("--seed", type=int, default=1101)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--rl-lr-override", type=float, default=None)
    ap.add_argument("--rl-kl-beta", type=float, default=0.0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    if a.eval_m1_only:
        res = eval_m1_nll(a.ckpt, a.gsm8k_jsonl, a.m1_out)
        print(json.dumps(res))
        return 0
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
