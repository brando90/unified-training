#!/usr/bin/env python3
"""Exp 15 H100 readiness gate for second-family and larger-scale base models.

Probes ungated Apache-2.0 base models:
  1. allenai/OLMo-2-0425-1B  (second model family, 1.5B, AI2 OLMo-2)
  2. HuggingFaceTB/SmolLM2-1.7B (second model family, 1.7B, Llama-like)
  3. Qwen/Qwen2.5-3B         (2x larger scale within Qwen)

For each model, records:
  - exact HF commit revision sha
  - parameter count and tokenizer pad/eos tokens
  - greedy GSM8K accuracy on 128 dev_gsm8k items (jr1 prompt + exact_reward)
  - RL reward-variance informative-group fraction on 16 rl/train prompts (group_size=8, T=1.0)
  - peak H100 VRAM during a 1-step fp32-AdamW + bf16-ref forward/backward smoke test
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

CANDIDATES = [
    "allenai/OLMo-2-0425-1B",
    "HuggingFaceTB/SmolLM2-1.7B",
    "Qwen/Qwen2.5-3B",
]


def load_jsonl(path: Path, limit: int) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
                if len(rows) >= limit:
                    break
    return rows


def probe_model(model_id: str, data_root: Path, hf_home: Path, n_eval: int = 128, n_rl: int = 16) -> dict:
    sys.path.insert(0, "/scratch/users/brando9/ut_jr1/code/experiments/03_qwen_joint_reasoning_retention/expt_v1")
    from jr1 import common as C

    t0 = time.monotonic()
    api = HfApi()
    info = api.model_info(model_id)
    rev = info.sha
    local_dir = snapshot_download(model_id, revision=rev, cache_dir=str(hf_home / "hub"))

    tok = AutoTokenizer.from_pretrained(local_dir)
    had_pad = tok.pad_token_id is not None
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)
    model = AutoModelForCausalLM.from_pretrained(
        local_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())

    # 1. Greedy GSM8K on dev_gsm8k (no test-set peeking!)
    dev_rows = load_jsonl(data_root / "gsm8k_dev" / "tune.jsonl", n_eval)
    correct = 0
    extractable = 0
    bs = 16
    with torch.no_grad():
        for i in range(0, len(dev_rows), bs):
            batch = dev_rows[i : i + bs]
            prompts = [C.prompt(r["question"]) for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            out = model.generate(
                **enc,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            gen_ids = out[:, enc["input_ids"].shape[1] :]
            for ids, row in zip(gen_ids, batch):
                text = tok.decode(ids, skip_special_tokens=True)
                for s in ("\nProblem:", "\nSolve the problem."):
                    if s in text:
                        text = text.split(s, 1)[0]
                gold = C.extract_answer(row["answer"])
                pred = C.extract_answer(text)
                if "####" in text and pred is not None:
                    extractable += 1
                if pred is not None and pred == gold:
                    correct += 1

    # 2. RL reward-variance probe on rl/train (16 prompts x 8 rollouts)
    rl_rows = load_jsonl(data_root / "rl" / "train.jsonl", n_rl)
    inf_groups = 0
    mean_pass = 0.0
    with torch.no_grad():
        for row in rl_rows:
            p = C.prompt(row["question"])
            enc = tok([p] * 8, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            out = model.generate(
                **enc,
                max_new_tokens=512,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            gen_ids = out[:, enc["input_ids"].shape[1] :]
            gold = C.extract_answer(row["answer"])
            rews = []
            for ids in gen_ids:
                text = tok.decode(ids, skip_special_tokens=True)
                for s in ("\nProblem:", "\nSolve the problem."):
                    if s in text:
                        text = text.split(s, 1)[0]
                rews.append(1.0 if C.extract_answer(text) == gold else 0.0)
            mean_pass += sum(rews) / len(rews)
            if len(set(rews)) > 1:
                inf_groups += 1
    mean_pass /= len(rl_rows)

    # 3. Peak VRAM smoke test with fp32 master + AdamW + bf16 frozen ref + grad checkpointing
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    vram_ok = True
    vram_err = None
    peak_gb = 0.0
    try:
        pol = AutoModelForCausalLM.from_pretrained(
            local_dir, dtype=torch.float32, attn_implementation="sdpa"
        ).to(device).train()
        pol.config.use_cache = False
        pol.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        ref = AutoModelForCausalLM.from_pretrained(
            local_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device).eval().requires_grad_(False)
        opt = torch.optim.AdamW(pol.parameters(), lr=5e-6)
        x = torch.randint(0, min(1000, tok.vocab_size), (4, 512), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = pol(input_ids=x, labels=x).loss
            with torch.no_grad():
                _ = ref(input_ids=x).logits
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        del pol, ref, opt, x, loss
    except Exception as exc:
        vram_ok = False
        vram_err = f"{type(exc).__name__}: {exc}"
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "revision": rev,
        "local_dir": local_dir,
        "n_params": n_params,
        "had_pad_token": had_pad,
        "eos_token": tok.eos_token,
        "dev_gsm8k_n": len(dev_rows),
        "dev_gsm8k_correct": correct,
        "dev_gsm8k_acc_pct": 100.0 * correct / len(dev_rows),
        "dev_gsm8k_extractable_pct": 100.0 * extractable / len(dev_rows),
        "rl_prompts_n": len(rl_rows),
        "rl_informative_groups": inf_groups,
        "rl_informative_frac": inf_groups / len(rl_rows),
        "rl_mean_pass_pct": 100.0 * mean_pass,
        "fp32_adamw_bf16_ref_ok": vram_ok,
        "fp32_adamw_peak_gb": round(peak_gb, 2),
        "vram_err": vram_err,
        "wall_s": round(time.monotonic() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/scratch/users/brando9/ut_jr1/data"))
    ap.add_argument("--hf-home", type=Path, default=Path("/scratch/users/brando9/ut_jr1/hf"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    os.environ["HF_HOME"] = str(a.hf_home)
    os.environ["HF_HUB_OFFLINE"] = "0"
    results = []
    for mid in CANDIDATES:
        print(f"=== Probing {mid} ===", flush=True)
        res = probe_model(mid, a.data_root, a.hf_home)
        print(json.dumps(res, indent=2), flush=True)
        results.append(res)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "candidates": results}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
