#!/usr/bin/env python3
"""Exp 15 H100 readiness gate (hardened per Stage 2 agy QA):
  1. Realistic worst-case DPO (8x1024) and RL (16x1024, 32x1024, 32x1536) VRAM tests
     using jr1.common.head_token_logps + fp32 AdamW + bf16 frozen reference.
  2. Non-Qwen BOS tokenizer ablation: evaluates dev_gsm8k (n=128) and rl/train (16x8)
     BOTH with add_special_tokens=False (jr1 default) AND with explicit BOS prefix
     whenever tok.bos_token_id is not None.
  3. Production-faithful generation (stop_strings matching jr1.evaluate, max_new_tokens=1024)
     and explicit readiness thresholds: dev_gsm8k >= 10%, rl_informative >= 25%,
     dpo_8x1024_ok, rl_32x1024_ok.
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

CANDIDATES = [
    "allenai/OLMo-2-0425-1B",
    "HuggingFaceTB/SmolLM2-1.7B",
    "Qwen/Qwen2.5-3B",
]
STOP = ["\nProblem:", "\nSolve the problem."]
THRESHOLDS = {
    "min_dev_gsm8k_acc_pct": 10.0,
    "min_rl_informative_frac": 0.25,
}


def evaluate_readiness_gate(report: dict) -> dict:
    """Pure deterministic readiness gate check (unit-tested on CPU)."""
    vram = report["vram_tests"]
    vram_checks = {
        "dpo_8x1024_ok": bool(vram.get("dpo_8x1024", {}).get("ok")),
        "rl_32x1024_ok": bool(vram.get("rl_32x1024", {}).get("ok")),
        "rl_32x1536_ok": bool(vram.get("rl_32x1536", {}).get("ok")),
    }
    mode_results = {}
    for mname, m in report["eval_modes"].items():
        m_checks = {
            "dev_gsm8k_ge_10pct": m["dev_gsm8k_acc_pct"] >= THRESHOLDS["min_dev_gsm8k_acc_pct"],
            "rl_informative_ge_25pct": m["rl_informative_frac"] >= THRESHOLDS["min_rl_informative_frac"],
            **vram_checks,
        }
        mode_results[mname] = {"passed": all(m_checks.values()), "checks": m_checks, "dev_gsm8k_acc_pct": m["dev_gsm8k_acc_pct"]}
    passing_modes = [k for k, v in mode_results.items() if v["passed"]]
    best_mode = max(passing_modes or list(mode_results.keys()), key=lambda k: mode_results[k]["dev_gsm8k_acc_pct"])
    return {
        "passed": mode_results[best_mode]["passed"],
        "no_bos_passed": mode_results.get("no_bos", {}).get("passed", False),
        "checks": mode_results[best_mode]["checks"],
        "best_mode": best_mode,
        "by_mode": mode_results,
    }


def load_jsonl(path: Path, limit: int) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
                if len(rows) >= limit:
                    break
    return rows


def encode_prompts(tok, prompts: list[str], prepend_bos: bool, device) -> dict:
    ids_list = []
    for p in prompts:
        ids = tok.encode(p, add_special_tokens=False)
        if prepend_bos and tok.bos_token_id is not None:
            ids = [tok.bos_token_id] + ids
        ids_list.append(ids)
    max_len = max(len(x) for x in ids_list)
    pad = tok.pad_token_id
    padded = [[pad] * (max_len - len(x)) + x for x in ids_list]
    attn = [[0] * (max_len - len(x)) + [1] * len(x) for x in ids_list]
    return {
        "input_ids": torch.tensor(padded, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attn, dtype=torch.long, device=device),
    }


def _row_prompt(row: dict, C) -> str:
    """Return pre-formatted prompt if present (rl/train.jsonl), else format question."""
    if "prompt" in row and row["prompt"]:
        return str(row["prompt"])
    return C.prompt(row["question"])


def eval_mode(model, tok, dev_rows, rl_rows, prepend_bos: bool, device, C) -> dict:
    mode = "with_bos" if prepend_bos else "no_bos"
    correct = 0
    extractable = 0
    bs = 16
    with torch.no_grad():
        for i in range(0, len(dev_rows), bs):
            batch = dev_rows[i : i + bs]
            enc = encode_prompts(tok, [_row_prompt(r, C) for r in batch], prepend_bos, device)
            out = model.generate(
                **enc,
                max_new_tokens=1024,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
                stop_strings=STOP,
                tokenizer=tok,
            )
            gen_ids = out[:, enc["input_ids"].shape[1] :]
            for ids, row in zip(gen_ids, batch):
                text = tok.decode(ids, skip_special_tokens=True)
                for s in STOP:
                    if s in text:
                        text = text.split(s, 1)[0]
                gold = C.extract_answer(row["answer"])
                pred = C.extract_answer(text)
                if "####" in text and pred is not None:
                    extractable += 1
                if pred is not None and pred == gold:
                    correct += 1

    inf_groups = 0
    mean_pass = 0.0
    with torch.no_grad():
        for row in rl_rows:
            enc = encode_prompts(tok, [_row_prompt(row, C)] * 8, prepend_bos, device)
            out = model.generate(
                **enc,
                max_new_tokens=1024,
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
                for s in STOP:
                    if s in text:
                        text = text.split(s, 1)[0]
                rews.append(1.0 if C.extract_answer(text) == gold else 0.0)
            mean_pass += sum(rews) / len(rews)
            if len(set(rews)) > 1:
                inf_groups += 1
    mean_pass /= len(rl_rows)
    return {
        "mode": mode,
        "dev_gsm8k_n": len(dev_rows),
        "dev_gsm8k_correct": correct,
        "dev_gsm8k_acc_pct": 100.0 * correct / len(dev_rows),
        "dev_gsm8k_extractable_pct": 100.0 * extractable / len(dev_rows),
        "rl_prompts_n": len(rl_rows),
        "rl_informative_groups": inf_groups,
        "rl_informative_frac": inf_groups / len(rl_rows),
        "rl_mean_pass_pct": 100.0 * mean_pass,
    }


def run_vram_tests(local_dir: str, vocab_size: int, device, C) -> dict:
    from transformers import AutoModelForCausalLM

    out = {}
    pol = AutoModelForCausalLM.from_pretrained(local_dir, torch_dtype=torch.float32, attn_implementation="sdpa").to(device).train()
    pol.config.use_cache = False
    pol.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ref = AutoModelForCausalLM.from_pretrained(local_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval().requires_grad_(False)
    opt = torch.optim.AdamW(pol.parameters(), lr=5e-6)
    decoder = getattr(pol, pol.base_model_prefix)
    ref_dec = getattr(ref, ref.base_model_prefix)

    # Warm up lazy fp32 AdamW exp_avg / exp_avg_sq states BEFORE testing dpo_8x1024!
    wx = torch.randint(0, min(1000, vocab_size), (1, 16), device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        wh = decoder(input_ids=wx, attention_mask=torch.ones_like(wx), use_cache=False).last_hidden_state
    wlp, wv = C.head_token_logps(wh, pol.get_output_embeddings(), wx, torch.bfloat16)
    (-wlp.sum() / wv.sum().clamp_min(1)).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    del wx, wh, wlp, wv
    gc.collect()
    torch.cuda.empty_cache()

    shapes = [
        ("dpo_8x1024", 8, 1024, True),
        ("rl_16x1024", 16, 1024, False),
        ("rl_32x1024", 32, 1024, False),
        ("rl_32x1536", 32, 1536, False),
    ]
    for name, bsz, seqlen, with_ref in shapes:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        ok, err = True, None
        try:
            x = torch.randint(0, min(1000, vocab_size), (bsz, seqlen), device=device)
            attn = torch.ones_like(x)
            labels = x.clone()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hidden = decoder(input_ids=x, attention_mask=attn, use_cache=False).last_hidden_state
            lp, valid = C.head_token_logps(hidden, pol.get_output_embeddings(), labels, torch.bfloat16)
            loss = -lp.sum() / valid.sum().clamp_min(1)
            if with_ref:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    rh = ref_dec(input_ids=x, attention_mask=attn, use_cache=False).last_hidden_state
                    _ = C.head_token_logps(rh, ref.get_output_embeddings(), labels, torch.bfloat16)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            del x, attn, labels, hidden, lp, valid, loss
        except Exception as exc:
            ok = False
            err = f"{type(exc).__name__}: {exc}"
            opt.zero_grad(set_to_none=True)
        peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
        out[name] = {"ok": ok, "peak_gb": peak_gb, "err": err}
    del pol, ref, opt
    gc.collect()
    torch.cuda.empty_cache()
    return out


def probe_model(model_id: str, data_root: Path, hf_home: Path, n_eval: int = 128, n_rl: int = 16) -> dict:
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/scratch/users/brando9/ut_jr1/code/experiments/03_qwen_joint_reasoning_retention/expt_v1")
    from jr1 import common as C

    t0 = time.monotonic()
    info = HfApi().model_info(model_id)
    rev = info.sha
    local_dir = snapshot_download(model_id, revision=rev, cache_dir=str(hf_home / "hub"))

    tok = AutoTokenizer.from_pretrained(local_dir)
    had_pad = tok.pad_token_id is not None
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    device = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(local_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())

    dev_rows = load_jsonl(data_root / "gsm8k_dev" / "tune.jsonl", n_eval)
    rl_rows = load_jsonl(data_root / "rl" / "train.jsonl", n_rl)

    eval_modes = {"no_bos": eval_mode(model, tok, dev_rows, rl_rows, False, device, C)}
    if tok.bos_token_id is not None:
        eval_modes["with_bos"] = eval_mode(model, tok, dev_rows, rl_rows, True, device, C)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    vram_tests = run_vram_tests(local_dir, tok.vocab_size, device, C)
    report = {
        "model_id": model_id,
        "revision": rev,
        "local_dir": local_dir,
        "n_params": n_params,
        "had_pad_token": had_pad,
        "bos_token": tok.bos_token,
        "eos_token": tok.eos_token,
        "eval_modes": eval_modes,
        "vram_tests": vram_tests,
        "wall_s": round(time.monotonic() - t0, 1),
    }
    report["gate"] = evaluate_readiness_gate(report)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/scratch/users/brando9/ut_jr1/data"))
    ap.add_argument("--hf-home", type=Path, default=Path("/scratch/users/brando9/ut_jr1/hf"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--candidates", nargs="+", default=list(CANDIDATES))
    a = ap.parse_args(argv)
    os.environ["HF_HOME"] = str(a.hf_home)
    os.environ["HF_HUB_OFFLINE"] = "0"
    results = []
    for mid in a.candidates:
        print(f"=== Probing {mid} ===", flush=True)
        try:
            res = probe_model(mid, a.data_root, a.hf_home)
        except Exception as exc:
            res = {"model_id": mid, "error": f"{type(exc).__name__}: {exc}", "gate": {"passed": False}}
        print(json.dumps(res, indent=2), flush=True)
        results.append(res)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "candidates": results}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
