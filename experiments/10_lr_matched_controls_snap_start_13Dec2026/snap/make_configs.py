"""Derive the two Exp 10 configs from the frozen Exp 03 protocol_v1 configs; only optimizer.lr changes.
Writes configs/sequential_lr5e-6.json and configs/jr1_lr1e-6.json plus configs/SHA256SUMS. Deterministic."""
import hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(EXP, "..", ".."))
SRC = os.path.join(ROOT, "experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/configs/protocol_v1")
STAMP = "2026-12-13T23:00:00-08:00"
JOBS = [("sequential.json", "sequential_lr5e-6.json", 5e-6, "method=sequential candidate=sequential_lr5e-6_b55"),
        ("jr1.json", "jr1_lr1e-6.json", 1e-6, "method=jr1-replay-schedule candidate=exp04_interleaved_lr1e-6")]
out = os.path.join(EXP, "configs"); os.makedirs(out, exist_ok=True); sums = []
for src, dst, lr, tag in JOBS:
    cfg = json.load(open(os.path.join(SRC, src)))
    old = cfg["optimizer"]["lr"]; assert old != lr
    cfg["optimizer"]["lr"] = lr
    cfg["protocol"] = f"exp10-protocol-v1-FROZEN {STAMP} {tag} derived_from={src}(lr {old}->{lr}, nothing else changed)"
    text = json.dumps(cfg, indent=2, sort_keys=True) + "\n"
    open(os.path.join(out, dst), "w").write(text)
    sums.append(f"{hashlib.sha256(text.encode()).hexdigest()}  {dst}")
    print(dst, old, "->", lr)
open(os.path.join(out, "SHA256SUMS"), "w").write("\n".join(sums) + "\n"); print("\n".join(sums))
