#!/usr/bin/env python3
"""Build and hash-pin Exp 14 replay schedules:
1. Copy and verify schedule_jr1_9001.jsonl (Part A: same-hardware equal-LR at lr=1e-6).
2. Deterministically build schedule_smooth_joint_9002.jsonl (Part B: second microbatch schedule
   realization with 1,279 actions using smooth_joint's linear ramp and seed 9002).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

EXPECTED_S1_SHA256 = "db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192"
OBJECTIVES = ("pt", "sft", "dpo", "rl")
BATCH_SIZES = {"pt": 8, "sft": 8, "dpo": 4, "rl": 4}
SMOOTH_START = {"pt": 0.70, "sft": 0.20, "dpo": 0.05, "rl": 0.05}
SMOOTH_END = {"pt": 0.20, "sft": 0.20, "dpo": 0.15, "rl": 0.45}
DEFAULT_ACTIONS = 1279
DEFAULT_SEED = 9002


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_ids(jsonl_path: Path) -> list[str]:
    ids = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ids.append(json.loads(line)["id"])
    if not ids:
        raise ValueError(f"empty pool: {jsonl_path}")
    return ids


class IdStream:
    """Matches jr1.train.Stream seeded per-epoch permutation exactly."""

    def __init__(self, ids: list[str], seed_key: str):
        self.ids = ids
        self.seed_key = seed_key
        self.epoch = 0
        self.pos = 0
        self._order: list[int] | None = None
        self._order_epoch: int | None = None

    def _order_now(self) -> list[int]:
        if self._order_epoch != self.epoch:
            self._order = list(range(len(self.ids)))
            random.Random(f"{self.seed_key}:{self.epoch}").shuffle(self._order)
            self._order_epoch = self.epoch
        return self._order

    def take(self, n: int) -> list[str]:
        out = []
        for _ in range(n):
            if self.pos == len(self.ids):
                self.epoch += 1
                self.pos = 0
            out.append(self.ids[self._order_now()[self.pos]])
            self.pos += 1
        return out


def smooth_weights(progress: float) -> list[float]:
    f = min(1.0, max(0.0, progress))
    raw = [(1.0 - f) * SMOOTH_START[o] + f * SMOOTH_END[o] for o in OBJECTIVES]
    total = sum(raw)
    return [w / total for w in raw]


def build_smooth_joint_schedule(
    pools: dict[str, list[str]],
    n_actions: int = DEFAULT_ACTIONS,
    seed: int = DEFAULT_SEED,
) -> list[dict]:
    """Deterministic deficit-interleaver schedule for smooth_joint (distinct mix & ordering)."""
    streams = {o: IdStream(pools[o], f"exp14_sched2:{seed}:{o}") for o in OBJECTIVES}
    deficits = [0.0] * len(OBJECTIVES)
    rows: list[dict] = []
    for pos in range(n_actions):
        progress = pos / n_actions
        w = smooth_weights(progress)
        for j in range(len(OBJECTIVES)):
            deficits[j] += w[j]
        chosen = max(range(len(OBJECTIVES)), key=lambda j: (deficits[j], -j))
        deficits[chosen] -= 1.0
        obj = OBJECTIVES[chosen]
        ids = streams[obj].take(BATCH_SIZES[obj])
        rows.append({"i": pos, "ids": ids, "objective": obj, "progress": progress})
    return rows


def write_jsonl_with_sha(path: Path, rows: list[dict]) -> str:
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    digest = sha256_bytes(text.encode("utf-8"))
    Path(f"{path}.sha256").write_text(f"{digest}\n", encoding="utf-8")
    return digest


def stage_exp14_schedules(
    source_s1: Path,
    data_root: Path,
    out_dir: Path,
    expected_s1_sha: str | None = EXPECTED_S1_SHA256,
    n_actions: int = DEFAULT_ACTIONS,
    seed: int = DEFAULT_SEED,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_s1 = source_s1.read_bytes()
    s1_sha = sha256_bytes(raw_s1)
    if expected_s1_sha is not None and s1_sha != expected_s1_sha:
        raise ValueError(f"schedule_jr1_9001 sha256 mismatch: {s1_sha} != {expected_s1_sha}")
    s1_dest = out_dir / "schedule_jr1_9001.jsonl"
    s1_dest.write_bytes(raw_s1)
    Path(f"{s1_dest}.sha256").write_text(f"{s1_sha}\n", encoding="utf-8")

    splits = {"pt": "pt/train.jsonl", "sft": "sft/train.jsonl", "dpo": "pref/train.jsonl", "rl": "rl/train.jsonl"}
    pools = {o: read_ids(data_root / rel) for o, rel in splits.items()}
    s2_rows = build_smooth_joint_schedule(pools, n_actions=n_actions, seed=seed)
    s2_dest = out_dir / f"schedule_smooth_joint_{seed}.jsonl"
    s2_sha = write_jsonl_with_sha(s2_dest, s2_rows)

    counts = dict(Counter(r["objective"] for r in s2_rows))
    manifest = {
        "schedule_1": {"path": s1_dest.name, "sha256": s1_sha},
        "schedule_2": {
            "path": s2_dest.name,
            "sha256": s2_sha,
            "seed": seed,
            "total_actions": len(s2_rows),
            "objective_counts": counts,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-s1", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--allow-unpinned-s1", action="store_true")
    a = ap.parse_args(argv)
    exp_sha = None if a.allow_unpinned_s1 else EXPECTED_S1_SHA256
    manifest = stage_exp14_schedules(a.source_s1, a.data_root, a.out_dir, expected_s1_sha=exp_sha)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
