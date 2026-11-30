#!/usr/bin/env python3
"""Build the four frozen Exp 07 replay schedules from Exp 04's schedule_jr1_9001.jsonl."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

EXPECTED_SOURCE_SHA256 = "db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192"
STAGE_ORDER = {"pt": 0, "sft": 1, "dpo": 2, "rl": 3}
ARM_NAMES = (
    "joint_prefix_rl_tail",
    "stage_sorted_rl_pt_replay",
    "rl_first_then_joint_suffix",
    "stage_sorted_const_lr",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> str:
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    path.write_text(text)
    digest = sha256_bytes(text.encode("utf-8"))
    Path(str(path) + ".sha256").write_text(f"{digest}\n")
    return digest


def _reclock(reordered: list[dict], orig: list[dict]) -> list[dict]:
    if len(reordered) != len(orig):
        raise ValueError(f"length mismatch: {len(reordered)} != {len(orig)}")
    return [
        {"i": int(row["i"]), "ids": list(row["ids"]), "objective": str(row["objective"]), "progress": float(orig[pos]["progress"])}
        for pos, row in enumerate(reordered)
    ]


def _multiset_signature(rows: list[dict]) -> Counter[tuple[str, int, tuple]]:
    return Counter((r["objective"], int(r["i"]), tuple(r["ids"])) for r in rows)


def _split_non_rl(orig: list[dict]) -> tuple[list[dict], list[dict]]:
    non_rl = [r for r in orig if r["objective"] != "rl"]
    rl = [r for r in orig if r["objective"] == "rl"]
    return non_rl, rl


def _joint_prefix_rl_tail(orig: list[dict]) -> list[dict]:
    non_rl, rl = _split_non_rl(orig)
    return non_rl + rl


def _rl_first_then_joint_suffix(orig: list[dict]) -> list[dict]:
    non_rl, rl = _split_non_rl(orig)
    return rl + non_rl


def _stage_sorted(orig: list[dict]) -> list[dict]:
    return sorted(orig, key=lambda r: (STAGE_ORDER[r["objective"]], int(r["i"])))


def _sorted_by_objective(orig: list[dict], obj: str) -> list[dict]:
    rows = [r for r in orig if r["objective"] == obj]
    rows.sort(key=lambda r: int(r["i"]))
    return rows


def _interleave_pt_rl_tail(orig: list[dict]) -> list[dict]:
    pt = _sorted_by_objective(orig, "pt")
    sft = _sorted_by_objective(orig, "sft")
    dpo = _sorted_by_objective(orig, "dpo")
    rl = _sorted_by_objective(orig, "rl")
    n_pt_prefix = (3 * len(pt)) // 4
    rem_pt = pt[n_pt_prefix:]
    tail_total = len(rem_pt) + len(rl)
    tail: list[dict] = []
    pt_idx = rl_idx = 0
    for k in range(tail_total):
        if ((k + 1) * len(rem_pt)) // tail_total > (k * len(rem_pt)) // tail_total:
            tail.append(rem_pt[pt_idx])
            pt_idx += 1
        else:
            tail.append(rl[rl_idx])
            rl_idx += 1
    assert pt_idx == len(rem_pt) and rl_idx == len(rl)
    return pt[:n_pt_prefix] + sft + dpo + tail


ARM_BUILDERS = {
    "joint_prefix_rl_tail": _joint_prefix_rl_tail,
    "rl_first_then_joint_suffix": _rl_first_then_joint_suffix,
    "stage_sorted_const_lr": _stage_sorted,
    "stage_sorted_rl_pt_replay": _interleave_pt_rl_tail,
}


def build_arm_rows(orig: list[dict], arm: str) -> list[dict]:
    """Reorder `orig` actions for `arm` while preserving exact microbatch multiset and progress clock."""
    builder = ARM_BUILDERS.get(arm)
    if builder is None:
        raise ValueError(f"unknown arm {arm!r}")
    out = _reclock(builder(orig), orig)
    if _multiset_signature(out) != _multiset_signature(orig):
        raise RuntimeError(f"multiset invariant failed for arm {arm}")
    if [r["progress"] for r in out] != [float(r["progress"]) for r in orig]:
        raise RuntimeError(f"progress clock invariant failed for arm {arm}")
    return out


def build_all(source: Path, out_dir: Path, expected_sha256: str | None = EXPECTED_SOURCE_SHA256) -> dict:
    src_sha = sha256_file(source)
    if expected_sha256 is not None and src_sha != expected_sha256:
        raise ValueError(f"source schedule sha256 mismatch: {src_sha} != {expected_sha256}")
    orig = read_jsonl(source)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source_path": str(source),
        "source_sha256": src_sha,
        "total_actions": len(orig),
        "objective_counts": dict(Counter(r["objective"] for r in orig)),
        "arms": {},
    }
    for arm in ARM_NAMES:
        rows = build_arm_rows(orig, arm)
        p = out_dir / f"schedule_{arm}.jsonl"
        digest = write_jsonl(p, rows)
        manifest["arms"][arm] = {"path": p.name, "sha256": digest, "actions": len(rows), "counts": dict(Counter(r["objective"] for r in rows))}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Exp 07 frozen replay schedules")
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--allow-unpinned-source", action="store_true")
    a = ap.parse_args()
    manifest = build_all(a.source, a.out_dir, expected_sha256=None if a.allow_unpinned_source else EXPECTED_SOURCE_SHA256)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
