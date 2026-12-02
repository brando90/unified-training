#!/usr/bin/env python3
"""Stage and verify the frozen Exp 08 replay schedules from Exp 04's schedule_jr1_9001.jsonl."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

EXPECTED_SOURCE_SHA256 = "db3c4c6e448d673851dcd1aef0ec6b34d5480b34edb7b6e9be27210d05357192"
EXPECTED_JP_SHA256 = "94891c27ccd2dea076eb47ba03a38e7dd6a664035de9ae364ad1b18d82d58ae6"
EXPECTED_COUNTS = {"pt": 352, "sft": 326, "dpo": 200, "rl": 401}
EXPECTED_ACTIONS = 1279


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> str:
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    digest = sha256_bytes(text.encode("utf-8"))
    Path(f"{path}.sha256").write_text(f"{digest}\n", encoding="utf-8")
    return digest


def copy_raw_schedule(source: Path, dest: Path) -> str:
    raw = source.read_bytes()
    dest.write_bytes(raw)
    digest = sha256_bytes(raw)
    Path(f"{dest}.sha256").write_text(f"{digest}\n", encoding="utf-8")
    return digest


def _reclock(reordered: list[dict], orig: list[dict]) -> list[dict]:
    if len(reordered) != len(orig):
        raise ValueError(f"length mismatch: {len(reordered)} != {len(orig)}")
    return [
        {
            "i": int(row["i"]),
            "ids": list(row["ids"]),
            "objective": str(row["objective"]),
            "progress": float(orig[pos]["progress"]),
        }
        for pos, row in enumerate(reordered)
    ]


def _multiset_signature(rows: list[dict]) -> Counter[tuple[str, int, tuple]]:
    return Counter((r["objective"], int(r["i"]), tuple(r["ids"])) for r in rows)


def build_joint_prefix_rl_tail(orig: list[dict]) -> list[dict]:
    """Place all non-RL actions in original relative order first, followed by all RL actions last."""
    non_rl = [r for r in orig if r["objective"] != "rl"]
    rl = [r for r in orig if r["objective"] == "rl"]
    out = _reclock(non_rl + rl, orig)
    if _multiset_signature(out) != _multiset_signature(orig):
        raise RuntimeError("multiset invariant failed for joint_prefix_rl_tail")
    if [r["progress"] for r in out] != [float(r["progress"]) for r in orig]:
        raise RuntimeError("progress clock invariant failed for joint_prefix_rl_tail")
    return out


def _verify_source_pin(src_sha: str, orig: list[dict], exp_src: str | None) -> None:
    if exp_src is None:
        return
    if src_sha != exp_src:
        raise ValueError(f"source schedule sha256 mismatch: {src_sha} != {exp_src}")
    counts = dict(Counter(r["objective"] for r in orig))
    if len(orig) != EXPECTED_ACTIONS or counts != EXPECTED_COUNTS:
        raise ValueError(f"unexpected source counts: len={len(orig)} counts={counts}")


def _verify_jp_pin(jp_sha: str, exp_jp: str | None, existing_jp: Path | None) -> None:
    if exp_jp is not None and jp_sha != exp_jp:
        raise ValueError(f"joint_prefix_rl_tail sha256 mismatch: {jp_sha} != {exp_jp}")
    if existing_jp is not None and existing_jp.exists():
        got_existing = sha256_file(existing_jp)
        if got_existing != jp_sha:
            raise ValueError(f"existing Exp 07 schedule mismatch: {got_existing} != {jp_sha}")


def stage_schedules(
    source: Path,
    out_dir: Path,
    expected_source_sha256: str | None = EXPECTED_SOURCE_SHA256,
    expected_jp_sha256: str | None = EXPECTED_JP_SHA256,
    existing_jp: Path | None = None,
) -> dict:
    """Copy raw schedule_jr1_9001.jsonl and build schedule_joint_prefix_rl_tail.jsonl with hash checks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    orig = read_jsonl(source)
    src_copy = out_dir / "schedule_jr1_9001.jsonl"
    src_sha = copy_raw_schedule(source, src_copy)
    jp_rows = build_joint_prefix_rl_tail(orig)
    jp_path = out_dir / "schedule_joint_prefix_rl_tail.jsonl"
    jp_sha = write_jsonl(jp_path, jp_rows)
    _verify_source_pin(src_sha, orig, expected_source_sha256)
    _verify_jp_pin(jp_sha, expected_jp_sha256, existing_jp)
    counts = dict(Counter(r["objective"] for r in orig))
    manifest = {
        "source_path": str(source),
        "source_sha256": src_sha,
        "total_actions": len(orig),
        "objective_counts": counts,
        "arms": {
            "interleaved": {"path": src_copy.name, "order": "interleaved", "sha256": src_sha, "actions": len(orig)},
            "stage_sorted": {"path": src_copy.name, "order": "stage_sorted", "sha256": src_sha, "actions": len(orig)},
            "joint_prefix_rl_tail": {"path": jp_path.name, "order": "interleaved", "sha256": jp_sha, "actions": len(jp_rows)},
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage and verify Exp 08 frozen replay schedules")
    ap.add_argument("--source", type=Path, required=True, help="Path to runs/04/schedule_jr1_9001.jsonl")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output schedule directory ($EXP08_ROOT/schedules)")
    ap.add_argument("--existing-jp", type=Path, default=None, help="Optional Exp 07 schedule_joint_prefix_rl_tail.jsonl to cross-check")
    ap.add_argument("--allow-unpinned-source", action="store_true", help="Allow synthetic schedules in unit tests")
    a = ap.parse_args(argv)
    exp_src = None if a.allow_unpinned_source else EXPECTED_SOURCE_SHA256
    exp_jp = None if a.allow_unpinned_source else EXPECTED_JP_SHA256
    manifest = stage_schedules(a.source, a.out_dir, exp_src, exp_jp, a.existing_jp)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
