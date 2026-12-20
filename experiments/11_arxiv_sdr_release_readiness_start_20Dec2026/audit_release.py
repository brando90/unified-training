#!/usr/bin/env python3
"""Exp 11 release-readiness audit for an arXiv v1 and Stanford Digital Repository (SDR) deposit.

CPU only, standard library only, read-only. It never prints or stores a matched secret: a hit is
reported as (pattern name, file) only.

    python3 audit_release.py                 # audit the repo this script lives in
    python3 audit_release.py --repo PATH     # audit another checkout
    python3 audit_release.py --write         # also write audit_output.json and ITEMS_SHA256SUMS.txt

Checks: file inventory by class; secret patterns (must be 0); cluster, host and account identifiers
(Exp 09 item S4) split by whether the file is a hash-pinned recomputation input; committed per-item
evaluation dumps (AGENTS.md says never commit them; Exp 09 item S2 says exclude generations);
LICENSE; open paper TODOs; release tags.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_SCAN_BYTES = 12_000_000
TEXT_SUFFIX = {".md", ".py", ".sh", ".sbatch", ".tex", ".json", ".jsonl", ".txt", ".bib", ".bbl", ".mdc", ".yaml", ".yml", ".cfg", ".toml", ".log", ".out", ".err"}

# Credential shapes. A hit is a release blocker. Only the pattern name and file are ever reported.
SECRET_PATTERNS = {
    "huggingface_token": r"hf_[A-Za-z0-9]{30,}",
    "openai_style_key": r"sk-[A-Za-z0-9_-]{20,}",
    "github_token": r"(?:ghp|gho|ghs|ghu)_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}",
    "aws_access_key": r"AKIA[0-9A-Z]{16}",
    "google_api_key": r"AIza[0-9A-Za-z_-]{35}",
    "slack_token": r"xox[baprs]-[A-Za-z0-9-]{10,}",
    "private_key_block": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "bearer_token": r"[Bb]earer [A-Za-z0-9._-]{30,}",
}

# Identifiers that Exp 09 item S4 asks to remove or clear before a public deposit.
IDENTIFIER_PATTERNS = {
    "cluster_username_brando9": r"\bbrando9\b",
    "scratch_users_path": r"/scratch/users/",
    "lfs_path": r"/lfs/",
    "dfs_path": r"/dfs/",
    "local_mac_home_path": r"/Users/[A-Za-z0-9._-]+",
    "gmail_address": r"[A-Za-z0-9._%+-]+@gmail\.com",
    "stanford_address": r"[A-Za-z0-9._%+-]+@stanford\.edu",
    "sherlock_host": r"sherlock",
    "snap_host": r"\b(?:skampere\d*|mercury\d+|ampere\d+|hyperturing\d*|iliad\d+)\b",
}

# Files that a hash-pinned recomputation script reads. Rewriting them would break the pins.
PINNED_NAMES = {"cell_summaries_final.json", "cell_metrics.json"}
PINNED_DIR_HINT = ("collected/runs10/", "/eval/full_100/summary.json")


def classify(rel: str) -> str:
    """Return the deposit class of one repository-relative path."""
    p = Path(rel)
    name = p.name
    if name.startswith("items_") and name.endswith(".jsonl"):
        return "item_dump"
    if name == "log.jsonl":
        return "train_log"
    if name in {"receipt.json", "slurm.json", "protocol_config.json"} or name.startswith("receipt"):
        return "receipt"
    if name == "summary.json" or name in PINNED_NAMES:
        return "metrics"
    if "/configs/" in "/" + rel and p.suffix == ".json":
        return "config"
    if p.suffix in {".py", ".sh", ".sbatch"}:
        return "code"
    if p.suffix in {".md", ".tex", ".bib", ".bbl", ".mdc", ".txt"}:
        return "docs"
    if p.suffix in {".pdf", ".png", ".svg"}:
        return "figure_or_pdf"
    return "other"


def is_pinned_input(rel: str) -> bool:
    """True for a file whose sha256 (or a concatenation of such files) a verify script pins."""
    name = Path(rel).name
    if name in PINNED_NAMES:
        return True
    return all(h in rel for h in PINNED_DIR_HINT) and name == "summary.json"


def scan_text(text: str, patterns: dict) -> list:
    """Names of the patterns that occur in text (names only, never the match)."""
    return sorted(name for name, pat in patterns.items() if re.search(pat, text))


def tracked_files(repo: Path) -> list:
    out = subprocess.run(["git", "-C", str(repo), "ls-files", "-z"], check=True, capture_output=True).stdout
    return sorted(x for x in out.decode("utf-8", "replace").split("\0") if x)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit(repo: Path) -> dict:
    files = tracked_files(repo)
    classes = defaultdict(lambda: {"files": 0, "bytes": 0})
    secret_hits = defaultdict(list)
    ident = {k: {"files": 0, "pinned_input_files": 0, "by_class": defaultdict(int)} for k in IDENTIFIER_PATTERNS}
    ident_files = defaultdict(set)
    items, verifier_mentions = [], []
    skipped_large = []
    for rel in files:
        path = repo / rel
        if not path.is_file():
            continue
        size = path.stat().st_size
        cls = classify(rel)
        classes[cls]["files"] += 1
        classes[cls]["bytes"] += size
        if cls == "item_dump":
            items.append((rel, size, sha256_file(path)))
        text = None
        if path.suffix in TEXT_SUFFIX:
            if size > MAX_SCAN_BYTES:
                skipped_large.append(rel)
            else:
                text = path.read_text("utf-8", "replace")
        if text is None:
            continue
        for name in scan_text(text, SECRET_PATTERNS):
            secret_hits[name].append(rel)
        for name in scan_text(text, IDENTIFIER_PATTERNS):
            ident[name]["files"] += 1
            ident[name]["by_class"][cls] += 1
            if is_pinned_input(rel):
                ident[name]["pinned_input_files"] += 1
            ident_files[name].add(rel)
        base = Path(rel).name
        if cls == "code" and ("verify" in base or base.startswith("analyze")) and "items_" in text:
            verifier_mentions.append(rel)
    license_path = repo / "LICENSE"
    license_text = license_path.read_text("utf-8", "replace") if license_path.exists() else ""
    paper = repo / "paper" / "main.tex"
    paper_text = paper.read_text("utf-8", "replace") if paper.exists() else ""
    tags = subprocess.run(["git", "-C", str(repo), "tag", "-l"], capture_output=True, text=True).stdout.split()
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {
        "audited_commit": head,
        "tracked_files": len(files),
        "tracked_bytes": sum(v["bytes"] for v in classes.values()),
        "classes": {k: classes[k] for k in sorted(classes)},
        "secret_hits": {k: sorted(v) for k, v in sorted(secret_hits.items())},
        "secret_hit_total": sum(len(v) for v in secret_hits.values()),
        "identifiers": {k: {"files": v["files"], "pinned_input_files": v["pinned_input_files"],
                            "by_class": dict(sorted(v["by_class"].items()))} for k, v in ident.items()},
        "identifier_files_outside_pinned_and_collected": {
            k: sorted(f for f in v if not is_pinned_input(f) and "/collected/" not in f and "/collect/" not in f)
            for k, v in sorted(ident_files.items())},
        "item_dumps": {"files": len(items), "bytes": sum(s for _, s, _ in items),
                       "read_by_verify_or_analyze_scripts": sorted(verifier_mentions)},
        "license": {"present": license_path.exists(), "bytes": len(license_text.encode()),
                    "sha256": hashlib.sha256(license_text.encode()).hexdigest() if license_text else None,
                    "apache_2_0_text": "Apache License" in license_text and "Version 2.0" in license_text,
                    "named_copyright_holder_line": bool(re.search(r"Copyright\s+(?:\(c\)\s+)?(?:19|20)\d\d", license_text)),
                    "notice_file_present": (repo / "NOTICE").exists()},
        "paper": {"present": paper.exists(), "open_todo_macros": len(re.findall(r"\\todo\{", paper_text)),
                  "date_line": (re.search(r"\\date\{[^}]*\}", paper_text) or [""])[0]},
        "release_tags": tags,
        "skipped_large_text_files": skipped_large,
        "_items_manifest": sorted(items),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=str(HERE.parents[1]))
    ap.add_argument("--write", action="store_true", help="write audit_output.json and ITEMS_SHA256SUMS.txt next to this script")
    args = ap.parse_args()
    repo = Path(args.repo).resolve()
    result = audit(repo)
    manifest = result.pop("_items_manifest")
    summary = json.dumps(result, indent=2, sort_keys=True)
    print(summary)
    if args.write:
        (HERE / "audit_output.json").write_text(summary + "\n")
        (HERE / "ITEMS_SHA256SUMS.txt").write_text("".join(f"{sha}  {rel}\n" for rel, _, sha in manifest))
    return 1 if result["secret_hit_total"] else 0


if __name__ == "__main__":
    sys.exit(main())
