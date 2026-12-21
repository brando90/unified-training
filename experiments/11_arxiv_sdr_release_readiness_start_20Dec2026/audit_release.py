#!/usr/bin/env python3
"""Exp 11 release-readiness audit for an arXiv v1 and Stanford Digital Repository (SDR) deposit (v2, 12-20-2026).

CPU only, standard library only, read-only. It never prints or stores a matched secret: a hit is
reported as (pattern name, file) only.

    python3 audit_release.py                 # audit HEAD of the repo this script lives in (git object database)
    python3 audit_release.py --rev REV       # audit another revision; the resolved commit SHA is recorded
    python3 audit_release.py --tree          # audit the files on disk (needs no git; also the mode for an exported deposit)
    python3 audit_release.py --repo PATH     # another checkout or an unpacked deposit
    python3 audit_release.py --write         # also write audit_output.json and ITEMS_SHA256SUMS.txt

Exit status: 0 complete scan and no credential shape; 1 a credential shape matched; 2 the scan was
incomplete (an unreadable or oversized file) and no credential shape matched.

Checks: file inventory by class; credential shapes (must be 0); cluster, host, account and third-party
identifiers (Exp 09 item S4), in file contents, in file names and inside .tgz/.tar/.zip archives, split by
whether the file is a hash-pinned recomputation input; committed per-item evaluation dumps (AGENTS.md says
never commit them; Exp 09 item S2 says exclude generations); LICENSE; open paper TODOs; release tags.
Text is detected from the bytes (no NUL in the first 8 KB), not from the file suffix. Binary files such as
PDF and PNG are scanned as raw bytes only, so compressed streams are not decoded (see LIMITATIONS).
"""
import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_SCAN_BYTES = 64_000_000
MAX_MEMBER_BYTES = 32_000_000
ARCHIVE_SUFFIXES = (".tgz", ".tar.gz", ".tar", ".zip")
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}  # directory-walk mode only
PATH_SCAN_SKIP = {"sherlock_mention"}  # directory names such as jr1/<cluster>/ legitimately name the target cluster

LIMITATIONS = [
    "PDF and PNG files are scanned as raw bytes only: compressed streams are not decoded.",
    "Third-party identifiers are found only by the listed idioms (a possessive user name before job/process/run, a scheduler listing header); other people's names are not recognised.",
    "Names, affiliations and the content of images are not checked; a pattern miss is not proof of absence.",
]

# Credential shapes. A hit is a release blocker. Only the pattern name and file are ever reported.
# (Fragments are joined where a pattern's own source text would otherwise match the pattern.)
SECRET_PATTERNS = {
    "huggingface_token": r"hf_[A-Za-z0-9]{30,}",
    "openai_style_key": r"sk-[A-Za-z0-9_-]{20,}",
    "github_token": r"(?:ghp|gho|ghs|ghu|ghr)_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}",
    "aws_access_key": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "google_api_key": r"AIza[0-9A-Za-z_-]{35}",
    "slack_token": r"xox[baprs]-[A-Za-z0-9-]{10,}",
    "slack_webhook": r"https://hooks\.slack\.com/services/[A-Za-z0-9/]{20,}",
    "private_key_block": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "bearer_token": r"(?i)\bbearer [A-Za-z0-9._~+/=-]{30,}",
    "jwt": r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
    "secret_assignment": r"(?i)\b(?:api[_-]?key|secret|passwd|password|token)\b\s*[:=]\s*['\"][A-Za-z0-9_+/=-]{16,}['\"]",
}

# Identifiers that Exp 09 item S4 asks to remove or clear before a public deposit.
IDENTIFIER_PATTERNS = {
    "cluster_username_brando9": r"\bbrando" r"9\b",
    "scratch_users_path": r"/scratch/" r"users/",
    "home_users_path": r"/home/" r"users/",
    "lfs_path": r"/l" r"fs/",
    "dfs_path": r"/d" r"fs/",
    "local_mac_home_path": r"/Users/[A-Za-z0-9._-]+",
    "gmail_address": r"[A-Za-z0-9._%+-]+@gmail\.com",
    "stanford_address": r"[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)*stanford\.edu",
    "sherlock_mention": r"(?i)sher" r"lock",
    "sherlock_node_name": r"\bsh\d{2}-[a-z0-9]{3,6}(?:\.int)?\b",
    "snap_host": r"\b(?:sk" r"ampere\d*|mercury\d+|ampere\d+|hyper" r"turing\d*|iliad\d+)\b",
    "other_users_job": r"\b(?!(?:user|owner|other|someone|another|their|admin|that|this|supervisor|worker|child|parent|master|server|client|runner|scheduler|controller|trainer|people|person|persons|everyone|anyone|nobody|somebody|team|group|lab|department)'s)[a-z][a-z0-9]{3,11}'s (?:job|process|run)\b",
    "scheduler_listing": r"\bJOBID\s+(?:PARTITION\s+)?NAME\s+(?:USER\s+)?(?:STATE|ST)\b",
    "agent_session_id": r"(?<![A-Za-z0-9])[A-Za-z]+_cxd_[0-9a-f]{8}(?![0-9a-f])",
    "google_drive_link": r"https://docs\.google\.com/(?:document|presentation|spreadsheets)/d/[A-Za-z0-9_-]{20,}",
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
    if rel.endswith(ARCHIVE_SUFFIXES):
        return "archive"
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


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_binary(data: bytes) -> bool:
    """Same heuristic git uses: a NUL byte in the first 8 KB."""
    return b"\0" in data[:8192]


def decode(data: bytes, binary: bool) -> str:
    return data.decode("latin-1") if binary else data.decode("utf-8", "replace")


def archive_members(rel: str, data: bytes):
    """Yield (label, text) for the names, owners and contents of a tar or zip archive held in memory (nothing is extracted)."""
    if rel.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for info in zf.infolist():
                label = f"{rel}!{info.filename}"
                yield label, info.filename
                if not info.is_dir() and info.file_size <= MAX_MEMBER_BYTES:
                    raw = zf.read(info)
                    yield label, decode(raw, is_binary(raw))
        return
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tf:
        for m in tf:
            label = f"{rel}!{m.name}"
            yield label, f"{m.name} {m.uname} {m.gname}"
            if m.isfile() and m.size <= MAX_MEMBER_BYTES:
                fh = tf.extractfile(m)
                if fh is not None:
                    raw = fh.read()
                    yield label, decode(raw, is_binary(raw))


class GitRevSource:
    """The blobs of one commit, read from the git object database (the working tree and the index are ignored)."""
    kind = "git-rev"

    def __init__(self, repo: Path, rev: str):
        self.repo = repo
        self.sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", rev + "^{commit}"],
                                  check=True, capture_output=True, text=True).stdout.strip()
        out = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", "-z", "--long", self.sha],
                             check=True, capture_output=True).stdout
        self.entries = []
        for rec in out.decode("utf-8", "replace").split("\0"):
            if not rec:
                continue
            meta, path = rec.split("\t", 1)
            _mode, typ, _oid, size = meta.split()
            if typ == "blob":
                self.entries.append((path, int(size)))
        self.entries.sort()
        self._proc = subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def read(self, rel: str) -> bytes:
        self._proc.stdin.write(f"{self.sha}:{rel}\n".encode("utf-8"))
        self._proc.stdin.flush()
        header = self._proc.stdout.readline().split()
        if len(header) < 3 or header[1] != b"blob":
            raise OSError(f"cannot read blob {rel}")
        data = self._proc.stdout.read(int(header[2]))
        self._proc.stdout.read(1)
        return data

    def close(self):
        self._proc.stdin.close()
        self._proc.wait()

    def extra(self) -> dict:
        dirty = subprocess.run(["git", "-C", str(self.repo), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        date = subprocess.run(["git", "-C", str(self.repo), "show", "-s", "--format=%cI", self.sha], capture_output=True, text=True).stdout.strip()
        tags = subprocess.run(["git", "-C", str(self.repo), "tag", "-l"], capture_output=True, text=True).stdout.split()
        return {"worktree_dirty": bool(dirty), "audited_commit_date": date, "release_tags": tags}


class DirSource:
    """The regular files under a directory (for an exported deposit or a checkout without .git)."""
    kind = "directory"
    sha = None

    def __init__(self, root: Path):
        self.root = root
        self.entries = []
        for p in sorted(root.rglob("*")):
            rel = p.relative_to(root)
            if any(part in SKIP_DIRS for part in rel.parts) or p.is_symlink() or not p.is_file():
                continue
            self.entries.append((rel.as_posix(), p.stat().st_size))

    def read(self, rel: str) -> bytes:
        return (self.root / rel).read_bytes()

    def close(self):
        pass

    def extra(self) -> dict:
        return {"worktree_dirty": None, "audited_commit_date": None, "release_tags": []}


def open_source(repo: Path, rev: str = "HEAD", tree: bool = False):
    if not tree and (repo / ".git").exists():
        return GitRevSource(repo, rev)
    return DirSource(repo)


def audit(repo: Path, rev: str = "HEAD", tree: bool = False) -> dict:
    src = open_source(repo, rev, tree)
    try:
        return _audit(src)
    finally:
        src.close()


def _audit(src) -> dict:
    classes = defaultdict(lambda: {"files": 0, "bytes": 0})
    secret_hits = defaultdict(set)
    ident = {k: {"files": 0, "pinned_input_files": 0, "by_class": defaultdict(int)} for k in IDENTIFIER_PATTERNS}
    ident_files = defaultdict(set)
    ident_paths = defaultdict(list)
    archive_hits = {k: {"archive_files": set(), "members": set()} for k in IDENTIFIER_PATTERNS}
    items, verifier_mentions, skipped, binary_raw = [], [], [], []
    text_files = archive_files = archive_members_scanned = 0
    schema = {"with_generated_text": {"files": 0, "records": 0}, "with_gold": {"files": 0, "records": 0}, "records": 0}
    contents = {}
    for rel, size in src.entries:
        cls = classify(rel)
        classes[cls]["files"] += 1
        classes[cls]["bytes"] += size
        for name in scan_text(rel, {k: v for k, v in IDENTIFIER_PATTERNS.items() if k not in PATH_SCAN_SKIP}):
            ident_paths[name].append(rel)
        if size > MAX_SCAN_BYTES:
            skipped.append({"path": rel, "reason": f"larger than the {MAX_SCAN_BYTES}-byte scan limit", "bytes": size})
            continue
        try:
            data = src.read(rel)
        except OSError as exc:
            skipped.append({"path": rel, "reason": f"unreadable: {exc}"})
            continue
        if rel in ("LICENSE", "NOTICE", "paper/main.tex"):
            contents[rel] = data.decode("utf-8", "replace")
        if cls == "item_dump":
            items.append((rel, size, sha256_bytes(data)))
            records = data.count(b"\n")
            schema["records"] += records
            try:
                keys = set(json.loads(data.split(b"\n", 1)[0]))
            except ValueError:
                keys = set()
            for label, key in (("with_generated_text", "text"), ("with_gold", "gold")):
                if key in keys:
                    schema[label]["files"] += 1
                    schema[label]["records"] += records
        binary = is_binary(data)
        pieces = []
        if cls == "archive":
            try:
                pieces = list(archive_members(rel, data))
                archive_files += 1
                archive_members_scanned += len({label for label, _ in pieces})
            except (tarfile.TarError, zipfile.BadZipFile, EOFError, OSError, ValueError) as exc:
                skipped.append({"path": rel, "reason": f"archive not readable: {type(exc).__name__}"})
                continue
        else:
            pieces = [(rel, decode(data, binary))]
            if binary:
                binary_raw.append(rel)
            else:
                text_files += 1
        found_secret, found_ident = set(), set()
        for label, text in pieces:
            for name in scan_text(text, SECRET_PATTERNS):
                found_secret.add(name)
            for name in scan_text(text, IDENTIFIER_PATTERNS):
                found_ident.add(name)
                if cls == "archive":
                    archive_hits[name]["members"].add(label)
                    archive_hits[name]["archive_files"].add(rel)
        for name in found_secret:
            secret_hits[name].add(rel)
        for name in found_ident:
            ident[name]["files"] += 1
            ident[name]["by_class"][cls] += 1
            if is_pinned_input(rel):
                ident[name]["pinned_input_files"] += 1
            ident_files[name].add(rel)
        base = Path(rel).name
        if cls == "code" and ("verify" in base or base.startswith("analyze")) and not binary and "items_" in decode(data, False):
            verifier_mentions.append(rel)
    lic = contents.get("LICENSE", "")
    notice = contents.get("NOTICE", "")
    paper_text = contents.get("paper/main.tex", "")
    extra = src.extra()
    return {
        "source": {"kind": src.kind, "rev": src.sha},
        "audited_commit": src.sha,
        "audited_commit_date": extra["audited_commit_date"],
        "worktree_dirty": extra["worktree_dirty"],
        "tracked_files": len(src.entries),
        "tracked_bytes": sum(v["bytes"] for v in classes.values()),
        "classes": {k: classes[k] for k in sorted(classes)},
        "scan": {"text_files": text_files, "binary_raw_files": len(binary_raw), "binary_raw_paths": sorted(binary_raw),
                 "archives": {"files": archive_files, "members": archive_members_scanned},
                 "skipped": skipped, "complete": not skipped, "limitations": LIMITATIONS},
        "secret_hits": {k: sorted(v) for k, v in sorted(secret_hits.items())},
        "secret_hit_total": sum(len(v) for v in secret_hits.values()),
        "identifiers": {k: {"files": v["files"], "pinned_input_files": v["pinned_input_files"],
                            "by_class": dict(sorted(v["by_class"].items()))} for k, v in ident.items()},
        "identifiers_in_archives": {k: {"archive_files": len(v["archive_files"]), "members": len(v["members"])}
                                    for k, v in archive_hits.items() if v["members"]},
        "identifiers_in_paths": {k: sorted(v) for k, v in sorted(ident_paths.items())},
        "identifier_files_outside_pinned_and_collected": {
            k: sorted(f for f in v if not is_pinned_input(f) and "/collected/" not in f and "/collect/" not in f)
            for k, v in sorted(ident_files.items())},
        "item_dumps": {"files": len(items), "bytes": sum(s for _, s, _ in items), **schema,
                       "read_by_verify_or_analyze_scripts": sorted(verifier_mentions)},
        "license": {"present": "LICENSE" in contents, "bytes": len(lic.encode()),
                    "sha256": hashlib.sha256(lic.encode()).hexdigest() if lic else None,
                    "apache_2_0_text": "Apache License" in lic and "Version 2.0" in lic,
                    "named_copyright_holder_line": bool(re.search(r"Copyright\s+(?:\(c\)\s+)?(?:19|20)\d\d", lic)),
                    "notice_file_present": any(p == "NOTICE" for p, _ in src.entries),
                    "notice_copyright_line": bool(re.search(r"Copyright\s+(?:\(c\)\s+)?(?:19|20)\d\d\s+\S", notice)),
                    "cc_by_4_0_declared": bool(re.search(r"CC[ -]BY[ -]4\.0|Creative Commons Attribution 4\.0", notice))},
        "paper": {"present": "paper/main.tex" in contents, "open_todo_macros": len(re.findall(r"\\todo\{", paper_text)),
                  "date_line": (re.search(r"\\date\{[^}]*\}", paper_text) or [""])[0]},
        "release_tags": extra["release_tags"],
        "_items_manifest": sorted(items),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=str(HERE.parents[1]))
    ap.add_argument("--rev", default="HEAD", help="git revision to audit (default HEAD); the resolved SHA is recorded")
    ap.add_argument("--tree", action="store_true", help="audit the files on disk instead of a git revision (automatic without .git)")
    ap.add_argument("--write", action="store_true", help="write audit_output.json (and ITEMS_SHA256SUMS.txt when the revision still holds item dumps) next to this script")
    args = ap.parse_args(argv)
    result = audit(Path(args.repo).resolve(), rev=args.rev, tree=args.tree)
    manifest = result.pop("_items_manifest")
    summary = json.dumps(result, indent=2, sort_keys=True)
    print(summary)
    if args.write:
        (HERE / "audit_output.json").write_text(summary + "\n")
        if manifest:
            (HERE / "ITEMS_SHA256SUMS.txt").write_text("".join(f"{sha}  {rel}\n" for rel, _, sha in manifest))
        else:
            print("note: no item dumps in this revision; the existing ITEMS_SHA256SUMS.txt (archived items) is left unchanged", file=sys.stderr)
    if result["secret_hit_total"]:
        return 1
    return 0 if result["scan"]["complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
