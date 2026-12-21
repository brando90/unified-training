"""Deterministic unit tests for audit_release.py (synthetic inputs only; no network, no GPU).

    cd experiments/11_arxiv_sdr_release_readiness_start_20Dec2026 && python3 -m pytest -q test_audit_release.py

Every fixture that looks like a credential or an identifier is assembled at run time, so no scanner sees a literal.
"""
import io
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

import audit_release as ar


def git(d, *a):
    return subprocess.run(["git", "-C", str(d), *a], check=True, capture_output=True, text=True).stdout.strip()


def make_repo(d):
    git(d, "init", "-q")
    git(d, "config", "user.email", "t@example.invalid")
    git(d, "config", "user.name", "t")


def commit_all(d, msg="t"):
    git(d, "add", "-A")
    git(d, "commit", "-qm", msg)
    return git(d, "rev-parse", "HEAD")


def test_classify_covers_deposit_classes():
    c = ar.classify
    assert c("experiments/10_x/collected/runs10/a/eval/full_100/items_gsm8k.jsonl") == "item_dump"
    assert c("experiments/10_x/collected/runs10/a/log.jsonl") == "train_log"
    assert c("experiments/10_x/collected/runs10/a/receipt.json") == "receipt"
    assert c("experiments/10_x/collected/runs10/a/eval/full_100/summary.json") == "metrics"
    assert c("experiments/08_x/collect/cell_metrics.json") == "metrics"
    assert c("experiments/10_x/configs/seq5e6.json") == "config"
    assert c("experiments/05_x/results_final/p05_results.tgz") == "archive"
    assert c("paper/verify_paper_numbers.py") == "code"
    assert c("paper/main.tex") == "docs"
    assert c("paper/main.pdf") == "figure_or_pdf"


def test_pinned_inputs_are_only_the_hash_pinned_files():
    assert ar.is_pinned_input("experiments/08_x/collect/cell_metrics.json")
    assert ar.is_pinned_input("experiments/10_x/collected/runs10/c1/eval/full_100/summary.json")
    assert not ar.is_pinned_input("experiments/10_x/collected/runs10/c1/eval/lc_050/summary.json")
    assert not ar.is_pinned_input("experiments/10_x/collected/runs10/c1/receipt.json")


def test_secret_patterns_fire_on_shapes_and_not_on_prose():
    fake = "token=" + "hf_" + "a" * 34
    assert ar.scan_text(fake, ar.SECRET_PATTERNS) == ["huggingface_token"]
    header = "-----BEGIN " + "OPENSSH PRIVATE" + " KEY-----"  # built at run time so no scanner sees a literal key header
    assert ar.scan_text(header, ar.SECRET_PATTERNS) == ["private_key_block"]
    assert ar.scan_text("The hf_ prefix and sk-learn are just words.", ar.SECRET_PATTERNS) == []


def test_secret_patterns_cover_the_shapes_the_first_audit_missed():
    cases = {
        "aws_access_key": "ASIA" + "ABCDEFGHIJKLMNOP",
        "github_token": "ghr_" + "a" * 36,
        "bearer_token": "BEARER " + "a1b2c3d4e5" * 4,
        "jwt": "eyJ" + "hbGciOiJIUzI1NiJ9" + ".eyJ" + "zdWIiOiIxMjM0NTY3ODkw" + ".abc" + "DEF123456ghi",
        "slack_webhook": "https://hooks." + "slack.com/services/" + "T0123456/B0123456/abcdefghij",
        "secret_assignment": "pass" + "word = '" + "Abcd1234Efgh5678Ijkl" + "'",
    }
    for name, sample in cases.items():
        assert name in ar.scan_text("x " + sample + " y", ar.SECRET_PATTERNS), name
    assert ar.scan_text("password = get_password(user)  # no literal secret", ar.SECRET_PATTERNS) == []


def test_identifier_patterns():
    hits = ar.scan_text("run on /scratch/" + "users/someone and /l" + "fs/skam" + "pere2/0/x; mail a.b@" + "gmail.com", ar.IDENTIFIER_PATTERNS)
    assert {"scratch_users_path", "lfs_path", "gmail_address", "snap_host"} <= set(hits)
    assert "snap_host" not in ar.scan_text("deep vision models and mercury poisoning", ar.IDENTIFIER_PATTERNS)
    assert ar.scan_text("plain prose with no identifiers", ar.IDENTIFIER_PATTERNS) == []


def test_identifier_patterns_cover_the_shapes_the_first_audit_missed():
    cases = {
        "sherlock_mention": "ran on Sher" + "lock",                      # the first audit was case-sensitive
        "sherlock_node_name": "node sh04-" + "01n01.int",
        "stanford_address": "someone@login." + "sherlock.stanford.edu",   # subdomain mail address
        "home_users_path": "/home/" + "users/someone/work",
        "other_users_job": "GPU 3 was taken by " + "jdoe99's job",
        "scheduler_listing": "      JOBID         NAME    STATE       TIME     NODELIST(REASON)",
        "agent_session_id": "CKPT_MASTER_tmuxnone_" + "cxd_deadbeef.md",
        "google_drive_link": "https://docs.google." + "com/document/d/" + "1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789",
        "cluster_username_brando9": "user bran" + "do9 logged in",
    }
    for name, sample in cases.items():
        assert name in ar.scan_text(sample, ar.IDENTIFIER_PATTERNS), name
    assert "other_users_job" not in ar.scan_text("the user's job, the supervisor's process, people's job and that's run twice", ar.IDENTIFIER_PATTERNS)
    assert "scheduler_listing" in ar.scan_text("JOBID PARTITION   NAME  USER ST", ar.IDENTIFIER_PATTERNS)


def test_audit_on_a_throwaway_repo_counts_items_and_blocks_on_secrets():
    with tempfile.TemporaryDirectory() as d:
        repo = Path(d)
        make_repo(d)
        (repo / "LICENSE").write_text("Apache License\nVersion 2.0\nCopyright [yyyy] [name of copyright owner]\n")
        (repo / "paper").mkdir()
        (repo / "paper" / "main.tex").write_text("\\date{Draft}\n\\todo{a}\\todo{b}\n")
        (repo / "e" / "eval").mkdir(parents=True)
        (repo / "e" / "eval" / "items_gsm8k.jsonl").write_text('{"id": 1, "gold": "3", "text": "x"}\n{"id": 2, "gold": "4", "text": "y"}\n')
        (repo / "e" / "eval" / "items_arc_easy.jsonl").write_text('{"id": 1, "gold": 2}\n')
        (repo / "e" / "notes.md").write_text("see /scratch/" + "users/x and hf_" + "b" * 34 + "\n")
        sha = commit_all(d)
        r = ar.audit(repo)
        assert r["tracked_files"] == 5 and r["audited_commit"] == sha and r["source"]["kind"] == "git-rev"
        assert r["item_dumps"]["files"] == 2 and r["item_dumps"]["records"] == 3
        assert r["item_dumps"]["with_generated_text"] == {"files": 1, "records": 2}
        assert r["item_dumps"]["with_gold"] == {"files": 2, "records": 3}
        assert r["item_dumps"]["read_by_verify_or_analyze_scripts"] == []
        assert r["secret_hit_total"] == 1 and r["secret_hits"] == {"huggingface_token": ["e/notes.md"]}
        assert r["identifiers"]["scratch_users_path"]["files"] == 1
        assert r["paper"]["open_todo_macros"] == 2
        assert r["license"]["apache_2_0_text"] and not r["license"]["named_copyright_holder_line"]
        assert not r["license"]["notice_file_present"] and not r["license"]["notice_copyright_line"] and not r["license"]["cc_by_4_0_declared"]
        assert r["scan"]["complete"] and "hf_" + "b" * 34 not in json.dumps(r)


def test_git_mode_audits_the_commit_not_the_working_tree():
    with tempfile.TemporaryDirectory() as d:
        repo = Path(d)
        make_repo(d)
        (repo / "a.md").write_text("clean\n")
        sha1 = commit_all(d)
        (repo / "b.md").write_text("see /scratch/" + "users/x\n")          # uncommitted: must not be counted
        (repo / "a.md").write_text("changed but uncommitted /scratch/" + "users/y\n")
        r = ar.audit(repo)
        assert r["audited_commit"] == sha1 and r["tracked_files"] == 1
        assert r["identifiers"]["scratch_users_path"]["files"] == 0 and r["worktree_dirty"] is True
        assert ar.audit(repo, tree=True)["identifiers"]["scratch_users_path"]["files"] == 2  # directory mode sees the disk
        sha2 = commit_all(d, "t2")
        assert ar.audit(repo, rev=sha1)["identifiers"]["scratch_users_path"]["files"] == 0
        assert ar.audit(repo, rev=sha2)["identifiers"]["scratch_users_path"]["files"] == 2


def test_directory_mode_runs_without_git_and_ignores_cache_dirs():
    with tempfile.TemporaryDirectory() as d:
        repo = Path(d)
        (repo / "x").mkdir()
        (repo / "x" / "n.md").write_text("mail a.b@" + "gmail.com\n")
        (repo / ".pytest_cache").mkdir()
        (repo / ".pytest_cache" / "v").write_text("a.b@" + "gmail.com\n")
        r = ar.audit(repo)  # no .git: falls back to the directory walk
        assert r["source"] == {"kind": "directory", "rev": None} and r["audited_commit"] is None
        assert r["tracked_files"] == 1 and r["identifiers"]["gmail_address"]["files"] == 1


def test_text_is_detected_by_content_not_by_suffix():
    with tempfile.TemporaryDirectory() as d:
        repo = Path(d)
        make_repo(d)
        (repo / "SHA256SUMS").write_text("key " + "hf_" + "c" * 34 + "\n")      # no suffix at all
        (repo / "table.csv").write_text("who\nbran" + "do9\n")                   # suffix absent from the old allow-list
        (repo / "blob.bin").write_bytes(b"\0\1\2 contact a.b@" + b"gmail.com \0")      # binary: raw-byte scan
        commit_all(d)
        r = ar.audit(repo)
        assert r["secret_hits"] == {"huggingface_token": ["SHA256SUMS"]}
        assert r["identifiers"]["cluster_username_brando9"]["files"] == 1
        assert r["identifiers"]["gmail_address"]["files"] == 1
        assert r["scan"]["binary_raw_paths"] == ["blob.bin"] and r["scan"]["text_files"] == 2


def test_archive_members_names_and_owners_are_scanned():
    with tempfile.TemporaryDirectory() as d:
        repo = Path(d)
        make_repo(d)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            body = b"path /scratch/" + b"users/x\n"
            info = tarfile.TarInfo("results/a.txt")
            info.size = len(body)
            info.uname = "bran" + "do9"
            tf.addfile(info, io.BytesIO(body))
        (repo / "r.tgz").write_bytes(buf.getvalue())
        commit_all(d)
        r = ar.audit(repo)
        assert r["classes"]["archive"]["files"] == 1 and r["scan"]["archives"] == {"files": 1, "members": 1}
        assert r["identifiers"]["scratch_users_path"]["files"] == 1
        assert r["identifiers"]["cluster_username_brando9"]["files"] == 1       # from the tar owner field
        assert r["identifiers_in_archives"]["scratch_users_path"] == {"archive_files": 1, "members": 1}


def test_paths_are_scanned_and_skipped_files_make_the_scan_incomplete():
    with tempfile.TemporaryDirectory() as d:
        repo = Path(d)
        make_repo(d)
        (repo / "CKPT_MASTER_tmuxnone_cxd_deadbeef.md").write_text("x\n")
        (repo / "big.txt").write_text("y" * 50)
        commit_all(d)
        old = ar.MAX_SCAN_BYTES
        ar.MAX_SCAN_BYTES = 10
        try:
            r = ar.audit(repo)
            assert not r["scan"]["complete"] and {s["path"] for s in r["scan"]["skipped"]} == {"big.txt"}
        finally:
            ar.MAX_SCAN_BYTES = old
        r = ar.audit(repo)
        assert r["scan"]["complete"] and r["identifiers_in_paths"]["agent_session_id"] == ["CKPT_MASTER_tmuxnone_cxd_deadbeef.md"]


def test_exit_status_distinguishes_clean_secret_and_incomplete(capsys):
    with tempfile.TemporaryDirectory() as d:
        repo = Path(d)
        make_repo(d)
        (repo / "a.md").write_text("clean\n")
        commit_all(d)
        assert ar.main(["--repo", d]) == 0
        old = ar.MAX_SCAN_BYTES
        ar.MAX_SCAN_BYTES = 1
        try:
            assert ar.main(["--repo", d]) == 2
        finally:
            ar.MAX_SCAN_BYTES = old
        (repo / "b.md").write_text("k " + "hf_" + "d" * 34 + "\n")
        commit_all(d, "t2")
        assert ar.main(["--repo", d]) == 1
        assert "hf_" + "d" * 34 not in capsys.readouterr().out


def test_notice_file_is_read_for_holder_and_cc_by_declaration():
    with tempfile.TemporaryDirectory() as d:
        repo = Path(d)
        make_repo(d)
        (repo / "LICENSE").write_text("Apache License\nVersion 2.0\nCopyright [yyyy] [name of copyright owner]\n")
        (repo / "NOTICE").write_text("proj\nCopyright 2026 Jane Doe\nPaper text under CC BY 4.0.\n")
        commit_all(d)
        lic = ar.audit(repo)["license"]
        assert lic["notice_file_present"] and lic["notice_copyright_line"] and lic["cc_by_4_0_declared"]
        assert not lic["named_copyright_holder_line"]


def test_write_keeps_the_archived_items_manifest_when_a_revision_has_no_item_dumps(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    make_repo(str(repo))
    (repo / "a.txt").write_text("x\n")
    commit_all(str(repo))
    monkeypatch.setattr(ar, "HERE", tmp_path)
    (tmp_path / "ITEMS_SHA256SUMS.txt").write_text("keepme\n")
    assert ar.main(["--repo", str(repo), "--write"]) == 0
    assert (tmp_path / "ITEMS_SHA256SUMS.txt").read_text() == "keepme\n"
    assert (tmp_path / "audit_output.json").exists()
