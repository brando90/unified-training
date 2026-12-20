"""Deterministic unit tests for audit_release.py (synthetic inputs only; no network, no GPU).

    cd experiments/11_arxiv_sdr_release_readiness_start_20Dec2026 && python3 -m pytest -q test_audit_release.py
"""
import subprocess
import tempfile
from pathlib import Path

import audit_release as ar


def test_classify_covers_deposit_classes():
    c = ar.classify
    assert c("experiments/10_x/collected/runs10/a/eval/full_100/items_gsm8k.jsonl") == "item_dump"
    assert c("experiments/10_x/collected/runs10/a/log.jsonl") == "train_log"
    assert c("experiments/10_x/collected/runs10/a/receipt.json") == "receipt"
    assert c("experiments/10_x/collected/runs10/a/eval/full_100/summary.json") == "metrics"
    assert c("experiments/08_x/collect/cell_metrics.json") == "metrics"
    assert c("experiments/10_x/configs/seq5e6.json") == "config"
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


def test_identifier_patterns():
    hits = ar.scan_text("run on /scratch/users/someone and /lfs/skampere2/0/x; mail a.b@gmail.com", ar.IDENTIFIER_PATTERNS)
    assert {"scratch_users_path", "lfs_path", "gmail_address", "snap_host"} <= set(hits)
    assert "snap_host" not in ar.scan_text("deep vision models and mercury poisoning", ar.IDENTIFIER_PATTERNS)
    assert ar.scan_text("plain prose with no identifiers", ar.IDENTIFIER_PATTERNS) == []


def test_audit_on_a_throwaway_repo_counts_items_and_blocks_on_secrets():
    with tempfile.TemporaryDirectory() as d:
        repo = Path(d)
        run = lambda *a: subprocess.run(["git", "-C", d, *a], check=True, capture_output=True)
        run("init", "-q")
        run("config", "user.email", "t@example.invalid")
        run("config", "user.name", "t")
        (repo / "LICENSE").write_text("Apache License\nVersion 2.0\nCopyright [yyyy] [name of copyright owner]\n")
        (repo / "paper").mkdir()
        (repo / "paper" / "main.tex").write_text("\\date{Draft}\n\\todo{a}\\todo{b}\n")
        (repo / "e" / "eval").mkdir(parents=True)
        (repo / "e" / "eval" / "items_gsm8k.jsonl").write_text('{"id": 1}\n')
        (repo / "e" / "notes.md").write_text("see /scratch/users/x and hf_" + "b" * 34 + "\n")
        run("add", "-A")
        run("commit", "-qm", "t")
        r = ar.audit(repo)
        assert r["tracked_files"] == 4
        assert r["item_dumps"]["files"] == 1
        assert r["item_dumps"]["read_by_verify_or_analyze_scripts"] == []
        assert r["secret_hit_total"] == 1 and r["secret_hits"] == {"huggingface_token": ["e/notes.md"]}
        assert r["identifiers"]["scratch_users_path"]["files"] == 1
        assert r["paper"]["open_todo_macros"] == 2
        assert r["license"]["apache_2_0_text"] and not r["license"]["named_copyright_holder_line"]
        assert "hf_" + "b" * 34 not in str(r)
