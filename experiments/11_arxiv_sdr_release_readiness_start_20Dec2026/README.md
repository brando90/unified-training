# Exp 11: arXiv v1 and Stanford Digital Repository (SDR) release readiness

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/README.md>
**Started:** 12-20-2026. **Status:** COMPLETE (CPU-only audit; no GPU, no model calls, nothing published or deleted). Results: [`results.md`](results.md).

**Question.** Which items of Exp 09 section 5 (B1 to B6 for arXiv, S1 to S4 for SDR) are still open, and what in the repository blocks a public deposit?

**Files.**
- [`audit_release.py`](audit_release.py): read-only, standard-library audit of a git revision (read from the object database, so uncommitted files never count) or of a directory (for an exported SDR package). It inventories files by class, scans text by content, archive members, file names and binary files for credential shapes and for personal, third-party and cluster identifiers, splits identifier hits by hash-pinned inputs, checks the per-item dumps, `LICENSE`, open paper `\todo` macros and release tags, and lists every file it could not scan. It never prints a matched secret. Exit status: 0 complete and clean, 1 a credential shape matched, 2 incomplete scan.
- [`test_audit_release.py`](test_audit_release.py): fifteen deterministic unit tests on synthetic inputs; fixtures that look like credentials or identifiers are assembled at run time.
- [`audit_output.json`](audit_output.json): the audit result for the audited commit named inside it (`audited_commit`, full SHA).
- [`ITEMS_SHA256SUMS.txt`](ITEMS_SHA256SUMS.txt) and [`LOGS_SHA256SUMS.txt`](LOGS_SHA256SUMS.txt): manifests of the 165 per-item evaluation dumps and the 11 training logs of Exp 10; each line is `<sha256>  <repository-root-relative path>`. Both sets were archived and removed from `main` on 12-20-2026 (last commit holding them: `c8f65fe`); restore and verification commands are in [`ARCHIVED.md`](../10_lr_matched_controls_snap_start_13Dec2026/collected/runs10/ARCHIVED.md).
- [`mega_qa/`](mega_qa/README.md): the four-seat mega QA of the release candidate, with the reviewer reports (personal identifiers redacted).

**Run.**

```bash
cd experiments/11_arxiv_sdr_release_readiness_start_20Dec2026
python3 -m pytest -q test_audit_release.py
python3 audit_release.py --rev HEAD            # add --write to refresh audit_output.json (and the items manifest while a revision still holds dumps)
python3 audit_release.py --repo /path/to/unpacked/package --tree   # audit an exported package without git
# after restoring the archived files (see ARCHIVED.md), from the repository root:
(cd ../.. && shasum -a 256 -c experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/ITEMS_SHA256SUMS.txt | tail -1)   # Linux: sha256sum -c
```
