# Exp 11 results: arXiv v1 and Stanford Digital Repository (SDR) release readiness

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/results.md>
**Date:** 12-20-2026 (Sunday). **As of:** 12-20-2026, local machine time (CST), audited commit `fe67949` (before this experiment's own commit).
**Status:** COMPLETE as a CPU-only audit (0 GPU-h, no model calls, nothing published, nothing deleted). It checks the open items of Exp 09 section 5 (B1 to B6, S1 to S4) against the repository and records what only the author can decide.
**Reproduce:** `python3 experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/audit_release.py --write` (standard library only, about 7 s), then `sha256sum -c ITEMS_SHA256SUMS.txt` from the repository root. Unit tests: `python3 -m pytest -q test_audit_release.py` in this folder (5 pass).

## 1. Checklist status (Exp 09 section 5 items)

| Item | Status 12-20-2026 | Evidence |
|---|---|---|
| B1 Collect and pool Exp 08 | DONE | Exp 08 `results.md`: 9/9 cells, pooled n=6, H8-primary CONFIRMED |
| B2 Scope decision | DONE in the paper | `paper/main.tex`: Qwen2.5-1.5B continual study (Exps 03, 04, 07, 08, 10) |
| B3 Write a real paper | DONE (v3.2) | `paper/main.tex`, 11 pages; rebuilt from source 12-20-2026 and its text equals the committed `paper/main.pdf` |
| B4 Independent post-fix reviewer PASS | PASS by Gemini round 5 (0 blocker, 0 major); four-seat mega QA requested 12-20-2026 | `paper/qa/gemini_paper_qa_round5.md`; mega QA result in section 4 |
| B5 Authors, affiliations, advisor sign-off, arXiv category | OPEN (author only) | `paper/main.tex` still holds a red `\todo{final author list, affiliations and advisor sign-off (B5)}` |
| B6 No from-scratch or emergence-scale claims | Addressed in the paper limits; re-checked by mega QA | `paper/main.tex`, Exp 09 verdict table row "UNTESTED" |
| S1 Package | OPEN | 0 release tags; no whole-tree `SHA256SUMS.txt` (only the per-item manifest here); pinned environment (torch, transformers versions) not stated in the root README |
| S2 Licensing | PARTLY OPEN | `LICENSE` holds Apache-2.0 text (11,357 bytes), no named copyright holder line, no `NOTICE`; no CC-BY-4.0 declaration for paper and metrics; derived benchmark generations are tracked (section 2) |
| S3 Metadata and linking | OPEN (author only) | Stanford depositor, collection, deposit agreement; abstract identical to arXiv |
| S4 Scrub | AUDITED, decision needed | Section 3: 0 credentials; account, path and host identifiers remain |

## 2. What the repository contains (audited commit `fe67949`)

661 tracked files, 84.6 MB.

| Class | Files | MB |
|---|---:|---:|
| per-item evaluation dumps (`items_*.jsonl`) | 165 | 46.7 |
| training logs (`log.jsonl`) | 11 | 26.0 |
| figures and PDFs | 22 | 4.4 |
| metrics (`summary.json`, `cell_metrics.json`, `cell_summaries_final.json`) | 69 | 3.5 |
| other | 78 | 1.9 |
| code | 130 | 1.0 |
| docs (`.md`, `.tex`, `.bib`, `.bbl`) | 133 | 1.0 |
| configs | 20 | 0.1 |
| receipts | 33 | 0.1 |

**Finding 1: per-item dumps are tracked against the repository's own policy.** `AGENTS.md` says never commit raw per-item dumps, yet 165 `items_*.jsonl` files (46.7 MB, 55% of the repository by size) are on `main`. Each record holds the model's generated text for a benchmark test item (for example `gsm8k:test:2`), which Exp 09 item S2 says to exclude from a deposit unless the benchmark terms allow it. No `verify_*` or `analyze_*` script reads them: every recomputation in the paper uses the metrics files. Their history stays in Git regardless, because the repository is public. A hash manifest of all 165 is in `ITEMS_SHA256SUMS.txt` (`sha256sum -c` reports OK for 165 of 165), so removing them later loses no integrity information.

## 3. Secret and identifier scan (S4)

**Credentials: 0 hits** across eight credential shapes (Hugging Face, OpenAI-style, GitHub, AWS, Google, Slack, private-key blocks, bearer tokens). Only file names are ever reported, never matches.

| Identifier | Files | Of which hash-pinned inputs | Main classes |
|---|---:|---:|---|
| cluster account name `brando9` | 116 | 12 | metrics 67, code 27, docs 18, other 4 |
| `/lfs/` path | 75 | 11 | metrics 66, code 6, docs 3 |
| `/scratch/users/` path | 41 | 1 | code 19, docs 17, other 4, metrics 1 |
| cluster hostnames (`skampere`, `mercury`, `ampere`) | 88 | 11 | metrics 66, other 11, docs 9, code 2 |
| `sherlock` (public cluster name, informational) | 53 | 0 | code 28, docs 24, other 1 |
| gmail address | 31 | 0 | code 19, docs 12 |
| `/dfs/` path | 2 | 0 | code 2 |
| local Mac home path | 4 | 0 | docs 4 |
| stanford.edu address | 1 | 0 | docs 1 |

There are 14 hash-pinned inputs: one `cell_summaries_final.json` (Exp 03/04), two `cell_metrics.json` (Exp 07, Exp 08) and the 11 Exp 10 `full_100/summary.json` files; 12 of the 14 carry identifiers. Rewriting a pinned file changes its sha256 and breaks the verification scripts that the paper cites as its recomputation chain. The identifiers are already public in the GitHub history of this public repository.

## 4. Mega QA

Four-seat mega QA (Gemini, Claude, Codex, Cursor or Grok) was requested on 12-20-2026. Its pinned commit, seat models and verdicts are recorded in `mega_qa/` once the run finishes. Until then B4 stands on Gemini round 5.

## 5. Decisions only the author can make (recommendation first)

1. **B5.** Final author list, affiliations, advisor sign-off, arXiv category (Exp 09 suggests `cs.LG` with `cs.CL` cross-list). The paper cannot be submitted with the red `\todo`.
2. **Per-item dumps.** Recommended: archive the 165 files as one tarball outside Git (the manifest keeps integrity checkable), then `git rm` them in one commit so `main` follows `AGENTS.md`. Alternative: keep them and exclude them from the SDR package only.
3. **S4 policy.** Recommended: deposit the tagged commit as is and exclude per-item dumps and training logs from the SDR package; the identifiers are a cluster account name and paths already public in Git, and rewriting would break 12 of the 14 hash-pinned inputs. Alternative: a scripted scrub of a derivative copy plus a regenerated pin table.
4. **S2.** Add a named copyright holder line or `NOTICE`; declare CC-BY-4.0 for the paper and metrics.
5. **Release tag.** Create one (for example `v1.0-arxiv`) only after items 1 and 2 and the mega QA fixes are on `main`. No tag exists, and none was created or deleted here.

**TLDR-end:** [unified-training Exp 11: release-readiness audit COMPLETE (CPU only). 0 credentials in 661 files; B1 to B3 done, B5 and S3 need the author; 165 per-item dumps (46.7 MB) are tracked against `AGENTS.md` policy and are unused by every verification script; identifier scrub would break 12 of 14 hash-pinned inputs, so deposit the tagged commit as is.]
