# Exp 11 results: arXiv v1 and Stanford Digital Repository (SDR) release readiness

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/results.md>
**Date:** 12-20-2026 (Sunday, America/Los_Angeles). **Audited commit:** `999aea7` (full SHA in `audit_output.json`). The audit reads that commit from the git object database, so the working tree does not matter. The commit that adds this record and `audit_output.json` changes only Exp 11 files (including `mega_qa/README.md`), the Exp 11 row of `experiments/README.md`, and the technical-report sources and PDF under `latex/`.
**Status:** COMPLETE as a CPU-only audit (0 GPU-h, no model calls, nothing published, nothing deleted at audit time; section 6 records a later removal). It checks the open items of Exp 09 section 5 (B1 to B6, S1 to S4) against the repository, records the four-seat mega QA, and lists what only the author can decide. Revised 12-20-2026 after that QA: the first version of the audit tool read the staged tree but labelled the parent commit, and missed several identifier shapes (section 3).
**Reproduce:** `python3 experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/audit_release.py --rev 999aea7 --write` (standard library only, about 20 s; exit 0 complete and clean, 1 credential shape found, 2 incomplete scan). Without `--rev` it audits `HEAD`; `--tree` audits the files on disk and needs no git. Check the manifest from the repository root with `shasum -a 256 -c experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/ITEMS_SHA256SUMS.txt` (macOS) or `sha256sum -c` (Linux); 165 of 165 reported OK before the dumps were archived (restore them first, see section 6). Unit tests: `python3 -m pytest -q test_audit_release.py` in this folder (15 pass).

## 1. Checklist status (Exp 09 section 5 items)

| Item | Status 12-20-2026 | Evidence |
|---|---|---|
| B1 Collect and pool Exp 08 | DONE | Exp 08 `results.md`: 9/9 cells, pooled n=6, H8-primary CONFIRMED |
| B2 Scope decision | DONE in the paper | `paper/main.tex`: Qwen2.5-1.5B continual study (Exps 03, 04, 07, 08, 10) |
| B3 Write a real paper | DONE (v3.4) | `paper/main.tex`, 13 pages; rebuilt from source 12-20-2026; both recomputation scripts reproduce their committed outputs byte for byte |
| B4 Independent post-fix reviewer PASS | OPEN | Gemini round 5 passed v3.1 (`paper/qa/gemini_paper_qa_round5.md`). The four-seat mega QA of v3.2 returned DO-NOT-MERGE from all four seats (section 4). Every finding an agent can fix is fixed; the blockers that remain are the author items below |
| B5 Authors, affiliations, advisor sign-off, arXiv category | OPEN (author only) | `paper/main.tex` holds two red `\todo` macros: the author block (B5) and "tag a release; scrub cluster paths before an SDR deposit" |
| B6 No from-scratch or emergence-scale claims | Addressed in the paper limits; re-checked by mega QA | `paper/main.tex`, Exp 09 verdict table row "UNTESTED" |
| S1 Package | OPEN | 0 release tags; no whole-tree `SHA256SUMS.txt` (only the per-item manifest here); pinned environment (torch, transformers versions) not stated in the root README |
| S2 Licensing | PARTLY OPEN at audit time; DONE afterwards (section 6) | `LICENSE` holds Apache-2.0 text (11,357 bytes), no named copyright holder line, no `NOTICE`; no CC-BY-4.0 declaration for the paper and metrics; no per-benchmark license review for the derived generations (section 2) |
| S3 Metadata and linking | OPEN (author only) | Stanford depositor, collection, deposit agreement; abstract identical to arXiv |
| S4 Scrub | AUDITED, decision needed | Section 3: 0 credentials; personal, third-party and cluster identifiers remain |

## 2. What the repository contains (audited commit `999aea7`)

687 tracked files, 84.9 MB (664 text files, 22 PDF or PNG files scanned as raw bytes, 1 archive with 254 members); 0 files skipped.

| Class | Files | MB |
|---|---:|---:|
| per-item evaluation dumps (`items_*.jsonl`) | 165 | 46.7 |
| training logs (`log.jsonl`) | 11 | 26.0 |
| figures and PDFs | 22 | 4.4 |
| metrics (`summary.json`, `cell_metrics.json`, `cell_summaries_final.json`) | 69 | 3.5 |
| other | 83 | 1.8 |
| docs (`.md`, `.tex`, `.bib`, `.bbl`, `.txt`) | 149 | 1.2 |
| code | 134 | 1.0 |
| archive (`p05_results.tgz`) | 1 | 0.2 |
| configs | 20 | 0.1 |
| receipts | 33 | 0.1 |

**Finding 1: per-item dumps are tracked against the repository's own policy.** `AGENTS.md` says never commit raw per-item dumps, yet 165 `items_*.jsonl` files (46.7 MB, 55% of the repository by size) are on `main`, all from Exp 10, holding 110,902 records. Generated model text is present in 77 of the files (34,089 records: GSM8K, MATH-500 and long-context GSM8K generations); gold answers or labels are present in 143 files (88,385 records), and the preference and WikiText files hold log-probabilities and token counts only. Item identifiers such as `gsm8k:test:2` point at benchmark test items. Exp 09 item S2 says to exclude generations from a deposit unless the benchmark terms allow it, and no per-benchmark license review exists. No `verify_*` or `analyze_*` script reads the dumps: every recomputation in the paper uses the metrics files. Their history stays in Git regardless, because the repository is public. `ITEMS_SHA256SUMS.txt` lists all 165 (`shasum -a 256 -c` reports OK for 165 of 165), so removing them later loses no integrity information.

**Finding 2: the 11 training logs may be the only evidence of one schedule.** The schedule file used by Exps 04, 07, 08 and Exp 10 Part B (`schedule_jr1_9001.jsonl`) is not in the repository; only its hash is (in the Exp 10 `PREREG.md`). Archive the logs before deleting them from `main`.

## 3. Secret and identifier scan (S4), audit tool v2

**Credentials: 0 hits** across eleven credential shapes (Hugging Face, OpenAI-style, GitHub including refresh tokens, AWS access and temporary keys, Google, Slack token and webhook, private-key blocks, bearer tokens, JSON web tokens, quoted key, secret or password assignments). Only pattern names and file paths are ever reported, never matches.

The first version of the tool reported 661 files under the label `fe67949`, although its JSON (generated on the staged tree) counted 670. It matched identifiers case-sensitively, only in files with a known text suffix, and only `@stanford.edu` addresses. Version 2 reads text by content, scans archive members, file names and binary files, matches case-insensitively, and records the resolved commit. Counts below are therefore not comparable with the first version: the patterns are wider, and the tree grew from 670 to 687 files (thirteen saved reports in `mega_qa/` and four Exp 10 files).

| Identifier | Files | Of which hash-pinned inputs | Main classes |
|---|---:|---:|---|
| cluster account name | 118 | 12 | metrics 67, code 27, docs 19, other 4, archive 1 |
| `/lfs/` path | 81 | 11 | metrics 66, docs 9, code 6 |
| `/scratch/users/` path | 48 | 1 | docs 23, code 19, other 4, metrics 1, archive 1 |
| `/home/users/` path | 9 | 0 | code 5, docs 4 |
| `/dfs/` path | 7 | 0 | docs 5, code 2 |
| SNAP hostnames (`skampere`, `mercury`, `ampere`) | 94 | 11 | metrics 66, docs 15, other 11, code 2 |
| Sherlock node names (`sh04-...`) | 11 | 1 | other 7, docs 2, metrics 1, archive 1 |
| Sherlock cluster name (public, informational) | 110 | 0 | docs 64, code 38, other 4, config 3, archive 1 |
| personal Gmail address | 31 | 0 | code 19, docs 12 |
| Stanford address, any subdomain | 2 | 0 | docs 2 (one is the paper's author block) |
| local Mac home path | 4 | 0 | docs 4 |
| another user's name before "job" or "process" | 2 | 0 | docs 1; code 1 (the audit's own synthetic test fixture) |
| scheduler listing header | 2 | 0 | docs 1; code 1 (test fixture) |
| agent session id | 7 | 0 | docs 5, code 1, other 1; two file names |
| link-shared Google Docs link | 3 | 0 | docs 3 |

The archive `p05_results.tgz` carries the cluster account name in all 254 members, a scratch path in 190, the Sherlock name in 30 and node names in 29. There are 14 hash-pinned inputs: one `cell_summaries_final.json` (Exp 03/04), two `cell_metrics.json` (Exp 07, Exp 08) and the 11 Exp 10 `full_100/summary.json` files; 12 of the 14 carry the cluster account name. Rewriting a pinned file changes its sha256 and breaks the verification scripts that the paper cites as its recomputation chain. Limits of the scan: PDF and PNG streams are not decoded, other people's names are found only through the listed idioms, and a pattern miss is not proof of absence (`audit_output.json` lists the limits).

## 4. Four-seat mega QA of the release candidate (commit `d552d17`, 12-20-2026)

One prompt, one pinned commit, four separate clean snapshots, text-only answers. Models and efforts are what the runner requested; no provider confirms them. Fable was skipped because the weekly Fable meter was at 92%, above the 80% ceiling; Opus 5.5 filled the Claude seat.

| Seat | Requested model and effort | Verdict | Findings (own labels: blocker / major / minor) |
|---|---|---|---|
| Gemini via `agy` | gemini-4-carbon, high | DO-NOT-MERGE | 5 / 4 / 3 |
| Claude Code | opus alias (claude-opus-5-5), max | DO-NOT-MERGE (retry) | run 1: report printed three times, rejected by the format check, 1 / 7 / 12; retry with subagents disabled: 1 / 6 / 4 |
| Codex | gpt-6.3-astra, ultra | DO-NOT-MERGE | 7 / 10 / 6 |
| Cursor agent | grok-4.7-xhigh | DO-NOT-MERGE | 1 / 7 / 10 |

1. **No arithmetic finding.** All four seats recomputed the headline numbers (Exp 08 pooled +10.12 [+7.48, +12.76]; Exp 03 J-R1 minus sequential +2.91 and minus replay -2.14; Exp 10 +3.71 and +7.51) and found none wrong; none found a credential.
2. **What the findings were about:** paper wording that outran the evidence (Exp 10 "survives" under a failed hardware-drift check, "embedding-based" overlap audit, "identical multiset" of updates, pooled p value including seeds already seen), provenance claims, a crashing analyzer branch, documented tests that failed, stale status records, and gaps in the first audit tool.
3. **One claimed blocker was refuted.** Two seats suggested that the Exp 10 pre-registration was edited after the first cell started. The file has one commit (22:40 PT) that precedes the first cell (22:46 PT) and that every cell recorded; its "23:00 PT" label is nominal. The Exp 10 `results.md` errata say so and `PREREG.md` is untouched.
4. **Fixes landed in `999aea7`; no second four-seat round was run.** They were checked by the deterministic checks: both paper verifiers reproduce their committed outputs, 9 Exp 08 tests, 8 Exp 10 tests, 13 Exp 11 tests and the `jr1` data tests (with the optional `pyahocorasick` installed) pass, `AGENTS.md` and `CLAUDE.md` are byte-identical, the paper builds with no warnings. A re-review of the fixes would be a new opt-in.
5. **Records.** [`mega_qa/README.md`](mega_qa/README.md) holds the seat table, the finding-by-finding disposition and the file index; the reviewer reports are saved there with personal identifiers redacted (the unredacted originals are kept privately, their hashes are in `mega_qa/ORIGINALS_SHA256.txt`).

## 5. Decisions only the author can make (recommendation first)

1. **B5 and the red `\todo` macros.** Final author list, affiliations, advisor sign-off, arXiv category (Exp 09 suggests `cs.LG` with `cs.CL` cross-list). The paper cannot be submitted with the two red `\todo` macros.
2. **Per-item dumps and training logs: DONE 12-20-2026 (section 6).** Recommended at the time: archive the 165 dumps and the 11 logs as one tarball outside Git (the manifest keeps integrity checkable), then `git rm` them in one commit so `main` follows `AGENTS.md`. Alternative: keep them in Git and exclude them from the SDR package only.
3. **S4 policy.** Revised recommendation: do not deposit the tagged commit as is. Build the SDR package from the tagged commit as a curated derivative: exclude the dumps (and logs), scrub the personal and third-party identifiers (personal Gmail addresses in `AGENTS.md`, `CLAUDE.md` and the Exp 03 protocol, local Mac home paths, the third-party user name in Exp 10 `RUNS.md`, the scheduler listing, the cluster login in the Exp 08 plan, the link-shared Google Docs links) and decide separately about cluster paths: 12 of the 14 hash-pinned inputs carry the cluster account name, so either keep them (they are already public in Git history) or regenerate the pin table in one scripted commit.
4. **S2: DONE 12-20-2026 (section 6).** Recommended at the time: add a named copyright holder line or `NOTICE`; declare CC-BY-4.0 for the paper and metrics; review the terms of every benchmark whose test items or generations are redistributed (GSM8K, MATH-500 with its Hendrycks MATH MIT notice, MMLU, ARC, UltraFeedback, WikiText).
5. **Paper title: DONE 12-20-2026 (section 6).** Recorded at the time: "Work-Matched" is exact for Exp 03 and Exp 10 Part A only; the staging-versus-interleaving evidence (Exps 04, 07, 08, 10 Part B) is microbatch-matched, and Aioli ties staged replay on GSM8K. A more careful title would say "Matched-Budget" and soften "Still Wins". The abstract and README already carry the qualification; the title is the author's call.
6. **Release tag.** Create one (for example `v1.0-arxiv`) only after items 1 to 4 are on `main`. No tag exists, and none was created or deleted here.

## 6. Follow-up 12-20-2026 (after the audited commit `999aea7`)

1. **Per-item dumps and training logs archived and removed from `main`.** The 165 `items_*.jsonl` files (46.7 MB) and 11 `log.jsonl` files (26.0 MB) of Exp 10 were copied into one tarball outside Git (176 files, 12.6 MB, sha256 `10cda8d6...ceaa`); the tarball was extracted and all 176 files matched their manifests (`ITEMS_SHA256SUMS.txt`, `LOGS_SHA256SUMS.txt`); only then were they removed with `git rm`. Git history still holds them (last commit: `c8f65fe`), so the removal changes what later commits publish, not what is already public. No verification or analysis script reads them, so the recomputation chain is unchanged. Restore and verification commands: [`ARCHIVED.md`](../10_lr_matched_controls_snap_start_13Dec2026/collected/runs10/ARCHIVED.md).
2. **Copyright holder, license split and third-party terms recorded.** [`NOTICE`](../../NOTICE) names the copyright holder (the author; confirm against any institutional IP policy), declares the code Apache-2.0 and the paper text, figures and per-cell metrics CC BY 4.0. [`docs/data-terms.md`](../../docs/data-terms.md) lists the terms of every dataset and model used, read from primary sources on 12-20-2026. Unresolved there: the MATH-500 license (and a copyright claim against its upstream), ARC's non-commercial source items, UltraFeedback's third-party model-output terms, and WikiText share-alike. The current tree redistributes no benchmark text; Git history still holds the removed per-item dumps. The audit tool now reads `NOTICE` (15 tests pass).
3. **Paper title changed after the Opus 5.5 max light QA.** One reviewer (requested model claude-opus-5-5 at max effort, 733 s, pinned commit `90fd0e0`, 1 model and 1 stage) called the old title ("Staged Post-Training Still Wins ... Work-Matched ...") a blocker: in the only work-matched experiment (Exp 03) the pre-registered staged baseline loses on GSM8K to all five other methods (staged replay and the four joint methods, 6 of 6 seeds each) and the best joint method ties staged replay, while the staging win comes from experiments that are matched on microbatches, not work. The title is now "No Joint PT+SFT+DPO+RL Method Beats Staged Post-Training with Replay in Short Continual Training: A Pre-Registered Negative Result on Qwen2.5-1.5B". The reviewer's full report and the triage are in `mega_qa/`.
4. **The other findings of the same light QA were fixed in paper v3.4 (13 pages).** The paper now reports, with every number recomputed from the pinned cells by `paper/robustness_checks.py`: realized per-objective optimizer steps (matched work is not matched exposure), the scorer dependence of the ARC-Easy, MATH-500 and preference conclusions, Bonferroni intervals for the two confirmatory contrasts, leave-one-seed-out intervals, the sign-flip gate's own minimum detectable effect, Exp 10 drift tipping points, charged work and RL-group asymmetries, and a disclosure that the pre-registered item bootstraps are not reported. Dispositions, and what still needs new compute, are in [`mega_qa/light_qa_round2_TRIAGE.md`](mega_qa/light_qa_round2_TRIAGE.md). Reviewer verdicts (one model, one stage): strict-advisor attack CONDITIONAL, Reviewer 2 NO for a main track at rating 4 of 10.
5. **Audit re-run on commit `9b9821c`** (`audit_output.json` now describes it). Exit 0: 524 tracked files (12.4 MB), 0 credential shapes, 0 per-item dumps, `NOTICE` present with a copyright line and a CC BY 4.0 declaration. Sections 1 to 5 above describe the earlier audit of `999aea7`, whose output stays in Git history. `ITEMS_SHA256SUMS.txt` remains the manifest of the archived files (the tool does not overwrite it when a revision has no dumps).
6. **Not done on purpose:** the author block, advisor sign-off and arXiv category (B5) stay open because no arXiv submission is planned yet.

**TLDR-end:** [unified-training Exp 11: release-readiness audit COMPLETE (CPU only), re-run on commit 999aea7 with a wider tool (13 tests, exit code 2 on incomplete scans). 0 credentials in 687 files; mega QA of d552d17: 4 of 4 seats DO-NOT-MERGE, no arithmetic error, all agent-fixable findings fixed; still open and author-only: B5 and two `\todo` macros, identifier scrub for a curated derivative, release tag; done afterwards (section 6): dumps and logs archived and removed from main, NOTICE and dataset terms, the paper title was changed and the other findings fixed in v3.4 after the Opus 5.5 max light QA (one model, one stage).]
