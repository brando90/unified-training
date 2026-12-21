# Mega QA triage, 12-20-2026, unified-training (commit under review d552d17)

Run finished 18:15 local (24 min). Runner exit 1, overall DO-NOT-MERGE.

| Seat | Model and effort (requested, probed) | Status | Verdict |
|---|---|---|---|
| agy | gemini-4-carbon, high, --sandbox | ok | DO-NOT-MERGE (5 Blocker, 4 Major, 3 Minor) |
| claude | opus -> claude-opus-5-5, max, no MCP | no-verdict: the CLI printed its report 3 times (3 VERDICT lines). Full review text exists, last copy is complete, ends DO-NOT-MERGE (1 Blocker, 7 Major, 12 Minor) | counted as a blocker, seat NOT waived |
| codex | gpt-6.3-astra, ultra | ok | DO-NOT-MERGE (7 Blocker, 10 Major, 6 Minor) |
| cursor-grok | grok-4.7-xhigh via Cursor agent | ok | DO-NOT-MERGE (1 Blocker, 7 Major, 10 Minor) |

All four independently reproduced every headline number (no arithmetic findings). Findings are about wording and provenance, the audit tool and Exp 11 records, tests, stale status files and release hygiene.
Reports: qa-run/{agy,claude,codex,cursor-grok}.log, qa-run/collated.md.

## Deduplicated findings and planned action (V = verify against repo first)

### Paper and experiment claims (V each; edit paper only where evidence confirms)
- P1 Exp 10 PREREG says frozen 12-13-2026 23:00 PT but cells started 22:46:57 PT (codex B1, claude M2). V with git: commit time of 7556ea4 vs first cell start. Fix by erratum and paper wording.
- P2 Paper says "exact, normalized and embedding-based overlap audit" but code is Aho-Corasick lexical substring (codex B2). V main.tex:39 vs data.py:263-304.
- P3 Paper says the multiset of updates is identical; realized RL optimizer steps, informative groups and generated tokens differ (codex B3). V numbers from receipts before editing.
- P4 "Retention guard never fired" only supported at the final completed controller update; 12/12 RL deterioration is 11/12 with latest validation for seed 1105 (codex B4). V.
- P5 Exp 10 Part A "survives" scored by CI although drift check failed; PREREG H10-A2 says direction only for A1; Part B weakened by interval rule (grok M4, codex M3, gemini M4, claude M1). Fix wording in paper abstract and 4.5, README, experiments/README, latex/10 fragment, analyze_exp10 tag. Also fragment says "lr-matched interleaved" and "Arm (H200)" includes the H100 base row.
- P6 Exp 08 pooled p=0.03125 includes three exploratory seeds; fresh seeds alone cannot go below 0.25; conditional prospective chance 1/8 (gemini B4, codex M2, claude m3). Fix wording: meets pre-registered gates; pooled p nominal.
- P7 Single schedule realization (schedule_jr1_9001) conditions all seeds in Exps 04/07/08/10B (gemini M4). V in paper limitations.
- P8 "false" vs "not supported"; Aioli ties staged replay on GSM8K (-0.61 [-2.77,+1.56]) and is missing from abstract (codex M1, claude M6).
- P9 Multiple comparisons sentence (claude m4); seed-only intervals (claude m5); "Exps 03-08" H100 wording (codex m1, claude m6); trainer commit 22e2a426 not public (claude m8); PT controller split 30 vs 32 articles (codex m1).
- P10 Exp 08 results.md says 18 cells per contrast and 27 across three conditions; actual 12 per contrast and 18 total (codex M4). V, fix results.md, erratum for frozen PROTOCOL.
- P11 Exp 10 registered secondary endpoint WikiText NLL and promised GPU-h not reported; realized sequential RL actions 166.7 vs 138 in Exp 03 (codex M5, grok m9, claude m9). Compute with a committed script, add supplement.

### Tools, tests, records
- T1 Documented tests fail: jr1.test_data prompt test (source-literal check), ahocorasick missing, 00_program float equality and Linux-only /proc and missing prepared data (codex B6, gemini B1, claude B1, grok m6). Fix test-only files, document prerequisites.
- T2 analyze_exp10 None &= bool crash with a missing anchor (codex B7). Fix and add test.
- T3 audit_release.py: needs git-free mode and fixed-revision mode; case-insensitive Sherlock; Sherlock node names; /home/users; subdomain stanford emails; tgz members; PDFs; format-independent text detection; skipped-file accounting; more credential shapes; incomplete audit exit code (grok m7, codex B5/M7, gemini B2/M1, claude M4/m12).
- T4 Exp 11 results.md/README/audit_output.json disagree (661 vs 670, audited_commit fe67949) (all four). Regenerate from the script; fix sha256sum command; 2 todo macros; correct "every record holds generated text" (generated text in 77 files, gold labels in 143); revise "deposit as is" recommendation to curated derivative options; note train logs hold schedule evidence (codex M9) and Hendrycks MIT notice and MATH-500 license (codex M10).
- T5 Stale status: Exp 09 results.md; Exp 08 README.md and CKPT_exp08.md (still PRE-LAUNCH 0/9); Exp 06 header; README line 9 Pythia mean comparison; experiments/README line 5 "0 failed" nuance; README 17 and experiments/README 28 wording; architecture.md line 19 verifier overclaim; build-and-dev wording.
- T6 Tech report: add Exp 11 fragment, fix overfull boxes in 07/08 fragments, straight quotes in mega_results.tex.
- T7 Minor/deferred: make_fig1 grid, Table 2 footnote letters, Exp 08 plot labels, Exp 03 PROTOCOL \nAnswer suffix, analyze_paired agent path. Paper text edits only where confirmed.

### Human-only decisions (cannot be fixed by me)
- B5 author list, affiliations, advisor sign-off, arXiv category; remove "Draft" and the two todo macros.
- Copyright holder / NOTICE / CC-BY for paper; Hendrycks MIT notice; MATH-500 license terms.
- What to do with identifiers (SUNetID, cluster paths, personal Gmail in AGENTS.md/CLAUDE.md, third-party username in Exp 10 RUNS.md:15, squeue listing, p05 tgz) and with the 165 item dumps and 11 train logs (archive outside Git vs curated derivative).
- Release tag; whole-tree SHA256SUMS at the tag; link-shared Google Doc sharing setting.

## Status log (update as work proceeds)
- 18:20 triage written, nothing fixed yet.

## Claude seat retry (valid report, 18:35; exactly one VERDICT line = DO-NOT-MERGE; same prompt sha 94461a46, same pin d552d17)
Run 1's Claude report was a format failure (3 copies); the retry (subagent tools disabled) is the valid Claude seat. All four seats now have a valid DO-NOT-MERGE report. Unique findings and dispositions:
- Blocker 1 (Exp 10 freeze time contradicted by cell start times): partly refuted. One commit 7556ea4 at 22:40:18 PT precedes cell starts (22:46:55, 22:50:38) and every receipt names it, so no post-launch edit. The line-16 sentence "runner was offline at 23:00 PT" is past tense inside that 22:40 commit, so both 23:00 PT labels are nominal. Erratum in Exp 10 results.md covers it (wording sharpened); PREREG.md left unedited.
- Major 1 (audit JSON counts 670 vs results.md 661, label fe67949): FIXED by audit v2 (--rev reads the git object database, records the resolved SHA) plus the C1/C2 commit flow.
- Major 2 (audit misses identifiers; "deposit as is" rationale incomplete): FIXED in v2 (case-insensitive cluster name, Sherlock node names, subdomain addresses, third-party possessive idiom, home paths, archives, paths, binary scan, skipped-file accounting, exit 2 on incomplete). Rationale in Exp 11 results.md rewritten to list personal emails and Mac home paths.
- Major 3 (165 item dumps, no per-benchmark license review, no LICENSE holder or NOTICE): HUMAN decision, documented with the schema split (generated text in 77 files / 34,089 records; gold in 143 files / 88,385 records).
- Major 4 (todo macros, B5, date line v3 vs v3.2, no tag): date line fixed (v3.3); the rest HUMAN-only.
- Major 5 (Exp 10 verdict wording inconsistent): FIXED (A1 direction only; B1 interval rule with caveat). The paper already says a real H200 penalty would erode the +0.43 pp lower-bound margin.
- Major 6 (title says Work-Matched; README and fragment 09 say "false"): PARTIAL. "false" -> "not supported" in README, Exp 09, fragment 09; Aioli tie disclosed in abstract/README. The title is left to the author: the paper itself says Exp 03 and Exp 10A are work-matched while Exp 04/07/08 and 10B are microbatch-matched; suggested alternative "Matched-Budget".
- Minor 1 (audit tool needs git; sha256sum missing on macOS): FIXED (directory mode; docs give shasum -a 256 -c as well).
- Minor 2 (experiments/README.md line 5 ends mid-sentence): already resolved by the status rewrite.
- Minor 3 (Exp 11 results.md "CST"; mega_qa/ missing): FIX in C1/C2 (timezone, redacted reports saved).
- Minor 4 (WikiText NLL registered as secondary, never reported): noted in the Exp 10 errata; optional supplement.
- Raw reports quote the identifiers the audit flags (usernames, personal emails, Mac home paths, a third-party username, node names). Only REDACTED copies may go into the public repo; originals stay here, sha256 listed in mega_qa/README.md.
- about 18:36 Claude retry read; triage extended; audit v2 done (13 tests); fragments 07-10 edited; next: redact + save reports, Exp 11 docs, tech report, checks, C1, audit, C2.
- about 18:41 P11 supplement done (analyze_exp10_secondary.py, 2 tests, results.md section, paper paragraph, PDF rebuilt 11 pages, verifiers identical); reports redacted for the public repo; next: checks, commit C1, push, audit C1, Exp 11 docs, tech report, commit C2.
