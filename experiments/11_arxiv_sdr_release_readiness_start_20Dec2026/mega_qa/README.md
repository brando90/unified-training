# Mega QA of the arXiv and SDR release candidate (12-20-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/mega_qa/README.md>
**Date:** 12-20-2026 (Sunday, America/Los_Angeles). **Commit reviewed:** `d552d175e1a0b5c2cea7bb27eb8a76709e2830c9`. **Outcome:** all four seats returned a valid DO-NOT-MERGE; the fixes are in commit `999aea7`; what remains is author-only (see [`../results.md`](../results.md) section 5).

## 1. Seats

| Seat | Requested harness, model, effort | Seconds | Verdict | Findings (own labels: blocker / major / minor) |
|---|---|---:|---|---|
| Gemini | `agy`, gemini-4-carbon, high | 853 | DO-NOT-MERGE | 5 / 4 / 3 |
| Claude | Claude Code, opus alias (claude-opus-5-5), max | 1,438 and 509 | DO-NOT-MERGE (retry) | run 1: 1 / 7 / 12, rejected (report printed three times); retry: 1 / 6 / 4 |
| Codex | Codex CLI, gpt-6.3-astra, ultra | 844 | DO-NOT-MERGE | 7 / 10 / 6 |
| Cursor or Grok | Cursor agent, grok-4.7-xhigh | 305 | DO-NOT-MERGE | 1 / 7 / 10 |

1. Same prompt ([`question.md`](question.md), sha256 prefix `94461a46`) and same pinned commit for every seat; each seat read its own clean snapshot and returned text only.
2. Models and efforts are what the runner requested; no provider confirms them.
3. Fable was skipped because the weekly Fable meter was at 92%, above the 80% ceiling; Opus 5.5 at maximum effort filled the Claude seat.
4. In run 1 the Claude CLI printed its report three times, so the runner rejected it for more than one `VERDICT` line (the text is kept as [`run1_claude_printed_three_times.md`](run1_claude_printed_three_times.md)). The seat was rerun once with subagent tools disabled, same prompt and commit ([`retry_claude.md`](retry_claude.md)); that report is the valid Claude seat. No seat was waived and none was filled by another provider.

## 2. What all four agreed on

1. Every headline number, interval and p value recomputes from the committed cells; no seat found an arithmetic error.
2. No credential in the tree.
3. The findings concern wording, provenance, tests, stale records and release hygiene.

## 3. Findings and dispositions

"Fixed" means fixed in `999aea7` (paper, records, tools) unless stated. Details and seat attributions are in [`TRIAGE.md`](TRIAGE.md), whose "planned action" text is the triage-time plan.

1. **Exp 10 pre-registration "frozen 23:00 PT" versus cells starting 22:46 PT.** Refuted as a post-launch edit: one commit (22:40:18 PT), unchanged since, named as `code_commit` by every cell; the 23:00 PT labels are nominal. Erratum in the Exp 10 `results.md`; `PREREG.md` untouched.
2. **Overlap audit described as embedding based.** Fixed: it is lexical (exact, normalized and embedded-substring).
3. **"Identical multiset of updates".** Fixed: the same scheduled microbatches; under RL the realized updates and tokens can differ.
4. **Retention guard "never fired"; 12/12 controller failure rate.** Fixed: inactive at the last controller update in all six seeds; the failure rate is higher at the last update than the first in 12/12 cells (11/12 at the latest validation).
5. **Exp 10 Part A "survives" although the hardware-drift check failed.** Fixed: Part A rests on direction only (the pre-registered override covers H10-A1 only); Part B keeps its interval rule (WEAKENED) with the cross-hardware caveat; paper, READMEs, report fragment, analyzer verdict lines and tests.
6. **Exp 08 pooled p value includes three seeds already observed.** Fixed: disclosed; fresh seeds alone give +9.91 [+0.92, +18.89], 3/3; pooled p labelled nominal.
7. **One schedule realization conditions all seeds of Exps 04, 07, 08 and 10 Part B.** Fixed: stated as a limitation (the schedule file is not in the repository; its hash is in the Exp 10 pre-registration).
8. **"False" verdict; Aioli tie with staged replay missing from the abstract.** Fixed: "not supported" in the README, Exp 09 record and report fragment; Aioli tie in the abstract. The title is left to the author (`../results.md` section 5, item 5).
9. **Smaller wording points.** Fixed: multiplicity sentence, which experiments ran on H100, trainer-commit mapping, Table 2 footnote letters. Not changed: the 30 versus 32 article controller split sits in the frozen manifest and protocol and is not stated in the paper.
10. **Exp 08 `results.md` denominators (18 and 27 versus 12 and 18).** Fixed by an erratum; the hash-pinned `PROTOCOL.md` is untouched.
11. **Registered secondary endpoint (WikiText NLL) and compute not reported.** Fixed: `analyze_exp10_secondary.py`, tests, Exp 10 `results.md`, one paper paragraph. Not done: the realized RL-update counts of the Exp 10 sequential arm (about 167 versus 138 in Exp 03).
12. **Documented tests that fail.** Fixed: `jr1.test_data` compares behavior instead of a source literal; the macOS-only failures of the frozen `experiments/00_program` suite are documented and the hash-pinned `test_aioli.py` is untouched.
13. **Analyzer crash with a missing anchor.** Fixed with tests.
14. **Audit tool gaps and Exp 11 records that disagreed (661 versus 670 files, wrong commit label).** Fixed: audit tool v2 on a named commit, records regenerated and rewritten.
15. **Stale status records and the technical report.** Fixed: Exp 06, 08 and 09 records, READMEs, agent docs, report fragments (Exp 11 added, overfull boxes fixed).
16. **Minor items deferred:** `make_fig1.py` grid, Exp 08 plot labels, the Exp 03 `\nAnswer:` prompt suffix note, an agent scratch path in `analyze_paired.py`, moving `latex/` to the root per the shared convention, the stale Exp 07 Google Doc and deck.

## 4. Still open (author only)

B5 and the two `\todo` macros; the identifier scrub for a curated derivative; the release tag; and whether to rewrite Git history, which still holds the removed Exp 10 dumps. Done afterwards and recorded in section 7 and in [`../results.md`](../results.md) section 6: the dumps and logs were archived and removed from `main`, `NOTICE` and `docs/data-terms.md` were added, and the paper title was changed.

## 5. Redaction and originals

The reviewers quoted the identifiers they found (account names, personal and university e-mail addresses, a Mac home directory, a third-party cluster user name, cluster node names, an agent session id). This folder holds redacted copies: those tokens are replaced by placeholders such as `<cluster-user>`, `<email>`, `/Users/<user>`, `<third-party-user>`, `<node>`, `<agent-session-id>`; absolute temporary paths are shortened. Nothing else was changed. The unredacted originals are kept privately; [`ORIGINALS_SHA256.txt`](ORIGINALS_SHA256.txt) lists their sha256 and sizes, so a holder of the originals can check them against this record.

## 6. Files

- [`question.md`](question.md): the review prompt every seat received.
- [`seats_run1.json`](seats_run1.json), [`seats_claude_retry.json`](seats_claude_retry.json): seat commands and labels.
- [`run1_summary.json`](run1_summary.json), [`retry_summary.json`](retry_summary.json): runner summaries.
- [`run1_agy.md`](run1_agy.md), [`run1_codex.md`](run1_codex.md), [`run1_cursor_grok.md`](run1_cursor_grok.md), [`run1_claude_printed_three_times.md`](run1_claude_printed_three_times.md), [`retry_claude.md`](retry_claude.md): the reviewer reports.
- [`TRIAGE.md`](TRIAGE.md), [`CHECKPOINT.md`](CHECKPOINT.md): deduplicated findings with the triage-time plan, and the run log.
- Round 2 (section 7): [`light_qa_round2_question.md`](light_qa_round2_question.md), [`light_qa_round2_seats.json`](light_qa_round2_seats.json), [`light_qa_round2_summary.json`](light_qa_round2_summary.json), [`light_qa_round2_opus55.md`](light_qa_round2_opus55.md) (the reviewer report, unredacted because it contains no identifiers), [`light_qa_round2_TRIAGE.md`](light_qa_round2_TRIAGE.md).

## 7. Round 2: light QA by one Claude reviewer (12-20-2026, commit `90fd0e0`)

The user asked for a light QA after the license, archive and robustness changes, and for a check of whether the paper survives a strict-advisor attack and a Reviewer 2 attack. One reviewer (Claude Code, `opus` alias resolving to claude-opus-5-5, maximum effort, 733 s) read a pinned clean worktree; this is one model and one stage, not an opposite-family review, by the user's explicit choice. Verdicts: strict advisor CONDITIONAL, Reviewer 2 NO for a main track (rating 4 of 10). One blocker (the title) and eleven further findings; all numbers reproduced. Dispositions are in [`light_qa_round2_TRIAGE.md`](light_qa_round2_TRIAGE.md); the fixes are in paper v3.4 and the records, and what needs new compute is listed there and stated as limitations in the paper.
