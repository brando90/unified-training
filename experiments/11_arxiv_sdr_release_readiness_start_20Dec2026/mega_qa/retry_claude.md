I ran a full review. One Blocker and six Majors stand between this commit and an arXiv posting and SDR deposit. The paper's numbers are sound: every abstract and results number, the LC-AUC column and the Pass column recompute from the raw files, and both LaTeX builds compile. Some of the paper's integrity claims, verdict wording and the release audit are not sound yet.

I created and deleted two scratch items while working: a `.qa_build/` folder plus `__pycache__` inside the snapshot, and one temp file in `/tmp`. The `/tmp` file broke your inside-the-directory rule; I deleted it right away. Nothing else outside the snapshot was read or written.

## 1. What I verified

| Check | Result | How |
|---|---|---|
| `AGENTS.md` and `CLAUDE.md` byte-identical | PASS | `cmp -s` |
| `paper/verify_paper_numbers.py` matches its stored output; hash pins match | PASS | Reran it and diffed against `verify_paper_numbers_output.txt`: identical |
| `experiments/09_*/verify_verdict.py` matches its stored output | PASS | Reran it and diffed against `verify_output.txt`: identical. I also read the code: t quantiles 4.302653 / 2.570582 are correct, and the exact sign-flip test enumerates all sign vectors |
| Every number in the abstract, §4.1–4.5, Tables 1–3 and the conclusion matches the recomputation | PASS | Line-by-line comparison against both script outputs |
| Table 1 numbers the scripts don't cover | PASS | Recomputed from the raw `cell_summaries_final.json`. LC-AUC (trapezoid over 0/25/50/75/100%) gives 51.44 / 56.53 / 65.90 / 61.62 / 66.27 / 61.27, an exact match. WikiText NLL falls in every arm (−3.97% to −5.76%), so criterion 4 passes everywhere, as the Pass column says. The J-R1 retention guard is `False` in 6/6 cells |
| Exp 08 decision rules (`PROTOCOL.md` §6) | PASS | Fresh seeds: mean 9.91 ≥ 5 and lower bound 0.92 > 0. Pooled: mean 10.12, lower bound 7.48 ≥ 2, p = 0.03125, so CONFIRMED. Secondary rule S8-1 gives `RL_TAIL_DOMINANT_BUT_WIDE`; S8-2 and S8-3 wording is correct |
| Exp 10 decision rules (`PREREG.md`), numerically | PASS | H10-A1 lower bound +0.43 > 0; H10-B1 lower bound 3.90 < 4 and > 0 |
| Exp 10 frozen before any cell started | **FAIL** | Cell start times in `slurm.json` vs `PREREG.md`:3 (Blocker 1) |
| `ITEMS_SHA256SUMS.txt` | PASS | `shasum -a 256 -c`: 165/165 OK; 165 `items_*.jsonl` on disk, none missing or unlisted |
| `test_audit_release.py` | PASS | 5 passed |
| `audit_release.py` runs | FAIL (environment) | `git ls-files` raises `CalledProcessError` outside a git checkout. I emulated it by replacing the file listing with a directory walk |
| `audit_output.json` agrees with Exp 11 `results.md` | **FAIL** | Major 1 |
| No credentials | PASS | Audit result is 0. My wider grep (`api_key`, `password`, `token`, `smtp`, `WANDB`, `HF_TOKEN`) also found 0 |
| PDF metadata | PASS | `strings` on `main.pdf`, `mega_tech_report.pdf` and `fig1_exp08.pdf`: empty Author field, only a relative figure path |
| Paper and tech report compile | PASS | `pdflatex` twice in a scratch folder. Paper: 11 pages, 429,992 bytes, `pdftotext` checksum identical to the committed PDF. Report: 14 pages, 256,564 bytes. No errors or undefined references |
| `latex/results/08`, `09`, `10` against `results.md` | PASS | All numbers match; `\MegaCount=9` equals the 9 `\input` lines |
| Relative links in the changed docs | PASS | No broken links |
| Documented commands | PASS | `test_exp08` (9 passed), `test_exp07` (5 passed), `analyze_exp10.py` (stdout identical to `analysis_stdout.txt`) |
| Other paper claims | NOT CHECKED | Aioli weights 0.226–0.277; about 138 RL updates (only consistent with `RUNS.md`); Table 2 work column and 27.17M vs 29.21M; 973/1,319 truncations; 12/12 controller failure rate; 28% probe budget; 11.85 pp drop from the PT stage; dataset sizes; tune-split 73.4 vs 76.0; contents of Gemini round 5; the one changed line in Exp 08 `results.md` (no previous version to compare); the 00/03/05 test suites |

## 2. Findings

### Blocker

**1. The Exp 10 pre-registration time is contradicted by the cells' own records.**
- `experiments/10_*/PREREG.md`:3 says: "**Frozen:** 12-13-2026 23:00 PT, before any Exp 10 cell started."
- The cell records say otherwise:
  - `collected/runs10/seq5e6_s1101/slurm.json` starts at `2026-12-13T22:46:55-08:00`, and its `env.json` timestamp is `06:46:57Z`.
  - `seq5e6_s1104/slurm.json` starts at `22:50:38-08:00`.
  - `RUNS.md`:9 says "PREP_OK 22:46:54 PT"; `RUNS.md`:15 says "stopped by me 22:50".
- `PREREG.md`:16 also describes something at 23:00 PT ("the Sherlock runner was offline at 23:00 PT"). That sentence could not have been in commit `7556ea4`, which `RUNS.md`:8 calls the "PREREG commit" and which the cells checked out before 22:46. So either the freeze time is wrong, or the PREREG was edited after launch.
- The paper depends on this claim: `paper/main.tex`:44 ("Protocols, configurations and code hashes were frozen before any measured cell") and :90 ("pre-registered 12-13-2026"). The "survives" and "weakened" verdicts depend on it.
- No results existed at that point (the first cell finished at 01:18), so this is probably benign. The snapshot cannot confirm that.
- Fix:
  1. Show the commit time of `7556ea4` and `git diff 7556ea4 HEAD -- experiments/10_*/PREREG.md`.
  2. If the decision rules are unchanged, correct the header.
  3. Otherwise, disclose the amendment in the paper.

### Major

**1. The committed Exp 11 audit output contradicts Exp 11 `results.md`, and its commit label is wrong.**
- `audit_output.json` reports 670 files and 84,715,515 bytes, with class counts code 132 / docs 139 / other 79.
- Its identifier counts: `<cluster-user>` 117, `/lfs/` 78, `/scratch/users/` 44, hostnames 93, `sherlock` 56, Gmail 32, `/dfs/` 4.
- `results.md`:25 and :45–55 report 661 files and 84.6 MB, with 116 / 75 / 41 / 88 / 53 / 31 / 2.
- My emulation explains the gap:
  - Without this commit's 9 new files, it reproduces `results.md`. The one exception is the hostname count, 89 instead of 88, probably from edited docs.
  - With those files, it reproduces the JSON exactly.
- So the JSON was generated on the staged tree, while `git rev-parse HEAD` still returned `fe67949`.
- `README.md`:11 says the JSON is "the audit result for the audited commit named inside it". That is false. `experiments/README.md`:29 and the TLDR repeat "661".

**2. The audit misses identifiers, and its "deposit as is" advice understates what would be published.**
- **Third-party username.** `RUNS.md`:15 names another cluster user ("<third-party-user>'s job"). No pattern catches it.
- **Sherlock node names.** `<node>` and `<node>` appear in 10 files. `snap_host` (`audit_release.py`:51) lists only SNAP hosts.
- **Stanford subdomain addresses.** The `stanford_address` pattern (:49) requires `@stanford.edu`, so it misses `<email>` (`experiments/08_*/plan/plan.md`:28).
- **Case sensitivity.** `sherlock` (:50) is case-sensitive, so "Sherlock" is never counted.
- **Unscanned files.** Files without a text suffix are never scanned (:27). I checked the PDFs myself and they are clean.
- **Incomplete rationale.** `results.md`:67 justifies "deposit the tagged commit as is" because the identifiers are "a cluster account name and paths". That omits two personal Gmail addresses (39 and 24 occurrences, in 31 files at the audited commit) and 4 local Mac home paths.

**3. 165 per-item benchmark generations are still committed, against `AGENTS.md`.**
- The files are 46.7 MB of `items_*.jsonl`, all from Exp 10. They hold model outputs on GSM8K, MATH-500, ARC-Easy, MMLU and UltraFeedback test items.
- Exp 11 identified this but left it unresolved.
- There is no per-benchmark license review, `LICENSE` has no copyright holder line, and there is no `NOTICE` file or CC-BY declaration.
- This must be resolved before an SDR deposit. The manifest is correct, so removing the files loses no integrity.

**4. The paper can't be posted as it stands.**
- `main.tex`:11 and :121 contain `\todo` macros. They render as red "[TODO: …]" in the rebuilt PDF, which is identical to the committed one.
- Item B5 (authors, affiliations, advisor sign-off) is open.
- The date line (:12) says "Draft v3, December 14, 2026", while `README.md` calls it v3.2.
- No release tag exists.

**5. The paper describes how the Exp 10 decision rules were applied inconsistently.**
- `PREREG.md`:33 says that when the hardware check flags results as unreliable, "the verdict then uses only the direction of H10-A1."
- The abstract (`main.tex`:18) says both "the pre-registered rule is met only because the lower bound is just above 0" and "read by direction only".
- For H10-B1:
  - The fallback rule doesn't cover it, yet the paper reads it "by direction only".
  - The paper still gives it the interval-threshold label "weakened", decided by a 0.10 pp margin (3.90 vs 4.0).
  - That margin is tiny next to the 2.88 pp drift between H100 and H200.
- The paper argues (:101) that a real H200 penalty would overstate these contrasts. A penalty of 1.44–2.88 pp would push the J-R1 lower bound (+0.43) below 0, which flips H10-A1 to "attributed to the LR confound".
- Suggested wording: "direction positive (pre-registered fallback)".

**6. The title, `README.md` and the Exp 09 fragment overclaim.**
- The title says "Work-Matched Negative Result". But in Exp 03, the only work-matched experiment, the pre-registered confirmatory contrast favours the joint method: +2.91, p = 0.03125.
- In Exp 03, three joint arms tie staged replay on GSM8K:
  - aioli −0.61 [−2.77, +1.56]
  - smooth_joint −0.73 [−2.14, +0.67]
  - fixed_joint −1.52 [−3.06, +0.03]
- Two of them beat it on ARC-Easy: aioli +1.96 [+0.94, +2.99] and fixed_joint +1.45 [+0.36, +2.54].
- The confirmed staging win (Exp 08) is microbatch-matched, at learning rate 5e-6 only, and staging used less work.
- `README.md`:16 and `latex/results/09_*.tex`:5,8 call the hypothesis "**false**". That is stronger than the paper's own conclusion: "modest retention knob, not a replacement."

### Minor

1. Two documented commands don't run everywhere:
   - `audit_release.py` can't run outside a git checkout, so it can't re-audit an SDR tarball.
   - `sha256sum` isn't on macOS; `shasum -a 256 -c` works.
2. `experiments/README.md`:5 ends mid-sentence with ";".
3. Exp 11 `results.md` has two small problems:
   - Line 4 uses "CST", while `AGENTS.md` requires `America/Los_Angeles` dates.
   - §4 points to `mega_qa/`, which doesn't exist.
4. `PREREG.md`:25 lists WikiText NLL as a secondary metric, but neither Exp 10 `results.md` nor the paper reports it, even though `items_wikitext.jsonl` exists.

## 3. Areas with no findings

- **Arithmetic and statistics (B):** none. Every interval and p-value recomputes. Pairing, the pre-registered pooling, the claimed minimum p values and the labelling of unadjusted p-values as descriptive are all correct.
- **LaTeX fragments (E):** none. Numbers and wording match the `results.md` files, and both documents compile cleanly.
- **Credentials:** none found.

## What must change first

1. Resolve the Exp 10 freeze timeline.
2. Regenerate `audit_output.json` on the commit it names, or relabel it, and widen the identifier patterns.
3. Decide what to do with the per-item dumps and the personal identifiers.
4. Finish B5 and remove the `\todo` macros.
5. Bring the Exp 10 verdict wording and the title in line with the pre-registered rules and with what the data supports.

VERDICT: DO-NOT-MERGE
