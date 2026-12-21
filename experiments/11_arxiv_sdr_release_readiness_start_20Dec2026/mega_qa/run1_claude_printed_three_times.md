The review finds one blocker, so I'm returning DO-NOT-MERGE. The blocker is an easy fix and touches no paper number: a test that the docs tell you to run fails on any machine. Every number in the paper reproduced exactly when I recomputed it from the raw files. The real work before arXiv and SDR is in how the paper describes the Exp 10 verdicts, a pre-registration timestamp, the Exp 11 audit files, and the deposit's privacy and policy decisions.

Two of my side checks did not finish in time: the technical-report LaTeX compile and a full link audit of the changed docs. Those are marked NOT CHECKED below. For transparency, early on I briefly wrote two scratch files to `/tmp`, outside the snapshot; I deleted them.

## 1. What I verified

**A. Paper claims against evidence**
- PASS: `python3 paper/verify_paper_numbers.py` and `python3 experiments/09_*/verify_verdict.py` both exit 0. Their outputs are byte-identical to the committed output files, and the hash pins match.
- PASS: I recomputed every number in the abstract, Tables 1–3, §4 and the conclusion with my own code (my own t quantiles: 4.302653 and 2.570582; exact sign-flip enumeration). Sources were `cell_summaries_final.json`, the Exp 07/08 `cell_metrics.json` and the Exp 10 `summary.json` files. All match to two decimals.
- PASS: Exp 10 GSM8K, MATH-500 and ARC-Easy accuracies recomputed from the 165 per-item dumps equal `summary.json` for all 11 cells.
- PASS: Table 1's Pass column, the LC-AUC values, about 138 sequential RL updates, 28.4% controller overhead, Aioli weights 0.226–0.277, J-R1 guard never fired (PT NLL fell to 0.913×), RL failure rate worse in 12/12 (`train.py:512`), the 11.85 pp PT-stage drop, tune split 73.44 vs 75.98, work totals, 973/1,319 truncations, data split sizes.
- PASS: Exp 08 CONFIRMED follows `PROTOCOL.md` §6 (sha256 `27730bd9…` matches). Fresh seeds give +5.76, +11.52, +12.43; pooled +10.12 [+7.48, +12.76], p = 0.03125.
- PASS: Exp 10 threshold margins: Part B lower bound 3.898 (0.102 short of +4); Part A lower bound 0.429.
- PASS: Exp 10 treatment fidelity. The three Part B cells ran exactly 352/326/200/401 microbatches at peak lr 1e-6, with identical objective order and example IDs. All 11 cells ran commit `7556ea4` with no resumes.
- PASS: the paper rebuilds in a scratch copy (`pdflatex` twice, no warnings), has 11 pages, and its text is identical to the committed `main.pdf`. The bibliography has 26 entries, all cited.

**B. Statistics:** decision rules checked against Exp 08 `PROTOCOL.md`, Exp 10 `PREREG.md` and Exp 03 `PROTOCOL.md`. Findings below.

**C. Release hygiene**
- PASS: `sha256sum -c ITEMS_SHA256SUMS.txt` gives 165/165 OK, and the manifest matches the 165 item files in the repo.
- PASS: broad credential scan of every file, any suffix (HF, `sk-`, GitHub including `github_pat_`, AWS, Google, Slack, private keys, JWT, W&B, generic key/secret/password/token assignments). Zero credentials; the only hit is the regex literal inside `audit_release.py`.
- FAIL: the audit has false negatives, and its committed output disagrees with `results.md` (M3, M4).
- NOT CHECKED: metadata of `latex/mega_tech_report.pdf` and the figure PDFs.

**D. Documentation**
- PASS: `cmp -s AGENTS.md CLAUDE.md` (sha256 `962b5605…`). Root README items 7–9 match my recomputation.
- PASSES: Exp 03 pytest suites (23 passed, 2 skipped; 11 passed), `test_jr1_campaign` (5 OK), Exp 05 `p05` (9 passed), Exp 08 (9 passed), Exp 11 audit tests (5 passed).
- FAILS: `jr1.test_train jr1.test_data` (Blocker B1 below); `experiments/00_program` unittest (environment causes only; m10).
- `audit_release.py` exits 1 here only because the snapshot has no `.git`.
- NOT CHECKED: a full link and path audit of `experiments/README.md` and `docs/agent-docs/*.md`.

**E. LaTeX fragments**
- PASS: every number in `latex/results/08_*.tex`, `09_*.tex` and `10_*.tex` appears in the matching `results.md` or the recomputation outputs. The only unmatched values were formatting (column widths, timestamps).
- NOT CHECKED: compiling `latex/mega_tech_report.tex`.

## 2. Findings

### Blocker

**B1. A documented test fails on every machine.**
- `docs/agent-docs/build-and-dev.md:22` (changed in this commit) documents `python -m unittest jr1.test_train jr1.test_data -v`.
- `jr1/test_data.py:78-82` (`test_prompt_matches_campaign_copy`) expects `jr1_campaign.py` to contain the single line `return "<PREFIX>" + question + "\nAnswer:"`.
- `jr1_campaign.py:678-682` splits that return over two lines and uses `question.strip()`, so the string is never found. Run alone, the test gives `Ran 1 test … FAILED (failures=1)`.
- The suite's other two errors are environmental: `pyahocorasick` is missing on this machine (it is declared in `jr1/sherlock/requirements-top.txt:9`).
- The previous record (Exp 08 `FIX_DONE.md`) ran `jr1.test_train test_jr1_campaign`, not `jr1.test_data`.
- Also, the `jr1/data.py:105` comment "Verbatim copy of jr1_campaign.prompt()" is no longer true.
- Fix: make the test whitespace-tolerant or align the two prompt functions, or remove `jr1.test_data` from the documented command.

### Major

**M1. The paper misstates how the Exp 10 pre-registered rules produced its verdicts.**
- `PREREG.md` H10-A2 says that if the drift check fails, "the verdict then uses only the direction of H10-A1". That override covers H10-A1 only.
- The abstract (`main.tex:18`) instead says "the pre-registered rule is met only because the lower bound is just above 0" for Part A. It then says both contrasts "are read by direction only", yet scores Part B "weakened" by its interval threshold. `main.tex:101` repeats "the verdicts below then rest on the direction of each contrast".
- Correct reading: Part A **survives** on direction only; Part B is **weakened** by the interval rule; both are flagged unreliable.
- Sensitivity, descriptive only (the PREREG forbids subtracting drift): shifting by the mean anchor drift of −2.16 pp gives J-R1 − sequential(5e-6) = +1.55 [−1.73, +4.84], which includes 0. So "survives" rests entirely on direction.

**M2. The Exp 10 pre-registration timestamp is contradicted by the cells' own receipts.**
- `PREREG.md:3` says "Frozen: 12-13-2026 23:00 PT, before any Exp 10 cell started".
- `env.json` shows `seq5e6_s1101` started at 06:46:57Z (22:46:57 PT) and `seq5e6_s1104` at 22:50:40 PT. `RUNS.md:9` records `PREP_OK 22:46:54 PT`.
- `PREREG.md:16` contains text written at or after 23:00 PT ("runner was offline at 23:00 PT"). So the committed file post-dates the launch of two measured cells.
- Cells ran `7556ea4`, which `RUNS.md:8` calls the "PREREG commit". So a version did exist earlier, but the paper's claims (`main.tex:44`, `:90`) need proof.
- Fix: diff `git show 7556ea4:…/PREREG.md` against the current file, correct the freeze time, and cite the commit in the paper. No result existed before 01:18 PT.

**M3. The Exp 11 evidence files disagree with each other.**
- `results.md` §2 (line 24) reports 661 files and 84.6 MB (code 130, docs 133, other 78). Its identifier counts are `<cluster-user>` 116, `/lfs/` 75, `/scratch/users/` 41, hosts 88, sherlock 53, gmail 31, `/dfs/` 2.
- `audit_output.json`, with the same `audited_commit fe67949…`, reports 670 files and 84,715,515 bytes (code 132, docs 139, other 79). Its counts are 117 / 78 / 44 / 93 / 56 / 32 / 4.
- The JSON also counts hits in the Exp 11 files themselves, so it was evidently run with the 9 new files already staged. The Exp 11 README's claim that it is "the audit result for the audited commit named inside it" is therefore false.
- `results.md` mentions one `\todo`, but the JSON reports `open_todo_macros: 2`. The second, at `main.tex:121` ("scrub cluster paths before an SDR deposit"), contradicts Exp 11 decision 3 ("deposit … as is").

**M4. The audit misses identifiers (false negatives).**
- The `sherlock` regex is case-sensitive (`audit_release.py:50`). Of 80 files containing "Sherlock", 46 are never counted (for example `AGENTS.md`, `experiments/README.md`, `latex/results/03–08_*.tex`).
- There is no check for third-party identifiers. `experiments/10_*/RUNS.md:15` names another cluster user ("<third-party-user>'s job").
- PDFs and files without a listed suffix are not scanned (lines 27 and 127).
- The "no verify/analyze script reads item dumps" check (lines 142-144) only looks for a literal string. The conclusion still holds: the paper's scripts read only metrics files (`verify_paper_numbers.py:57`, `verify_verdict.py:11-12`).

**M5. The SDR deposit conflicts with the repository's own policy.**
- 165 `items_*.jsonl` files (46.7 MB, all under Exp 10) violate `AGENTS.md`'s "never commit raw per-item dumps". Each record holds the model's generation and the benchmark's gold answer (for example `gsm8k:test:0`).
- Exp 09 S4 (`results.md:87`) asks to remove SUNetIDs, internal hostnames, Mac paths and agent logs.
- Exp 11 recommends depositing "as is", describing the identifiers as "a cluster account name and paths". They also include gmail addresses (31 files), a Mac home path (4 files, in `paper/qa/` and `CKPT_MASTER_*`), the third-party username, and agent transcripts. This commit also adds a hostname in `latex/results/10_*.tex`.
- arXiv is unaffected. The SDR package needs a curated copy.

**M6. The framing outruns the Exp 03 data.**
- The best pre-registered joint method, Aioli, is statistically tied with staged replay on GSM8K: −0.61 [−2.77, +1.56], p = 0.625. It beats replay on ARC-Easy (+1.96 [+0.94, +2.99]) and LC-AUC (66.27 vs 56.53).
- The abstract reports only J-R1's −2.14 against replay. The body (`main.tex:61`) does mention the tie.
- README item 8 and Exp 09 `results.md:28` call the hypothesis "false". Exp 09's own hypothesis (`results.md:11`) is "matches or beats … while retaining", which the Aioli result does not contradict.
- Fix: put the tie in the abstract and say "not supported" instead of "false".

### Minor
- **m1.** Exp 08's pooled p includes the three exploratory seeds; fresh seeds alone cannot go below p = 0.25. This was pre-registered and the verdict is correct, but the paper should say it.
- **m2.** Two confirmatory contrasts are each judged at 0.05, and the sign-flip floor at n = 6 is 0.03125, so neither would survive even a Bonferroni correction across the two. Worth one sentence.
- **m3.** Intervals cover seed variance only; the pre-registered secondary item bootstraps (Exp 03 `PROTOCOL.md:115`) are not reported. Exp 10's pairing by seed is nominal (correlation −0.16), though a Welch interval gives the same conclusion.
- **m4.** `main.tex:12` says "Draft v3, December 14" while README and Exp 11 say v3.2. Remove "Draft" before arXiv.
- **m5.** `main.tex:40` says "Exps 03–08" ran on H100, but that range includes Exps 05 and 06. Write "Exps 03, 04, 07, 08".
- **m6.** `paper/make_fig1.py` never calls `ax.grid(True)`, and ax1's label lacks split and denominator (the `AGENTS.md` plot rule).
- **m7.** `main.tex:121` says the scripts recompute "every benchmark mean". LC-AUC, RL-update counts and work totals are only quoted (Exp 09 `results.md:54`). They match my recomputation.
- **m8.** Trainer commit `22e2a426` is not in public history. `docs/agent-docs/branch-audit.md:28` maps it to public commits `e7c48b9`/`dde4702`; the paper should say so.
- **m9.** `PREREG.md:21` promises GPU-h, but Exp 10 `results.md` has none. The `RUNS.md:34-35` rsync excludes item files and logs, yet both are committed.
- **m10.** The `experiments/00_program` suite (`build-and-dev.md:13`) fails here for environmental reasons: Linux `/proc` (4 errors), uncommitted `data/prepared` (3 errors), and an exact float comparison in `test_aioli` (16.0 vs 15.999999999999996). The docs should state these prerequisites.
- **m11.** Exp 03 `PROTOCOL.md:38` omits the `\nAnswer:` suffix that all the code appends.
- **m12.** `audit_release.py` cannot run without git, so it fails on an exported tarball such as the SDR package itself.

## 3. Areas with no findings
- **E (LaTeX fragments):** No findings. Numbers and verdict words match the three `results.md` files; the compile was not checked.
- **A (paper numbers):** No numeric findings. All values, signs, denominators and rounding reproduce from the raw files.

VERDICT: DO-NOT-MERGE

I've folded the completed documentation and LaTeX pass into the report; it replaces my previous one. The verdict is unchanged: one blocker, so DO-NOT-MERGE. The blocker is a quick fix and changes no number in the paper. The work that matters before arXiv and SDR is in the Major list: how the paper describes the Exp 10 verdicts, a pre-registration timestamp, stale status files, and the deposit's privacy and policy decisions.

Every number in the paper reproduced exactly when I recomputed it from the raw files.

Two process notes. A broad identifier sweep is still running. It covers PDF metadata of the technical report and figures, and finer-grained identifier counts. Those items are marked NOT CHECKED. Early on I briefly wrote two scratch files to `/tmp`, outside the snapshot. I deleted them.

## 1. What I verified

### A. Paper claims against the raw data
- **PASS: the repository's own verifiers.**
  - `python3 paper/verify_paper_numbers.py` and `python3 experiments/09_*/verify_verdict.py` both exit 0.
  - Their output is byte-identical to the committed output files, and the input hashes match their pins.
- **PASS: my own recomputation.**
  - I recomputed every number in the abstract, Tables 1–3, §4 and the conclusion with my own code.
  - That includes my own t quantiles (4.302653 and 2.570582) and an exact sign-flip enumeration.
  - Sources: `cell_summaries_final.json`, the Exp 07/08 `cell_metrics.json` files and the Exp 10 `summary.json` files. Everything matches to two decimals.
- **PASS: Exp 10 from the per-item dumps.** Accuracies on GSM8K, MATH-500 and ARC-Easy, recomputed from the 165 item files, equal `summary.json` in all 11 cells.
- **PASS: smaller claims.** All of these match the raw data:
  - Table 1's Pass column and the LC-AUC values.
  - About 138 RL updates for sequential, and 28.4% controller overhead.
  - Aioli's final weights stay within 0.226–0.277.
  - The J-R1 guard never fired (PT NLL fell to 0.913× its starting value).
  - RL failure rate worse in 12/12 cells (defined at `train.py:512`).
  - The 11.85 pp drop during the PT stage, and tune-split scores of 73.44 vs 75.98.
  - Work totals, 973/1,319 truncations and the data split sizes.
- **PASS: Exp 08 CONFIRMED** follows the frozen rule in `PROTOCOL.md` §6 (hash `27730bd9…`).
  - Fresh seeds: +5.76, +11.52 and +12.43.
  - Pooled: +10.12 [+7.48, +12.76], p = 0.03125.
- **PASS: Exp 10 threshold margins.** Part B's lower bound is 3.898 (0.102 short of +4); Part A's is 0.429.
- **PASS: Exp 10 ran what it says.**
  - The three Part B cells replayed exactly 352/326/200/401 microbatches at peak lr 1e-6, in identical order with identical example IDs.
  - All 11 cells ran commit `7556ea4` with no resumes.
- **PASS: paper rebuild and bibliography.**
  - Rebuilding the paper in a scratch copy (`pdflatex` twice) gives no warnings and 11 pages, with text identical to the committed `main.pdf`.
  - The bibliography has 26 entries, all cited.

### B. Statistics
I checked the decision rules against Exp 03 `PROTOCOL.md`, Exp 08 `PROTOCOL.md` and Exp 10 `PREREG.md`. Findings are below.

### C. Release hygiene
- **PASS:** `sha256sum -c` on `ITEMS_SHA256SUMS.txt`, run as the Exp 11 README documents it, gives 165/165 OK.
- **PASS: no credentials.**
  - I scanned every file regardless of suffix for HF, `sk-`, GitHub, AWS, Google, Slack, private-key, JWT, W&B and generic key/secret/password assignments.
  - The only hit is the regex literal inside `audit_release.py` itself.
- **FAIL:** the audit's committed output disagrees with its `results.md`, and the audit misses identifiers (M3, M4).
- **NOT CHECKED:** metadata of `latex/mega_tech_report.pdf` and the figure PDFs.

### D. Documentation
- **PASS:**
  - `cmp -s AGENTS.md CLAUDE.md` (sha256 `962b5605…`).
  - Every relative link in the changed docs resolves.
  - Headline numbers in README, `experiments/README.md` and `docs/agent-docs/*` match the `results.md` files.
- **PASS: test suites.**
  - Exp 03 pytest: 23 passed with 2 skipped, and 11 passed.
  - `test_jr1_campaign`: 5 OK.
  - Exp 05: all pass.
  - Exp 08: 9 passed.
  - Exp 11: 5 passed.
- **FAIL:** `jr1.test_train jr1.test_data` (B1); the `00_program` suite (environment only, m10); the reproduce command at Exp 11 `results.md:6` (m2); stale Exp 08 status files (M7).
- `audit_release.py` exits 1 here only because the snapshot has no `.git`.

### E. Technical-report fragments
- **PASS:** every number and verdict word in `latex/results/08_*.tex`, `09_*.tex` and `10_*.tex` matches its `results.md`.
- **PASS:** `mega_tech_report.tex` builds (3 passes, 14 pages, no errors or undefined references; only overfull boxes).
- **PASS:** the committed `mega_tech_report.pdf` matches a fresh build and contains the new fragments.

## 2. Findings

### Blocker

**B1. A test the docs tell you to run fails on every machine.**
- `docs/agent-docs/build-and-dev.md:22` (changed in this commit) documents `python -m unittest jr1.test_train jr1.test_data -v`.
- `jr1/test_data.py:78-82` (`test_prompt_matches_campaign_copy`) expects a one-line `return "<PREFIX>" + question + "\nAnswer:"` in `jr1_campaign.py`.
- `jr1_campaign.py:678-682` splits that across two lines and uses `question.strip()`. Run alone, the test fails: `Ran 1 test … FAILED (failures=1)`.
- For the same reason, the comment at `jr1/data.py:105` ("Verbatim copy of jr1_campaign.prompt()") is no longer true.
- The suite's two other errors are environmental: `pyahocorasick` is missing on this machine but is declared in `jr1/sherlock/requirements-top.txt:9`.
- **Fix:** make the test tolerant of formatting, align the two prompt functions, or drop `jr1.test_data` from the documented command.

### Major

**M1. The paper misdescribes how the Exp 10 pre-registered rules produced its verdicts.**
- `PREREG.md` (rule H10-A2): if the hardware-drift check fails, "the verdict then uses only the direction of H10-A1". That override applies to Part A only.
- The abstract (`main.tex:18`) instead justifies Part A with "the pre-registered rule is met only because the lower bound is just above 0". It then says both contrasts "are read by direction only", yet still scores Part B "weakened" using its interval threshold. `main.tex:101` repeats the "direction" wording.
- **Correct reading:** Part A survives on direction only. Part B is weakened under its interval rule. Both are flagged unreliable.
- **Sensitivity (descriptive only):** the PREREG forbids subtracting drift, but doing so with the mean anchor drift (−2.16 pp) gives J-R1 − sequential(5e-6) = +1.55 [−1.73, +4.84]. So "survives" rests entirely on direction.

**M2. The Exp 10 freeze time is contradicted by the cells' own receipts.**
- `PREREG.md:3` says "Frozen: 12-13-2026 23:00 PT, before any Exp 10 cell started".
- `env.json` shows two cells started earlier: `seq5e6_s1101` at 22:46:57 PT and `seq5e6_s1104` at 22:50:40 PT. `RUNS.md:9` records `PREP_OK 22:46:54 PT`.
- `PREREG.md:16` mentions a state "at 23:00 PT", so the committed text was edited after those cells launched.
- All cells ran `7556ea4`, which `RUNS.md:8` calls the PREREG commit, so a version did exist before launch. The paper's claims at `main.tex:44` and `:90` still need the proof.
- **Fix:** diff `git show 7556ea4:…/PREREG.md` against the current file, correct the freeze time, and cite the commit in the paper. No result existed before 01:18 PT, so the rules may still predate every result.

**M3. Exp 11's committed audit output contradicts its own `results.md` and README.**
- `results.md:24` reports 661 files and 84.6 MB (code 130, docs 133, other 78). Its identifier counts are 116, 75, 41, 88, 53, 31 and 2.
- `audit_output.json` claims the same `audited_commit fe67949…` but reports 670 files and 84,715,515 bytes (code 132, docs 139, other 79), with counts 117, 78, 44, 93, 56, 32 and 4.
- Re-running the script's `audit()` on the 670-file tree reproduces the JSON. So it audited the tree with this commit's 9 new files already staged.
- The README's claim that the JSON is "the audit result for the audited commit named inside it" is therefore false, and `--write` cannot regenerate the 661-file figures.
- `results.md` mentions one `\todo`, but the paper has two. The second, at `main.tex:121`, says "scrub cluster paths before an SDR deposit", which contradicts Exp 11's decision 3 ("deposit … as is").

**M4. The audit misses identifiers.**
- The `sherlock` regex at `audit_release.py:50` is case-sensitive. Of 80 files containing "Sherlock", 46 are never counted, including `AGENTS.md`, `experiments/README.md` and `latex/results/03–08_*.tex`.
- It has no check for other people's identifiers. `experiments/10_*/RUNS.md:15` names another cluster user ("<third-party-user>'s job").
- PDFs and files without a listed suffix are never scanned (lines 27 and 127).
- The item-dump reader check at lines 142-144 only looks for a literal string. Its conclusion still holds: the paper's verifiers read only metrics files.

**M5. The SDR deposit conflicts with the repository's own policy.**
- 165 `items_*.jsonl` files (46.7 MB) violate `AGENTS.md`'s "never commit raw per-item dumps". Each record holds a model generation plus the benchmark's gold answer.
- Exp 09 S4 (`results.md:87`) asks to remove SUNetIDs, internal hostnames, Mac paths and agent logs.
- Exp 11 recommends depositing "as is", describing the identifiers as "a cluster account name and paths". The inventory also includes:
  - Gmail addresses (31 files).
  - Mac home paths (4 files, including `paper/qa/gemini_paper_qa_round3-5.md`).
  - The third-party username from M4.
  - Agent transcripts.
- This commit adds a hostname in `latex/results/10_*.tex`.
- The arXiv upload is unaffected. The SDR deposit needs a curated copy.

**M6. The abstract, README and Exp 09 overstate the Exp 03 evidence.**
- In Exp 03, Aioli (the best pre-registered joint method) ties staged replay on GSM8K: −0.61 [−2.77, +1.56], p = 0.625.
- Aioli beats replay on ARC-Easy (+1.96 [+0.94, +2.99]) and on LC-AUC (66.27 vs 56.53).
- The abstract reports only J-R1's −2.14 against replay. The body does mention the tie (`main.tex:61`).
- README item 8 and Exp 09 `results.md:28` call the hypothesis "false". Exp 09's own statement of the hypothesis (`results.md:11`) is "matches or beats … while retaining", which Aioli's result does not refute.
- **Fix:** put the tie in the abstract, and say "not supported" instead of "false".

**M7. Exp 08's README and checkpoint file still say the experiment hasn't launched.**
- `experiments/08_*/README.md:6`: "Status: STAGED (PRE-LAUNCH) - `0/9` … cells run".
- `CKPT_exp08.md`: "Status: PREPARATION", "Slurm job ID: pending submission".
- These contradict the same folder's `results.md:4` (COMPLETE 9/9, array 54358695), the indexes and the paper's confirmatory claim. `AGENTS.md` requires the checkpoint file to be kept current.

### Minor

- **m1. The B4 status is overstated.**
  - Gemini round 5 reviewed "Draft v3.1" (`gemini_paper_qa_round5.md:1`).
  - The paper prints "Draft v3" (`main.tex:12`), and the docs say v3.2, a version no file defines.
  - Exp 11 marks B6 "re-checked by mega QA" and points to a §4 result, but §4 says pending and `mega_qa/` does not exist.
  - Remove "Draft" before arXiv.
- **m2. Broken command in Exp 11.** `results.md:6` says to run `sha256sum -c ITEMS_SHA256SUMS.txt` "from the repository root", which fails. The README's form works.
- **m3. Exp 08 pooling.** The pooled p includes the three exploratory seeds; the fresh seeds alone cannot go below p = 0.25. This was pre-registered, but the paper should say so.
- **m4. Multiple comparisons.** The two confirmatory contrasts are each judged at 0.05. With six seeds the smallest possible p is 0.03125, so neither would survive a Bonferroni correction across the two.
- **m5. Interval coverage.**
  - Intervals cover seed variance only. The item bootstraps that Exp 03 `PROTOCOL.md:115` pre-registered as secondary are not reported.
  - Exp 10's pairing by seed is nominal (correlation −0.16), though a Welch test gives the same conclusion.
- **m6. Paper wording.**
  - `main.tex:40` says "Exps 03–08", which wrongly includes Exps 05 and 06.
  - `main.tex:121`, `architecture.md:19` and `build-and-dev.md:3,41` overstate what the scripts and tests do: LC-AUC and work totals are quoted, not recomputed, and `analyze_exp10.py` rewrites its output file.
- **m7. Figure rule.** `paper/make_fig1.py` never calls `ax.grid(True)`, which `AGENTS.md` requires.
- **m8. Trainer commit.** Commit `22e2a426` is not in the public history. The paper should name the public equivalents, `e7c48b9` and `dde4702` (per `branch-audit.md:28`).
- **m9. Missing GPU hours.**
  - Exp 08 and Exp 10 report no GPU hours, although `PREREG.md:21` promised them for Exp 10.
  - The rsync command in `RUNS.md:34-35` excludes the item files and logs that were in fact committed.
- **m10. Environment-dependent suite.** The `00_program` suite fails on macOS:
  - Linux-only `/proc` reads.
  - Data under `data/prepared` that is not committed.
  - An exact float comparison: 15.999999999999996 vs 16.0.
  - The docs should state these prerequisites.
- **m11. Stale or imprecise index docs.**
  - README:17 and `experiments/README.md:28` say "0.10 pp below +4" where they mean the lower bound, and call the anchors unreliable where they mean the contrasts.
  - `10_*.tex:5,8` say "lr-matched interleaved" and "removes" the objections; the paper now says "tests".
  - The "Arm (H200)" table includes the base model, which ran on H100.
  - The Exp 09 and Exp 10 status lines are stale.
  - The technical report has no Exp 11 fragment.
- **m12. LaTeX polish and frozen-protocol drift.**
  - Overfull boxes in the 08 and 09 fragments, and straight quotes in `mega_results.tex:11`.
  - Exp 03 `PROTOCOL.md:38` omits the `\nAnswer:` suffix that all the code appends.

## 3. Areas with no findings
- **A (paper numbers):** No findings. Every value, sign, denominator and rounding reproduces from the raw files.
- **E (fragment numbers and compile):** No findings beyond the wording and polish items in m11 and m12.

VERDICT: DO-NOT-MERGE

All the spot-checks hold. The Google Doc link is in three files. The pinned Exp 03 input contains Sherlock node names such as `<node>`. `p05_results.tgz` (254 entries) is never scanned by the audit. The squeue file lists other people's job names. No temporary folders remain in the snapshot.

Here is the final consolidated report. It replaces my two earlier ones.

---

**This commit is not yet a sound basis for an arXiv posting or an SDR deposit.**

- **One blocker, an easy fix.** A test that the updated docs tell you to run fails on every machine. It changes no paper number.
- **The paper's numbers are correct.** Every value I recomputed from the raw files matches.
- **What must change before arXiv:** how the paper describes the Exp 10 verdicts, a pre-registration timestamp, the framing of the Exp 03 result, stale status files, and the two `\todo` markers.
- **What must change before SDR:** a curated, scrubbed and licensed package. Exp 11's audit undercounts what has to be scrubbed.

Two process notes. Early on I briefly wrote two scratch files to `/tmp`, outside the snapshot, and deleted them. Two read-only helper passes covered the docs/LaTeX checks and the release-hygiene sweep; I re-checked every helper claim I cite below.

## 1. What I verified

**A. Paper claims against the raw data**
- PASS: `python3 paper/verify_paper_numbers.py` and `python3 experiments/09_*/verify_verdict.py` both exit 0. Their outputs are byte-identical to the committed output files, and the input hashes match their pins.
- PASS: I recomputed every number in the abstract, Tables 1–3, §4 and the conclusion with my own code. That includes my own t quantiles (4.302653 and 2.570582) and an exact sign-flip enumeration. Sources were `cell_summaries_final.json`, the Exp 07 and Exp 08 `cell_metrics.json` files, and the Exp 10 `summary.json` files. Everything matches to two decimals.
- PASS: Exp 10 accuracies recomputed from the 165 per-item dumps (GSM8K, MATH-500, ARC-Easy) equal the `summary.json` values for all 11 cells.
- PASS: these smaller claims also match the raw data:
  - Table 1's Pass column and the LC-AUC values.
  - About 138 RL updates for sequential, and 28.4% controller overhead.
  - Aioli's final weights stay within 0.226–0.277.
  - The J-R1 guard never fired (PT NLL fell to 0.913× its start).
  - RL failure rate worsened in 12/12 cells, as defined at `train.py:512`.
  - The 11.85 pp drop during the PT stage, and tune-split scores of 73.44 vs 75.98.
  - Work totals, 973/1,319 truncations and the data split sizes.
- PASS: Exp 08's CONFIRMED verdict follows the frozen rule in `PROTOCOL.md` §6 (hash `27730bd9…`).
  - Fresh seeds: +5.76, +11.52 and +12.43.
  - Pooled: +10.12 [+7.48, +12.76], p = 0.03125.
- PASS: Exp 10's threshold margins. The Part B lower bound is 3.898 (0.102 short of +4); the Part A lower bound is 0.429.
- PASS: Exp 10 ran what it says. All three Part B cells replayed exactly 352/326/200/401 microbatches at peak lr 1e-6, with identical order and example IDs. All 11 cells ran commit `7556ea4` with no resumes.
- PASS: rebuilding the paper (`pdflatex` twice) gives no warnings, 11 pages, and text identical to the committed `main.pdf`. The 26 bibliography entries are all cited.

**B. Statistics:** I checked the decision rules against Exp 03 `PROTOCOL.md`, Exp 08 `PROTOCOL.md` and Exp 10 `PREREG.md`. Findings are below.

**C. Release hygiene**
- PASS: the item manifest. `sha256sum -c` (run as the Exp 11 README documents it) and `shasum -a 256 -c` both give 165/165 OK. No item file is missing from the manifest.
- PASS: no credentials. I scanned all 670 files, regardless of suffix, plus PDF streams, PNG chunks and the `.tgz` members. Patterns covered HF, OpenAI/Anthropic, GitHub, AWS, Google, Slack, JWT, W&B, private keys and key/secret/password assignments. The only hits are the audit's own regex literals.
- PASS: no file is larger than 10 MB, and there are no weights, checkpoints or pickles. PDF metadata and PNG text chunks are clean.
- PASS: no script in the recomputation chain reads the item dumps or `log.jsonl`. They can be removed without breaking reproduction.
- FAIL: the audit's committed output contradicts its own `results.md`, and its identifier inventory is incomplete (M3, M4).

**D. Documentation**
- PASS: `cmp -s AGENTS.md CLAUDE.md` (sha256 `962b5605…`). Every relative link in the changed docs resolves, and the headline numbers in the changed docs match the `results.md` files.
- PASS: these test suites:
  - Exp 03 pytest: 23 passed with 2 skipped, and 11 passed.
  - `test_jr1_campaign`: 5 OK.
  - Exp 05: all pass.
  - Exp 08: 9 passed.
  - Exp 11: 5 passed.
- FAIL:
  - `jr1.test_data` (B1).
  - The `00_program` suite, for environment reasons only (m10).
  - The checksum command at Exp 11 `results.md:6` (m2).
  - Stale Exp 08 status files (M7).
- `audit_release.py` exits 1 here only because the snapshot has no `.git`.

**E. Technical-report fragments**
- PASS: every number and verdict word in `latex/results/08_*.tex`, `09_*.tex` and `10_*.tex` matches its `results.md`.
- PASS: `mega_tech_report.tex` builds (3 passes, 14 pages, no errors or undefined references).
- PASS: the committed PDF matches a fresh build.

## 2. Findings

### Blocker

**B1. A documented test fails on every machine.**
- `docs/agent-docs/build-and-dev.md:22` (changed in this commit) documents `python -m unittest jr1.test_train jr1.test_data -v`.
- The test at `jr1/test_data.py:78-82` (`test_prompt_matches_campaign_copy`) expects a one-line `return "<PREFIX>" + question + "\nAnswer:"` inside `jr1_campaign.py`.
- `jr1_campaign.py:678-682` splits that return over two lines and uses `question.strip()`. Run alone, the test fails: `Ran 1 test … FAILED (failures=1)`.
- The comment at `jr1/data.py:105`, "Verbatim copy of jr1_campaign.prompt()", is therefore also false.
- The suite's other two errors come only from this environment: `pyahocorasick` is missing here but declared at `jr1/sherlock/requirements-top.txt:9`.
- Fix: align the two prompt functions, make the test tolerant of formatting, or drop `jr1.test_data` from the documented command.

### Major

**M1. The paper misdescribes how the Exp 10 pre-registered rules produced its verdicts.**
- The PREREG rule H10-A2 says that if the hardware-drift check fails, "the verdict then uses only the direction of H10-A1". That override covers Part A only.
- The abstract (`main.tex:18`) instead justifies Part A with "the pre-registered rule is met only because the lower bound is just above 0".
- The abstract then says both contrasts "are read by direction only", yet scores Part B "weakened" using its interval threshold. `main.tex:101` repeats the "direction" wording.
- The correct statement: Part A survives on direction only, Part B is weakened by its interval rule, and both are flagged unreliable.
- Sensitivity check (descriptive only, since the PREREG forbids subtracting drift): subtracting the mean anchor drift of −2.16 pp gives J-R1 − sequential(5e-6) = +1.55 [−1.73, +4.84]. So "survives" rests entirely on direction.

**M2. The Exp 10 freeze time is contradicted by the cells' own receipts.**
- `PREREG.md:3` says "Frozen: 12-13-2026 23:00 PT, before any Exp 10 cell started".
- `env.json` shows two cells started earlier: `seq5e6_s1101` at 22:46:57 PT and `seq5e6_s1104` at 22:50:40 PT. `RUNS.md:9` records `PREP_OK 22:46:54 PT`.
- `PREREG.md:16` describes a state "at 23:00 PT", so the committed text was edited after those cells launched.
- All cells ran `7556ea4`, which `RUNS.md:8` calls the PREREG commit, so a version did exist before launch. But the paper's claims (`main.tex:44`, `:90`) need that proved.
- Fix: diff `git show 7556ea4:…/PREREG.md` against the current file, correct the freeze time, and cite the commit in the paper. No result existed before 01:18 PT, so the decision rules may still predate every result.

**M3. Exp 11's committed `audit_output.json` contradicts its own `results.md` and README.**
- `results.md:24` reports 661 files and 84.6 MB (code 130, docs 133, other 78). Its identifier counts are 116/75/41/88/53/31/2.
- The JSON claims the same commit (`fe67949…`) but reports:
  - 670 files and 84,715,515 bytes;
  - code 132, docs 139, other 79;
  - identifier counts 117/78/44/93/56/32/4.
- Re-running the script's `audit()` on the 670-file tree reproduces the JSON. So the JSON audited the tree with this commit's 9 new files already staged.
- The README's claim that the JSON is "the audit result for the audited commit named inside it" is therefore false. Every re-run will also count hits inside the audit's own files.
- `results.md` mentions one `\todo`, but the paper has two. The second, at `main.tex:121`, says "scrub cluster paths before an SDR deposit", which contradicts Exp 11's decision 3 to "deposit … as is".

**M4. The audit misses identifiers, so its "deposit as is" recommendation rests on an incomplete inventory.**
- The `sherlock` regex at `audit_release.py:50` is case-sensitive. 46–47 files that say only "Sherlock" are never counted.
- Sherlock node names are not checked, for example `<node>` inside the pinned `cell_summaries_final.json`.
- Slurm job IDs are not checked. They appear in two pinned inputs, so 13 of the 14 pinned inputs carry an identifier, not 12.
- `/home/users/…` paths in Exp 05 files are not reported as paths.
- A link-shared Google Doc appears at `README.md:29`, `overview.md:8` and `original_proposal.md:11`. Its sharing setting needs checking before a permanent deposit.
- A third-party cluster username appears at `experiments/10_*/RUNS.md:15` ("<third-party-user>'s job").
- `squeue_cells_11-02-2026_0653.txt` lists other people's jobs (`e18b_*`, `rl4cv-*`).
- `p05_results.tgz` is never opened. It has 254 entries, many containing the username and `/scratch/users/` paths, and its tar headers record the owner.
- PDF text is never scanned. For example, `mega_tech_report.pdf` contains "host skampere2" and job IDs.
- 17 probe strings went undetected by `scan_text` (including a W&B key, a JWT, a Slack webhook and `password=`), and no test covers a false negative. The "0 credentials" conclusion still holds by my independent scan.

**M5. The SDR deposit conflicts with the repository's own policy and is unlicensed.**
- 165 `items_*.jsonl` files (46.7 MB) violate `AGENTS.md`'s "never commit raw per-item dumps". They hold no question text, but they do contain:
  - every GSM8K and MATH-500 gold answer, and ARC/MMLU gold labels;
  - about 18 MB of generations that often restate the question.
- Exp 09 S4 (`results.md:87`) asks to remove SUNetIDs, hostnames, Mac paths and agent logs.
- Exp 11 instead describes the identifiers as "a cluster account name and paths". The inventory also includes:
  - two personal Gmail addresses (32 files);
  - Mac home paths (4 files);
  - the third-party items in M4;
  - agent transcripts (`paper/qa/*`, `CKPT_MASTER_*`).
- Licensing (Exp 09 S2) is open:
  - `LICENSE:189` is still the template "Copyright [yyyy] [name of copyright owner]";
  - there is no NOTICE or CITATION file;
  - there is no CC-BY or benchmark-terms statement anywhere.
- The arXiv upload (`paper/` only) is unaffected. The SDR deposit needs a curated, scrubbed and licensed package.

**M6. The abstract, README and Exp 09 overstate the Exp 03 evidence.**
- In Exp 03, Aioli (the best pre-registered joint method) ties staged replay on GSM8K: −0.61 [−2.77, +1.56], p = 0.625.
- Aioli beats replay on ARC-Easy (+1.96 [+0.94, +2.99]) and on LC-AUC (66.27 vs 56.53).
- The abstract reports only J-R1's −2.14 against replay. The body does mention the tie (`main.tex:61`).
- README item 8 and Exp 09 `results.md:28` call the hypothesis "false". But Exp 09's own statement of it ("matches or beats … while retaining", `results.md:11`) is not refuted by the Aioli result.
- Fix: put the tie in the abstract and say "not supported" instead of "false".

**M7. Exp 08's own status files still say the experiment hasn't launched.**
- `experiments/08_*/README.md:6` says "STAGED (PRE-LAUNCH) - `0/9` … cells run".
- `CKPT_exp08.md` says "Status: PREPARATION" and "Slurm job ID: pending submission".
- These contradict the same folder's `results.md:4` (COMPLETE 9/9, array 54358695), the indexes and the paper's confirmatory claim.

### Minor
- **m1. The QA status is overstated.**
  - Gemini round 5 reviewed "Draft v3.1" (`gemini_paper_qa_round5.md:1`).
  - The paper prints "Draft v3" (`main.tex:12`), while the docs say v3.2, a version no file defines.
  - Exp 11 marks B6 "re-checked by mega QA", but its §4 says pending and the `mega_qa/` folder doesn't exist.
  - Remove "Draft" before arXiv.
- **m2. A documented command fails.** Exp 11 `results.md:6` says to run `sha256sum -c ITEMS_SHA256SUMS.txt` from the repository root, but the manifest isn't there. The README's version works. The hostnames row also reproduces as 89 files, not 88.
- **m3. Exp 08 pooling isn't stated plainly.** The pooled p includes the three exploratory seeds, and the fresh seeds alone cannot go below 0.25. This was pre-registered, but the paper should say it.
- **m4. Multiple comparisons.** The two confirmatory contrasts are each judged at 0.05. With six seeds the smallest possible p is 0.03125, so neither would survive a Bonferroni correction across the two.
- **m5. The intervals understate uncertainty.**
  - They cover seed variance only. The item bootstraps pre-registered as secondary (Exp 03 `PROTOCOL.md:115`) are not reported.
  - Exp 10's pairing by seed is nominal (correlation −0.16), though a Welch test gives the same conclusion.
- **m6. Wording overreaches.**
  - `main.tex:40` says "Exps 03–08" ran on H100, which wrongly includes Exps 05 and 06.
  - `main.tex:121`, `architecture.md:19` and `build-and-dev.md:3,41` overstate what the scripts and tests cover. LC-AUC and work totals are quoted, not recomputed, and `analyze_exp10.py` rewrites its output file.
- **m7. Figure 1 breaks the plot rule.** `paper/make_fig1.py` never calls `ax.grid(True)`, which `AGENTS.md` requires.
- **m8. The trainer commit isn't public.** Commit `22e2a426` is not in the public history. The paper should name its public equivalents, `e7c48b9` and `dde4702` (`docs/agent-docs/branch-audit.md:28`).
- **m9. Missing hours and a mismatched collect command.**
  - Exp 08 and Exp 10 report no GPU hours, although Exp 10's `PREREG.md:21` promised them.
  - The Exp 10 rsync command at `RUNS.md:34-35` excludes the item files and logs that were in fact committed.
- **m10. The `00_program` suite fails on macOS.**
  - Some tests read Linux-only `/proc`.
  - Some need uncommitted data under `data/prepared`.
  - One compares floats exactly (16.0 vs 15.999999999999996).
  - The docs should state these prerequisites.
- **m11. Index docs are stale or imprecise.**
  - README:17 and `experiments/README.md:28` say "0.10 pp below +4" where they mean the lower bound, and call the anchors unreliable where they mean the contrasts.
  - The `10_*.tex` fragment says "lr-matched interleaved" and that Exp 10 "removes" the objections; the paper now says "tests".
  - The fragment's "Arm (H200)" table includes the base model, which ran on H100.
  - The Exp 09 and Exp 10 status lines are stale.
  - The technical report has no Exp 11 fragment.
- **m12. Polish.**
  - There are overfull boxes in the 08 and 09 fragments.
  - Exp 03 `PROTOCOL.md:38` omits the `\nAnswer:` suffix that all the code appends.
  - `analyze_paired.py:78` hard-codes an agent scratch path.
  - `audit_release.py` cannot run without git, so it would also fail on an SDR tarball.

## 3. Areas with no findings
- **A (paper numbers):** No findings. Every value, sign, denominator and rounding reproduces from the raw files.
- **E (fragment numbers and compile):** No findings beyond the wording and polish items in m11 and m12.

VERDICT: DO-NOT-MERGE
