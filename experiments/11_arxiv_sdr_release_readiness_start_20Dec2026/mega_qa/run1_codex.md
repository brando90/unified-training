# Independent QA review

**Recommendation: hold both the arXiv submission and the SDR deposit.**

The central numerical results are reproducible. The strongest evidence supports a narrower conclusion about objective ordering in this specific Qwen2.5-1.5B experiment. Several methodological claims exceed the evidence, the stated preregistration chronology is inconsistent with the receipts, and the proposed public deposit would expose identifiers missed by the release audit.

These problems are largely repairable without repeating the training campaign.

## 1. Verification summary

| Check | Result | Evidence |
|---|---|---|
| Paper numerical verifier | PASS | `python3 paper/verify_paper_numbers.py` matched `paper/verify_paper_numbers_output.txt` exactly. |
| Exp 09 numerical verifier | PASS | `python3 experiments/09_*/verify_verdict.py` matched `verify_output.txt` exactly. |
| Independent numerical reconstruction | PASS | Recomputed accuracies from integer correct counts, sample SDs, Student's t intervals, exact sign flips, LC-AUC, preferences and controller diagnostics from the collected JSON. |
| Exp 08 statistical analysis | PASS | Independently checked all 264 interval records and 123 exact p-values in `analysis/analysis_final.json`. |
| Exp 10 analysis | PASS | Ran the analyzer with its output write redirected in memory. Both saved outputs matched. All 11 receipts have zero resumes and matching config hashes. |
| Methodological and preregistration claims | FAIL | Paper and protocol discrepancies detailed below. |
| Per-item manifest | PASS | `sha256sum -c experiments/11_*/ITEMS_SHA256SUMS.txt` passed 165/165. Independent regeneration in memory matched byte-for-byte. |
| Release audit | FAIL | Inventory disagrees with its report. Identifier coverage is incomplete. |
| Credential search | PASS, limited | No actual credential found using the provided patterns and supplemental searches, including the compressed results archive. |
| Documented CPU tests | FAIL | Reproduced failures in `test_aioli.py` and `jr1/test_data.py`, plus missing dependencies and prepared-data errors. |
| Other CPU tests | PASS | Exp 08 9/9, Exp 03/07 analysis 11/11, campaign 5/5, evaluation/head/Sherlock 23 passed with 2 skipped, Exp 05 8 passed with 1 skipped. Four non-Git Exp 11 tests passed. |
| Documentation links and synchronization | PASS | All 104 relative Markdown link occurrences resolved. `cmp -s AGENTS.md CLAUDE.md` succeeded. |
| Paper and technical report compilation | PASS | Both compiled twice in disposable local build directories. Extracted text matched the committed PDFs exactly, 11 and 14 pages respectively. |
| Git history, release tags, external citations and redistribution permissions | NOT CHECKED | The snapshot has no Git history. External access was prohibited. The audit's Git-dependent invocation exited 128. I excluded tests that create Git commits. |
| Original training and complete item-level rescoring | NOT CHECKED | Model weights, original training datasets and most historical item-level evaluations are absent. |

### Independently reconstructed headline results

All differences below are in percentage points. Intervals use paired training seeds, with sample SD and \(t_{0.975,n-1}\). Exact p-values enumerate all \(2^n\) sign assignments.

| Contrast | n | Mean | SD | 95% CI | Positive seeds | Exact p |
|---|---:|---:|---:|---|---:|---:|
| Exp 03 J-R1 − sequential, GSM8K | 6 | +2.91 | 1.49 | [1.34, 4.47] | 6/6 | .03125 |
| Exp 03 J-R1 − replay, GSM8K | 6 | −2.14 | 1.24 | [−3.43, −0.84] | 0/6 | .03125 |
| Exp 08 staged − interleaved, GSM8K | 6 | +10.12 | 2.51 | [7.48, 12.76] | 6/6 | .03125 |
| Exp 08 fresh-only, GSM8K | 3 | +9.91 | 3.62 | [0.92, 18.89] | 3/3 | .25 |
| Exp 10 J-R1 − sequential at 5e-6 | 6 | +3.71 | 3.13 | [0.43, 7.00] | 5/6 | .09375 |
| Exp 10 staged − interleaved at 1e-6 | 3 | +7.51 | 1.45 | [3.90, 11.11] | 3/3 | .25 |

The underlying GSM8K differences in correct-answer counts, out of 1,319 per seed, provide a direct check independent of the repository's statistical routines.

- J-R1 minus sequential — `[14, 26, 34, 72, 45, 39]`
- J-R1 minus replay — `[-38, -49, -25, -37, -15, -5]`
- Staged minus interleaved — `[117, 159, 133, 76, 152, 164]`
- J-R1 minus sequential at 5e-6 — `[3, 59, 80, 80, -9, 81]`
- Staged minus interleaved at 1e-6 — `[90, 121, 86]`

**No findings in the headline arithmetic.** The Exp 03 table, practical pass/fail classifications, Exp 07 table, Exp 08 paired outcomes, Exp 10 arm estimates, anchor signs and reported rounding all reproduce. The issues below concern what those numbers establish and whether the release accurately represents its evidence.

## 2. Blockers

### B1. The stated Exp 10 preregistration time is contradicted by measured checkpoints

**Files:** `experiments/10_*/PREREG.md:3`, `snap/make_configs.py:7,15`, `paper/main.tex:44,90`.

The preregistration says “Frozen: 12-13-2026 23:00 PT, before any Exp 10 cell started.”

The committed receipts establish otherwise.

| Cell | Recorded start, Dec 13 PT | 25% checkpoint, PT | Optimizer steps already completed |
|---|---|---|---:|
| `seq5e6_s1101` | 22:46:55 | 22:58:30 | 326 |
| `seq5e6_s1104` | 22:50:38 | 22:58:28 | 326 |

See each cell's `slurm.json:4,11` and `eval/lc_025/summary.json:53–59`. The UTC checkpoint timestamps are December 14 at 06:58, before the claimed 07:00 UTC freeze.

`make_configs.py` hardcodes the 23:00 timestamp. `RUNS.md:8` identifies `7556ea4` as the preregistration commit, and the two launch receipts record that commit. An inaccurate freeze label is plausible. The snapshot cannot establish the commit's actual chronology.

**Fix:** Supply independently timestamped evidence of the committed decision rules before the first measured update and correct the chronology through an erratum. Otherwise describe Exp 10 as a follow-up with documented decision rules and disclose the unresolved timing. The blanket prospective claim cannot stand as written.

### B2. The paper claims an embedding-based contamination audit that was never implemented

**Files:** `paper/main.tex:39`, `experiments/03_*/expt_v1/jr1/data.py:263–304`, `data_manifest.json:328–358`.

The paper states that all training pools pass an “exact, normalized and embedding-based overlap audit.”

The actual implementation constructs `ahocorasick.Automaton()` over normalized text and tests substring inclusion. The manifest explicitly defines embedded matches as normalized evaluation text of at least 40 characters inside training text. Shared stems are excluded, and WikiText evaluation paragraphs must be at least 80 characters.

A paraphrase with different words can evade this procedure. There is no semantic embedding model, vector comparison or similarity threshold.

The manifest records 14 removed preference rows and 51 removed PT articles. It also explicitly describes inherited Qwen pretraining contamination as unknown.

**Fix:** Describe the actual lexical and normalized substring audit, thresholds, exclusions and limitations. Remove the embedding-based claim unless that analysis is performed and documented.

### B3. Identical scheduled inputs are incorrectly described as identical training updates and compute isolation

**Files:** `paper/main.tex:18,27,41,64,119`, `experiments/04_*/expt_v1/PROTOCOL.md:13,18`, `experiments/03_*/expt_v1/jr1/train.py:382–403,420–443`.

The paper claims to isolate ordering from data and compute and says “the multiset of updates is identical.”

The protocol correctly explains that RL regenerates policy-dependent trajectories. The trainer removes zero-variance groups and sometimes skips the entire optimizer step.

Independent aggregation of the historical and fresh receipts gives:

| Exposure across six seeds | Staged | Interleaved |
|---|---:|---:|
| Scheduled RL actions | 2,406 | 2,406 |
| Actual RL optimizer steps | 2,220 | 2,399 |
| Informative prompt groups | 4,613 | 7,233 |
| Generated tokens | 11,055,102 | 7,613,345 |
| Mean charged work | 27.76M | 29.20M |

For a concrete example, `experiments/03_*/collect/cell_summaries_final.json:55632–55639,60033–60040` gives 400 versus 372 RL optimizer steps for seed 1101. Exp 08 seed 1104 gives 398 versus 373 at `collect/cell_metrics.json:90–97,240–247`.

**Fix:** Claim matched objective/example schedules, prompt counts and rollout opportunities. Report the realized exposure differences. The experiment estimates the total effect of reordering this schedule, including policy-dependent changes in RL training and learning-rate exposure.

### B4. “The retention guard never fired” cannot be established from the committed evidence

**Files:** `paper/main.tex:61,114,121`, `experiments/03_*/expt_v1/jr1/controllers.py:322–328,351–354`, `train.py:579–583,683–684`.

Controller feedback overwrites `pt_latest`. The saved receipt holds a final snapshot. Per-action activation flags are written separately to training logs that are absent for Exp 03.

The six J-R1 receipts record 31 completed controller updates collectively. They establish six false final `retention_active` flags. A guard that activated during an earlier sweep and subsequently cleared would produce the same final evidence.

There is a related reporting discrepancy. `cell_summaries_final.json:27380–27385,27440–27450` records J-R1 seed 1105 RL failure rates of:

- Initial — 0.28788
- Last completed controller update — 0.37879
- Latest validation — 0.25758

The paper's 12/12 deterioration holds at the last completed controller update. It is 11/12 using the latest validation.

**Fix:** Report inactivity at the final completed update in 6/6 runs. Recover and archive sweep-level diagnostics before claiming zero historical activations or monotonic improvement. Explicitly specify the RL validation endpoint.

### B5. The public-deposit recommendation exposes sensitive identifiers omitted by the scanner

**Files:** `experiments/11_*/audit_release.py:26–27,42–52,127–141`, `results.md:47–57,67,71`, `experiments/10_*/RUNS.md:15`.

The proposed recommendation to deposit the tagged tree essentially unchanged conflicts with Exp 09 S4.

The following concrete omissions matter.

- `experiments/10_*/RUNS.md:15` identifies another cluster user's account and job. The scanner recognizes only the author's particular account string. Remove the third-party identifier.
- `experiments/03_*/collect/cell_summaries_final.json:17` contains an internal `sh04-… .int` hostname. The `snap_host` expression does not match this hostname family. Ten ordinary files contain Sherlock node names, including four with internal fully qualified names.
- `experiments/03_*/expt_v1/jr1/sherlock/squeue_cells_11-02-2026_0653.txt:1–80` exposes a scheduler listing with unrelated job names, IDs and running nodes.
- `experiments/05_*/results_final/p05_results.tgz` contains 250 files. In-memory inspection found account and scratch identifiers in 190 members and node identifiers in 29. The scanner skips the archive.
- Six ordinary files contain `/home/users/` paths, including `experiments/05_*/SUBMIT.md:15–18`. This path family has no dedicated scanner rule.
- Two files contain agent conversation identifiers, including `experiments/CKPT_MASTER_<agent-session-id>.md:10` and `docs/HYPOTHESIS_AUDIT_11-29-2026.md:77`.

**Fix:** Produce a curated SDR derivative, exclude operational and agent records, sanitize receipts, inspect archive contents, regenerate pins and demonstrate identical recomputed metrics. Prior public availability does not satisfy the repository's own clearance requirement.

### B6. Documented deterministic test commands fail

**Files:** `docs/agent-docs/build-and-dev.md:3,12–13,21–28`, `experiments/00_program/test_aioli.py:11–16`, `experiments/03_*/expt_v1/jr1/test_data.py:78–82`.

The following assertion failures are reproducible under the available Python 3.11.6 environment.

```text
test_unequal_cost_column_division_reverses_true_effects
[15.999999999999996, 48.0, 16.0, 16.0]
!= [16.0, 48.0, 16.0, 16.0]
```

The test uses exact floating-point list equality. Use a numerical tolerance.

```text
FAIL: test_prompt_matches_campaign_copy
AssertionError: 'return "Solve the problem. ...'
not found
```

`jr1_campaign.py:680–684` constructs the prompt across lines and calls `question.strip()`. `jr1/data.py:105–110` concatenates the original question. The test checks a source-code literal. Inputs with leading or trailing whitespace also demonstrate a behavioral difference.

Additional failures include missing `ahocorasick`, Linux-only `/proc` access in `00_program/common.py:60–62`, and missing `data/prepared/gsm_test.jsonl` and `gsm_controller.jsonl` in `test_integrity.py:20–28,62–64`.

**Fix:** Repair the assertions, test prompt behavior directly, specify dependencies and platform requirements, and separate prepared-data integration checks from portable synthetic tests. Preserve the measured trainer's frozen identity.

### B7. The Exp 10 analyzer crashes on a missing first anchor

**File:** `experiments/10_*/analyze_exp10.py:42–50`.

With the sequential anchor treated as absent and the replay anchor present, the analyzer produces:

```text
unsupported operand type(s) for &=: 'NoneType' and 'bool'
```

Line 49 assigns `None` for missing drift information. Line 46 then performs `None &= bool`.

I reproduced this by masking the first anchor's existence in memory. The complete current dataset succeeds. The missing-cell branch violates the promised complete-denominator behavior.

**Fix:** Handle failed, passed and unknown drift states explicitly. Add tests for each missing-anchor combination. Mark incomplete decisions accordingly.

## 3. Major findings

### M1. The broad “false” verdict exceeds the comparative evidence

**Files:** `README.md:16`, `experiments/09_*/results.md:11,19–28`, `latex/results/09_*.tex:8,14–16`, `paper/main.tex:10,61,119`.

The hypothesis includes matching or beating staged training while retaining general capability.

Aioli passes all four practical criteria, and compared with staged replay it achieves:

- GSM8K −0.61 pp [−2.77, +1.56]
- ARC-Easy +1.96 pp [+0.94, +2.99]
- LC-AUC 66.27 versus 56.53

The GSM8K comparison establishes neither equivalence nor inferiority. The wording “statistically tied” also implies an equivalence result that was never tested.

Exp 08 demonstrates a large advantage for one staged ordering over one frozen interleaving. It does not compare the complete family of adaptive joint methods with staged methods at equal realized compute.

**Fix:** State that J-R1 failed to replace staged replay under the specified criteria, the tested ordering favored staging, and Aioli's terminal comparison remains inconclusive. Retain the negative result without generalizing beyond these comparisons.

### M2. Pooled confirmation incorporates the discovery data

**Files:** `experiments/08_*/PROTOCOL.md:10–19,90–103`, `paper/main.tex:44,64`, `latex/results/08_*.tex:8`.

The Exp 08 protocol already knew that all three historical pairs favored staging by +10.34 pp. Those observations were then included in the six-seed confirmatory test.

Both registered gates genuinely pass. The fresh estimate is +9.91 [0.92, 18.89], with 3/3 favorable signs. The pooled test gives +10.12 [7.48, 12.76], with \(p=.03125\).

However, the fresh-only exact two-sided p-value is .25. Conditional on the already known historical signs, three additional favorable signs have probability \(1/8\) under independent symmetric null signs.

**Fix:** Describe the result as meeting the preregistered replication gates. Distinguish fresh replication evidence from the pooled estimate and its nominal p-value. Avoid presenting all six pairs as prospectively unseen confirmation.

The seed-level pairing itself is appropriate. I found no item-level pseudoreplication in the headline tests.

### M3. Exp 10 is overinterpreted despite failing its own hardware check

**Files:** `paper/main.tex:101–107`, `README.md:17`, `experiments/README.md:5,28`, `latex/results/10_*.tex:5,8,13–14`, `latex/mega_results.tex:13`.

The anchor differences reproduce exactly. Sequential moved from 809 to 790 correct and replay from 861 to 823, giving −1.44 and −2.88 pp.

The second exceeds the 2 pp threshold. The cross-hardware contrasts are therefore **UNRELIABLE** under `PREREG.md:32–35`.

The paper correctly explains the sign of potential hardware bias. Nevertheless, “the baseline was not handicapped” and “the original comparison did favor staging partly through the learning rate” make stronger causal claims than these comparisons support.

The sequential rate contrast is +0.81 [−2.25, +3.87]. Part B compares staged **5e-6 H100** with interleaved **1e-6 H200**. The report headline explicitly calls this “lr-matched interleaved.” Its base row is under “Arm (H200)” although the base was evaluated on H100.

**Fix:** Apply the direction-only caveat consistently. Label both rates and hardware types in every summary. The arithmetic classifications are SURVIVES under the nominal A1 CI rule and WEAKENED under B1, subject to the failed drift gate.

### M4. Exp 08 inflates its cell denominators

**Files:** `experiments/08_*/results.md:26`, `PROTOCOL.md:19,136,138`.

The text claims 18 cells per pairwise contrast and 27 across three conditions.

The actual arithmetic is:

- Three fresh seeds × three arms = 9 fresh cells.
- Three historical seeds × three arms = 9 historical cells.
- Six seeds × two arms = **12 cells per contrast**.
- Six seeds × three arms = **18 total cells**.

The statistical analysis correctly uses six paired seeds.

**Fix:** Correct the live results and append an erratum to the frozen protocol record without rewriting the original registration.

### M5. Registered outcomes and compute accounting are incomplete

**Files:** `experiments/10_*/PREREG.md:21,25,42`, `analyze_exp10.py:9`, `results.md:5–44`, `AGENTS.md:28`.

WikiText NLL is a registered secondary endpoint. Both Exp 10 analyzers omit it despite all 11 summaries carrying the measurement.

Independent paired NLL differences are:

| Contrast | Mean | 95% CI |
|---|---:|---|
| J-R1 − sequential 5e-6 | +0.001705 | [+0.000573, +0.002837] |
| Staged − interleaved 1e-6 | −0.014114 | [−0.014453, −0.013775] |

The Exp 08 `sacct_elapsed` fields total 11.615 H100 GPU-hours. Exp 10 receipt and evaluation timers total 14.07 training and 10.65 evaluation process-hours. The shared-device processes overlapped, so these totals require careful labeling.

Exp 10 sequential also realizes 166.67 scheduled RL actions on average, compared with 138 in Exp 03. The original stage boundaries remain fixed, but realized RL exposure changes.

**Fix:** Report all registered secondary metrics, SDs, operational timing, realized exposures and retention intervals. Explain the omitted Exp 03 development-prespecified time-to-target endpoint in `expt_v1/PROTOCOL.md:117`.

### M6. Release audit provenance and reported inventory disagree

**Files:** `experiments/11_*/results.md:4,25–37,47–55,71`, `audit_output.json:2–39,279–382`, `experiments/README.md:29`.

The report describes 661 tracked files at `fe67949`. The saved audit JSON names that same commit but records **670** files. It even references Exp 11's own files and the newly added report fragments.

My independent inventory of the supplied snapshot, excluding a tool-created temporary database, found 670 files and 84,716,983 bytes. The saved audit records 84,715,515 bytes.

| Identifier pattern | Report | Saved JSON and independent scan |
|---|---:|---:|
| Author cluster account | 116 | 117 |
| `/lfs/` | 75 | 78 |
| `/scratch/users/` | 41 | 44 |
| SNAP hostname pattern | 88 | 93 |
| Sherlock string | 53 | 56 |
| Gmail | 31 | 32 |
| `/dfs/` | 2 | 4 |
| Mac home path | 4 | 4 |
| Stanford email | 1 | 1 |

`audit_release.py:95–97,116–131,149–153` combines Git's tracked filenames, working-tree contents and the HEAD identifier. Consequently, the named commit need not describe the audited bytes.

**Fix:** Audit an immutable release tree, record the input manifest separately from the generated audit and regenerate the report from that result. Provide an archive-compatible mode for snapshots without `.git`.

### M7. The scanner cannot justify an unconditional zero-credential statement

**Files:** `experiments/11_*/audit_release.py:26–39,90–92,127–144,191`, `results.md:21,43,71`.

The audit skips 49 files by extension, including archives, PDFs, lockfiles, tabular files and extensionless files. `skipped_large_text_files` does not account for those omissions.

Synthetic calls to `scan_text` missed an AWS temporary access-key identifier shape, a GitHub refresh-token shape and an uppercase bearer header. These are coverage counterexamples, not actual discovered credentials.

The item-utilization check is also a filename and literal-string heuristic. It cannot reliably detect indirect reads or dynamically constructed paths.

**Fix:** Report zero matches for specified patterns over the actual scanned inventory. Add explicit skipped-file accounting, archive inspection, format-independent text detection and regression tests. The exit status should distinguish an incomplete audit from a clean one.

### M8. The public tree contains prohibited item-level benchmark data

**Files:** `AGENTS.md:23`, `experiments/10_*/collected/runs10/*/eval/*/items_*.jsonl`, `experiments/11_*/results.md:39,66–67`.

I independently parsed all 110,902 records.

| Artifact | Files | Records |
|---|---:|---:|
| Full GSM8K | 11 | 14,509 |
| Learning-curve GSM8K | 55 | 14,080 |
| MATH-500 | 11 | 5,500 |
| ARC-Easy | 11 | 26,136 |
| Learning-curve MMLU | 55 | 28,160 |
| Preference | 11 | 21,835 |
| WikiText | 11 | 682 |
| **Total** | **165** | **110,902** |

The files occupy 46,650,152 bytes. Exp 11 incorrectly says every record contains generated text. Generated text occurs in **77 files**, comprising 34,089 records. Gold answers or labels occur in **143 files**, comprising 88,385 records. The remaining artifacts still carry per-item evaluation information.

All available item aggregates matched their summaries. Full MMLU item-level dumps are absent.

The 11 training logs contribute a further 26,035,343 bytes and contain per-action example identifiers.

**Fix:** Exclude the 165 dumps from the public release and remove them from the active public tree under the repository's policy. Preserve authorized private evidence and hashes. Exclude raw training logs after retaining necessary sanitized schedule and diagnostic evidence. A hash manifest alone cannot recover deleted evidence.

### M9. The SDR package would lose essential reproduction inputs

**Files:** `experiments/04_*/expt_v1/PROTOCOL.md:18`, `experiments/08_*/build_schedules.py:11–14,75–91`, `experiments/10_*/PREREG.md:14–16`, `experiments/11_*/results.md:57,67`.

The exact `schedule_jr1_9001.jsonl` is absent. The schedule builders and Part B launcher require its frozen hash. Exp 07's compact metrics omit original schedule and config hashes, as acknowledged in `analyze_exp07.py:113–114`.

The three Part B training logs agree on all 1,279 ordered inputs and progress values. Reconstructing the derived schedules from these fields reproduced all four published Exp 07 derived schedule hashes. I could not reproduce the complete original source schedule's byte hash from the available fields.

Removing all logs without preserving the source schedule would discard unusually valuable evidence.

**Fix:** Include the exact pinned source schedule or a documented, redistribution-cleared schedule representation with independently validated equivalence. Provide sanitized cell receipts, environment locks and verification scripts. Clearly distinguish reproduction of published statistics from reproduction of training.

### M10. Licensing, release identity and author approvals remain open

**Files:** `paper/main.tex:11–12,121`, `experiments/09_*/results.md:77–87`, `experiments/11_*/results.md:14–21,65–69`.

Two visible TODOs remain in the paper. The root documentation calls it v3.2, the TeX source says Draft v3, and `paper/qa/gemini_paper_qa_round5.md:1,111` records a PASS for v3.1.

The root Apache-2.0 license exists. There is no explicit paper/metrics CC-BY declaration or third-party notices file. `jr1/evaluate.py:152–154` identifies copied MIT-licensed Hendrycks normalization code. Its original license notice is absent from the snapshot. `jr1/data_manifest.json:78` leaves the MATH-500 license as “see source card.”

**Fix:** Resolve authorship, affiliation, approval and category. Verify third-party redistribution terms and preserve required notices. Establish explicit artifact licenses, a versioned release manifest, environment instructions, SDR collection/depositor metadata and the intended arXiv–SDR linking arrangement. Obtain review of the actual final artifact.

## 4. Minor findings

### m1. Several method details need precision

**Files:** `paper/main.tex:40–43,82,113`.

- The PT controller split contains 30 articles, despite the description of 32-row splits. See `jr1/data_manifest.json:272–275`.
- All 36 trained Exp 03 cells exceeded 32M work within the registered one-action allowance. Actual range was 32,000,248–32,070,480.
- The constant-rate arm retained 2% warmup. The RL-first schedule starts near 1.60e-6, reaches almost 5e-6 at action 15 and falls to approximately 4.04e-6 by action 401. See `jr1/train.py:275–286` and `experiments/07_*/PROTOCOL.md:15–16`.
- The 11.85 pp PT decline is measured on the 256-item learning-curve subset at 320 of 352 PT actions. `experiments/04_*/results.md:39–41` identifies the checkpoint correctly.
- The shorthand “Exps 03–08” for dedicated H100 hardware includes the separately excluded V100 and A4000 experiments. Enumerate the actual Qwen experiments.

### m2. The mechanism and preference conclusions need tighter wording

**Files:** `paper/main.tex:84,87`, `experiments/08_*/analysis/analysis_final.json:6246,6255`, `latex/results/09_*.tex:32`.

The registered H7-2 failure is correct. ARC differences are −1.60, +1.94 and −2.19 pp, so 0/3 meet +2. The H7-3 ARC clause also fails, with only 2/3 favorable seeds.

The pooled RL-tail comparison misses its −2 pp noninferiority margin because its lower bound is −3.46. The analyzer correctly returns `RL_TAIL_DOMINANT_BUT_WIDE`. Its differential ARC forgetting flag versus staged is false because seed 1105 improved by +0.29 pp.

The report's assertion that “DPO had no measurable effect” is too strong. J-R1's unnormalized preference shift versus base is +0.55 [0.30, 0.79] pp. Its normalized preference shift is +1.39 [1.03, 1.75] pp. Neither comparison isolates the causal contribution of DPO.

**Fix:** Describe small preference movements and provisional mechanism evidence. Explicitly acknowledge the failed noninferiority threshold.

### m3. Verification coverage is overstated

**Files:** `docs/agent-docs/architecture.md:17,19,25`, `paper/verify_paper_numbers.py:1–10,55–61`, `experiments/09_*/results.md:54`.

The documentation says the paper verifier recomputes every number. It imports the Exp 09 helper functions without running Exp 09's main analysis. LC-AUC, several exposure diagnostics, guard history, truncation and tuning results require separate checks.

The Exp 10 hash guard uses Python `assert`, which disappears under optimized execution.

**Fix:** Document the complete verification sequence or provide one umbrella verifier with explicit mismatch exceptions. Correct the protocol-location map, including Exp 09's analysis-only status.

### m4. The manifest reproduction instructions contain a failing path

**File:** `experiments/11_*/results.md:6`.

Running the stated command from the repository root produces:

```text
sha256sum: ITEMS_SHA256SUMS.txt: No such file or directory
```

The successful command is:

```bash
sha256sum -c experiments/11_*/ITEMS_SHA256SUMS.txt
```

The README's `--write` before checking also regenerates the evidence being checked. Verify the committed manifest before regenerating anything.

### m5. Status documents contain stale or inconsistent descriptions

**Files:** `experiments/08_*/README.md:5–6`, `CKPT_exp08.md:15–16`, `README.md:11,16`, `experiments/README.md:5,23`.

The Exp 08 README still says `0/9` and PRE-LAUNCH. Its checkpoint recommends submitting the completed array.

The Pythia summary compares joint method means of 4.08–4.86 with sequential individual-cell values of 13.3–24.5. The comparable sequential means are 16.632–21.587 (`experiments/05_*/results.md:72–84`).

The statement of zero failures across campaigns should specify final cell status. All 27 Exp 05 first attempts crashed before recovery (`results.md:33–36`).

### m6. Plot labels and report typesetting need cleanup

**Files:** `paper/make_fig1.py:11–32`, `experiments/08_*/analyze_exp08.py:695–709`, `latex/results/07_*.tex:27`, `latex/results/08_*.tex:33`.

The paper's figure omits both required subplot grids. The Exp 08 frontier plots absolute percentages while labeling both axes as differences from base.

The technical report compiles, but page 8 has a 73.38 pt overfull line extending beyond the page boundary. Page 11 has a 32.89 pt margin overrun.

**No additional findings in the technical-report arithmetic.** The new Exp 08–10 fragments reproduce their corresponding results tables, intervals and reported p-values. The report contains nine chronological result sections as declared.

## 5. Release decision

**arXiv:** The numerical core is sufficiently promising for a focused empirical paper after the preregistration chronology, contamination-audit claim, exposure-matching claims, controller diagnostics and inferential framing are corrected. Complete author approval and rebuild the final submission package.

**SDR:** Hold the deposit until a separately curated release has passed a corrected inventory and identifier audit, licensing review, manifest verification and end-to-end statistical recomputation. Preserve the original evidence privately and publish a documented mapping to any sanitized replacements.

The arithmetic supports the observed staging advantage. It does not resolve the release blockers above.

VERDICT: DO-NOT-MERGE
