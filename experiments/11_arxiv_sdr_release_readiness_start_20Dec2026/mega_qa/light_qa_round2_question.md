QA review request.

# Light QA (one reviewer): attack this paper as a strict advisor and as Reviewer 2, and check the latest changes

You are the single reviewer of a light QA pass. You have no information about what the author hopes to hear. Decide for yourself, and say plainly when something is fine.

## Ground rules

1. Work only inside the current directory: a snapshot of git commit 90fd0e0ef576d73e0a027c90537baafe0b85fbcf with no git history. Do not read user-level configuration, other directories, credentials or shell history. Do not use MCP servers, connectors, browsers or the network (so license facts you cannot verify offline are NOT CHECKED, or marked as from memory).
2. You may run read-only commands and the repository's own scripts and tests, for example `python3 -m pytest -q <folder>`, `python3 paper/verify_paper_numbers.py`, `python3 paper/robustness_checks.py`. Prefer recomputing a number from the raw pinned files over trusting a printout, and say which you recomputed.
3. Return text only. Do not commit, push or write anywhere that matters; anything you write inside the snapshot is discarded.
4. You have about 40 minutes. Reserve the last part for the report: an unfinished report is lost.

## What this repository is

`paper/main.tex` is a pre-registered, work-matched negative result on joint (PT+SFT+DPO+RL) versus staged post-training of Qwen2.5-1.5B (Exps 03, 04, 07, 08, 10; Exp 09 is the verdict record, Exp 11 the release-readiness audit). The author is NOT submitting yet and wants the paper as solid as possible. A four-seat QA of an earlier commit is recorded in `experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/mega_qa/README.md`; every finding there is dispositioned. Do not re-report a dispositioned item unless you disagree with the disposition (then say why).

## Task A: check the latest changes (a few tool calls, not the bulk of your time)

1. Since the earlier QA: the 165 per-item dumps and 11 training logs of Exp 10 were removed from the tree (see `experiments/10_*/collected/runs10/ARCHIVED.md`, `experiments/11_*/ITEMS_SHA256SUMS.txt`, `LOGS_SHA256SUMS.txt`). Check that no script, test, document or claim still depends on them or misdescribes them, and that the audit tool and its 15 tests still agree with the tree.
2. `paper/robustness_checks.py` and the new "Power and robustness (post hoc)" item in the paper's Limitations. Recompute the numbers. Check the definitions (80% power, noncentral t, the 90% interval reading as a two-one-sided-tests margin) and the wording.
3. `NOTICE` and the License section of `README.md`: are the statements internally consistent and plausible? `docs/data-terms.md` is linked but is not in this snapshot on purpose (it is being written from primary sources by another process); do not report the missing file. Flag anything that looks wrong from your own knowledge of the licenses (mark as from memory).

## Task B: the strict-advisor attack ("Koyejo attack")

Role: a senior advisor who is rigorous about evaluation and statistics, knows the argument that metric choice can manufacture or hide effects, cares about measurement validity, power, pre-registration discipline and claims that outrun evidence, and reads the paper to find the single most damaging methodological flaw. Attack the headline claims. Consider at least: (a) metric validity (GSM8K exact match on 1,319 problems with greedy decoding and a 1,024-token cap; do conclusions survive a continuous metric, and is there any such analysis?); (b) unit of replication, six seeds, the sign-flip p floor, t intervals with 5 and 2 degrees of freedom, three historical seeds reused in the pooled n=6, multiplicity across benchmarks and contrasts, pre-registered versus exploratory status of each contrast; (c) confounds: learning rate, H100 versus H200 hardware drift, one schedule realization, equal tuning effort across arms, RL randomness, realized update counts; (d) what "work-matched" does and does not mean per experiment; (e) lexical-only contamination audit and what a base model that has seen GSM8K-like data implies for "gains over base"; (f) external validity (one 1.5B model, short continual training); (g) whether the title, abstract and conclusion are licensed by the data.

## Task C: the Reviewer 2 attack

Role: a harsh but fair anonymous reviewer at a top ML venue looking for reasons to reject. Write the review as that person would (Summary, Strengths, Weaknesses, Questions, Rating on a 1 to 10 scale, Confidence), concisely. Then list the five most likely rejection reasons.

## What to return

1. A short list of what you verified and how (PASS, FAIL or NOT CHECKED, with the command or file).
2. Task A findings.
3. For Task B and Task C: "WOULD IT PASS? YES, NO or CONDITIONAL" with a two-line rationale each, then a ranked list of at most twelve attacks. Per attack: the claim attacked, the evidence in the repository, whether the paper already defends against it (cite the section), severity (Blocker = fatal to a headline claim as worded; Major = likely cause of rejection; Minor), and a fix class: WORDING only, CPU-ONLY analysis of existing data (name it), or NEEDS NEW COMPUTE (name it).
4. Exact replacement text (old then new) for the most important sentences: the title, the abstract's claim sentences, and at most eight other edits you consider necessary. Only propose claims that the existing data license.
5. Which venue type fits the paper as it stands (main track, workshop, negative-results track, journal) and why, in three lines.
6. End with the single final line that the runner instructions below require. Use the MERGE ending only if you found no Blocker, and the DO-NOT-MERGE ending if you found at least one.

Return text only: do not edit files, commit, push, or write to GitHub.
Give a concrete counterexample or evidence for each finding, ordered Blocker, Major, Minor,
each naming a file or line. If there are no findings, say "No findings" and why.
Then end with one last line of plain text (no backticks, bold or other formatting) that is exactly
VERDICT: MERGE
or exactly
VERDICT: DO-NOT-MERGE
with nothing after it.
