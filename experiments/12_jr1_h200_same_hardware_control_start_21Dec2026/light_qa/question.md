# Light QA (one reviewer): check the Exp 12 landing and paper v3.5, then attack the new claim

You are the single reviewer of a light QA pass. You have no information about what the author hopes to hear. Decide for yourself, and say plainly when something is fine.

## Ground rules

1. Work only inside the current directory: a snapshot of git commit 2034b5671ff3a03b1e21f80bd59d311219ea011d with no git history (so commit hashes quoted in the documents cannot be checked here and are not findings unless a document contradicts itself). Do not read user-level configuration, other directories, credentials or shell history. Do not use MCP servers, connectors, browsers or the network.
2. You may run read-only commands and the repository's own scripts, for example `python3 experiments/12_*/analyze_exp12.py`, `python3 paper/verify_paper_numbers.py`, `python3 paper/robustness_checks.py`, and the tests `python3 -m pytest -q experiments/12_*/test_analyze_exp12.py` if pytest is importable (otherwise say NOT CHECKED). Prefer recomputing a number from the raw pinned files with your own few lines of Python over trusting a printout, and say which you did.
3. Return text only. Do not commit, push or write anywhere that matters; anything you write inside the snapshot is discarded.
4. You have about 35 minutes. Reserve the last part for the report: an unfinished report is lost.
5. File modification times in the snapshot are copy times, not the originals. The `CELL_DONE` epochs quoted in `results.md` came from times preserved by `rsync -a` on the author's machine and cannot be checked here (mark NOT CHECKED); the `timestamp` fields inside `env.json` and `receipt.json` can be checked.

## What this repository is

`paper/main.tex` (Draft v3.5) is a pre-registered, work-matched negative result on joint (PT+SFT+DPO+RL) versus staged post-training of Qwen2.5-1.5B (Exps 03, 04, 07, 08, 10, 12; Exp 09 is the verdict record, Exp 11 the release-readiness audit). The author is NOT submitting yet; the author block and the `\todo` macros (B5) are open on purpose: do not report them.

Exp 12 (`experiments/12_jr1_h200_same_hardware_control_start_21Dec2026/`) is a pre-registered same-hardware control. Exp 10 had found that J-R1 beats the learning-rate-matched sequential baseline by +3.71 pp [+0.43, +7.00] GSM8K (5/6 seeds, p = 0.094), but its J-R1 cells (Exp 03) ran on H100s and its sequential cells on a SNAP H200, and its one-seed hardware-drift check failed. Exp 12 re-ran J-R1 (Exp 03 protocol and configuration, lr 5e-6, seeds 1101-1106) on the same SNAP H200 host and code commit as the Exp 10 sequential cells. `PREREG.md` holds the frozen decision rules (H12-1 primary contrast D = J200 - S200; H12-2 drift delta = J200 - J100; H12-3 descriptive secondary metrics) and the paper-update rule for the CONFIRMED outcome. The recorded result is SAME-HARDWARE CONFIRMED: D = +4.51 pp [+1.66, +7.36], 6/6 seeds, exact sign-flip p = 0.03125; delta = +0.80 pp [-0.32, +1.91].

## Task A: check the landing (most of your time)

1. Recompute D, delta, C = J100 - S200, their 95% t-intervals, the exact sign-flip p values, the 90% interval and the labels from the raw files: `experiments/12_*/collected/runs12/jr1h200_s*/eval/full_100/summary.json` plus the pinned Exp 10 and Exp 03 cells named in `PREREG.md` and `analyze_exp12.py`. Compare with `results.md`, `analysis_output.json`, `analysis_stdout.txt`, `paper/main.tex`, `latex/results/12_*.tex`, `README.md`, `experiments/README.md`, `paper/verify_paper_numbers_output.txt` and `paper/robustness_checks_output.txt`.
2. Read `PREREG.md` and `analyze_exp12.py` side by side: are the thresholds, the t quantiles and degrees of freedom, the sign-flip enumeration, the tie handling, the labels (CONFIRMED, DIRECTION ONLY, NOT SUPPORTED, REVERSED; DRIFT PRESENT, WITHIN 2.0 PP, EQUIVALENT) and the pins implemented exactly as written? Do `test_analyze_exp12.py` tests really exercise the rules (would a wrong threshold or a sign error fail a test)?
3. Check the integrity claims in `results.md`, `RUNS.md` and `CKPT_same_hardware_control.md` against the committed cell files: per-cell start times (`env.json` timestamp), training wall time and updates (`receipt.json`), `resumes`, `status`, device, host, code commit, config hash against Exp 03 `jr1.json`, evaluation sizes (GSM8K n = 1,319), the realized exposure and controller-action numbers quoted in the paper, and whether the account of the SNAP link outage and the watcher exits is consistent inside the repository.
4. Read every sentence of `paper/main.tex` that mentions Exp 12 or was changed for it (abstract, introduction, the Exp 10 and Exp 12 subsection, Limitations, Conclusion, Reproducibility). Does each number match the data? Does any claim outrun the evidence? Is the text internally consistent, and are there stale statements left in any file (for example that the Part A verdict "rests on direction alone" without the Exp 12 update, or the old hardware-drift wording) in `README.md`, `experiments/README.md`, `docs/`, `latex/results/10_*.tex`, `experiments/09_*` or `experiments/10_*`? Was the PREREG paper-update rule for the CONFIRMED outcome followed?
5. Is anything quoted as evidence not in the repository, or are any reproduction commands wrong?

## Task B: the strict-advisor attack on the new claim

Role: a senior advisor who is rigorous about evaluation and statistics, cares about measurement validity, power, pre-registration discipline and claims that outrun evidence. Is "SAME-HARDWARE CONFIRMED" the right label and the right strength of claim? Consider: n = 6 and the smallest attainable exact p is 0.03125, which needs 6/6 seeds, with a closest seed at +0.53 pp; the sequential cells ran on a different GPU index, a week earlier and beside other jobs, while the J-R1 cells ran three at a time on one GPU; unequal realized RL exposure (J-R1 about 393 RL optimizer steps against about 138); J-R1's nearly seed-invariant H200 accuracy (SD 0.11 pp against 1.04 pp on H100 and 2.79 pp for sequential) and whether that points to a problem (for example seeds not changing the run; check the receipts and controller-action counts); the "equivalent within +/-2 pp" label from a 90% interval at n = 6; multiplicity. What is the single most damaging objection, and does the paper already defend against it?

## Task C: Reviewer 2 (short)

As a harsh but fair anonymous reviewer at a top ML venue: would the paper as it stands pass? Give Summary, Weaknesses, Rating (1 to 10) and Confidence concisely, then the five most likely rejection reasons.

## What to return

1. A short list of what you verified and how (PASS, FAIL or NOT CHECKED, with the command or file).
2. Task A findings, ordered Blocker, Major, Minor, each with a file and line, a concrete counterexample or evidence, and a suggested fix.
3. For Task B and Task C: "WOULD IT PASS? YES, NO or CONDITIONAL" with a two-line rationale each, then a ranked list of at most eight attacks (claim attacked, evidence in the repository, whether the paper already defends against it with the section cited, severity).
4. Exact replacement text (old then new) for at most ten sentences you consider necessary. Only propose claims that the existing data license.
5. Use the MERGE ending only if you found no Blocker, and the DO-NOT-MERGE ending if you found at least one.
