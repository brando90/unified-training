# Experiment 15 remaining dispatch plan (12-30-2026)

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/15_second_family_and_scale_replication_start_25Dec2026/wave3/PREREG.md>

**As of 12-30-2026.** Prospective execution record for the ten unsubmitted tasks only, before any Wave 3 launch. The original [Part A](../PREREG.md) and pre-launch [Part B](../AMENDMENT_01.md) and [Part C](../AMENDMENT_02.md) plans govern all decisions. No new hypotheses, scored datasets, tests or amendments. Seven outcomes were known and nine other tasks were pending. Do not relabel those as newly registered.

## Fixed inputs and budget

In order of available slots on the Sherlock gpu partition, submit B12 (Qwen interleaved, seed 1103), C3–5 (Qwen staged), B7–9 (Granite interleaved) and C0–2 (Granite staged). Each three-task block uses 1101, 1102, 1103 in order. All use peak learning rate 1e-6 under the existing cosine schedule, one H100 SXM5, eight CPUs and 96 GB memory. Allow four hours per Qwen task and six per Granite task (52 GPU-hours of initial requests at most, no new paid spend). Use only untouched tasks. Do not resubmit completed, live or previously attempted tasks.

Use the frozen [Part B](../cells15_partB_and_3b_lr.sbatch) and [Part C](../cells15_partC_stage_sorted_lr1e6.sbatch) jobs and their exact configuration, schedule and model pins. Qwen/Qwen2.5-3B revision `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b`, ibm-granite/granite-3.3-2b-base revision `c15dc681f4b2aeb4e576cdaae5434edfc17ed14d`. Use the same 1,279 microbatches, code `22e2a426a4bd40fa83e825f0b0d498af9a300ba0`, bfloat16 with float32 master weights, and frozen Hugging Face generation. The exact question templates use ordinary text with no chat wrapper or added start token. Expand the escapes below.

```text
Solve the problem. Show your reasoning, then put the final numeric answer after ####.\n\nProblem: {question}\nAnswer:
Solve the problem. Show your reasoning, then put the final answer in \boxed{}.\n\nProblem: {problem}\nAnswer:
```

The first template applies to training rollouts and GSM8K. Draw eight responses for each of four prompts per reinforcement learning update, keep the last 512 prompt tokens, use temperature 1, top-p 1, top-k 0 and up to 1,024 new tokens. Training does not split at evaluation stop strings. Evaluate greedily (sampling off) to 1,024 new tokens for GSM8K or 2,048 for MATH-500 (second template), stopping on end of sequence, `\nProblem:` or `\nSolve the problem.`. All other fixed prompts, likelihood protocols and splits follow [jr1.evaluate](../../03_qwen_joint_reasoning_retention/expt_v1/jr1/evaluate.py) in the frozen Sherlock deployment. The code identifier above is the cluster receipt field. No judge calls.

## Decisions and reporting

The six original descriptive contrasts (three per model) compare staged minus interleaved at peak rates (5e-6, 5e-6), (5e-6, 1e-6), (1e-6, 1e-6). Use all 1,319 GSM8K questions and all three paired seeds. Report unadjusted 95% paired Student t intervals and descriptive exact two-sided sign flips (eight signs, minimum p = 0.25). No multiplicity-adjusted discovery claim. Replication requires all three positive and the lower bound above zero. Reversal requires all three negative and the upper bound below zero. Otherwise the contrast is inconclusive. Retain 26/26 planned slots, require CELL_DONE for both arms of each pair and hold the across-model synthesis until all 26 finish. No analysis of the readiness screen as test data.

**ICML 2027 form answer.** Yes, the analysis uses new model-generated outputs on existing questions. There are no new human annotations or model judges here. The repository records staggered freezes. No anonymous pre-collection registration URL has been verified.
