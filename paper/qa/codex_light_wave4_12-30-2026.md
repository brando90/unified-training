# Unified training Light QA, Wave 4 (12-30-2026)

**Doc link:** <https://github.com/brandomiranda/unified-training/blob/main/paper/qa/codex_light_wave4_12-30-2026.md>

**As of 12-30-2026.** Light QA used 1 model, 1 stage. Stanford Claude hit its 5-hour limit, so the strongest eligible substitute was personal Codex `gpt-6-astra` at `ultra`. The reviewer returned **PASS_WITH_FIXES**. Numerical results reproduced. Four findings were fixed. No second review.

## Reviewer

- Requested primary: Stanford Claude. Failed with a confirmed 5-hour limit.
- Substitute: personal Codex, `CODEX_HOME=$HOME/.codex`, model `gpt-6-astra`, effort `ultra`.
- Session metadata confirmed that model and effort.

## Findings and resolution

- **Medium.** Body, README and Experiment 19 text said the gap was absent at 25% and 50% and appeared after reinforcement learning. The frozen rule only requires that 25% and 50% miss the positive-advantage rule and that 75% meets it. At 25% the gap is negative; at 50% the sign is unresolved. Text now says the checkpoints do not establish equivalence or pinpoint onset relative to the 68.6% start. Frozen hypotheses are unchanged.
- **Medium.** A 0% mismatch previously continued and could still mark H19-1 and H19-2 supported. Analysis now raises before writing output. A rejection test was added.
- **Medium.** The verifier omitted Holm values, seed differences, sign counts and replication flags. It now compares every generated contrast field and rejects nonfinite numbers. Mutation tests were added.
- **Low.** Duplicate rows and inconsistent `correct`/`acc` values were accepted. Analysis now requires 60 unique keys, matching `n_rows`, integer counts in 0–256, and `acc == correct/256`.

## Recheck

After the fixes, five Experiment 19 tests passed, `verify_numbers.py` passed, and `analysis.json` kept SHA-256 `be3d4682bebc95906bc8ef1d7ac505f67c6b8a9a2eef1412ad8a71211b640cab`. Paper numbers recomputed. Anonymous PDF compile had 0 overfull boxes and 0 undefined references. Body remains 8 pages.
