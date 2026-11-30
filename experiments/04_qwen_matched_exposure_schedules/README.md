# Matched exposure and objective ordering

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/04_qwen_matched_exposure_schedules/README.md>

**Summary:** `interleaved` vs `stage_sorted` (`PT -> SFT -> DPO -> RL`) replay of `schedule_jr1_9001.jsonl` (`1,279` microbatches, `3` paired seeds `1101–1103`, `6` H100 cells total) on `Qwen/Qwen2.5-1.5B`.

**Status:** COMPLETE — 6/6 cells verified on Sherlock `H100_SXM5` (`0` failed; `7.79` GPU-h). `stage_sorted` beats `interleaved` by `+10.34 pp [+6.34, +14.33]` on GSM8K (`73.44%` vs `63.10%`) and `+7.53 pp [+3.05, +12.01]` on MATH-500 (`43.60%` vs `36.07%`), while losing `-2.23 pp` on ARC-Easy (`-4.63 pp` vs base). See [results.md](results.md).
**Last updated:** 11-29-2026

## Structure

```text
04_qwen_matched_exposure_schedules/
  README.md                 this overview
  results.md                final 6/6 verified report
  CKPT_execution.md         execution checkpoint
  analysis/                 analysis_final.json and PNG figure
  expt_v1/
    PROTOCOL.md             frozen protocol v1
```

| Phase | Status |
|---|---|
| Prospective design | Done ([Campaign plan](../03_qwen_joint_reasoning_retention/PLAN.md)) |
| Readiness and resource calibration | Done (`schedule_jr1_9001.jsonl`, sha256 `db3c4c6e...`) |
| Frozen measured protocol | Done ([PROTOCOL.md](expt_v1/PROTOCOL.md), `7b391ce`) |
| Full execution and evaluation | Done (`6/6` cells on Sherlock `H100_SXM5`, `7.79` GPU-h) |
| Verified report and publication | Done ([results.md](results.md), `analysis/analysis_final.json`) |
