# Pretrained joint reasoning and retention

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/03_qwen_joint_reasoning_retention/README.md>

**Summary:** Six methods (`sequential`, `replay`, `fixed_joint`, `smooth_joint`, `aioli`, `jr1`), six paired seeds (`1101–1106`), plus one untouched `Qwen/Qwen2.5-1.5B` base evaluation (`37` H100 cells total); GSM8K reasoning, full MMLU and ARC-Easy retention, MATH-500 transfer, WikiText NLL, and preference accuracy at matched `W = 3.2e7` forward-equivalent tokens.

**Status:** COMPLETE — 36/36 training cells + 1/1 untouched base verified on Sherlock `H100_SXM5` (`0` failed; `42.09` GPU-h). `jr1` beats `sequential` on GSM8K (`+2.91 pp [+1.34, +4.47]`, `p = 0.03125`) but fails ARC-Easy retention (`-1.05 pp` vs base) and trails `replay` (`65.33%`), `aioli` (`64.72%`), `smooth_joint` (`64.59%`), and `fixed_joint` (`63.81%`). See [results.md](results.md).
**Last updated:** 11-29-2026

## Structure

```text
03_qwen_joint_reasoning_retention/
  PLAN.md                   campaign plan (Exp 03, 04, 05)
  README.md                 this overview
  results.md                final 37/37 verified report
  CKPT_execution.md         execution checkpoint
  collect/                  index_*.json, .tgz.sha256, cell_summaries_final.json
  analysis/                 analysis_final.json and PNG figures
  expt_v1/
    PROTOCOL.md             frozen protocol v1
    analyze_jr1_final.py    fail-closed verification, stats, and plotting script
    test_analyze_jr1_final.py
    jr1/                    trainer, evaluator, data pipeline, frozen configs, Sherlock scripts
```

| Phase | Status |
|---|---|
| Prospective design | Done ([PLAN.md](PLAN.md)) |
| Readiness and resource calibration | Done (`H100_SXM5`, `W = 3.2e7`) |
| Frozen measured protocol | Done ([PROTOCOL.md](expt_v1/PROTOCOL.md), `7b391ce`) |
| Full execution and evaluation | Done (`37/37` cells on Sherlock `H100_SXM5`, `42.09` GPU-h) |
| Verified report and publication | Done ([results.md](results.md), `analysis/analysis_final.json`) |
