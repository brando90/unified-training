# Unified training

**Doc link:** <https://github.com/brando90/unified-training/blob/main/README.md>

**Last updated:** 11-29-2026 — **Experiments 00–06 are complete** (see [`experiments/README.md`](experiments/README.md) and the chronological [`latex/mega_tech_report.pdf`](latex/mega_tech_report.pdf)); **Exp 07** ([`experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/`](experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/README.md)) is the active follow-up dissecting why `stage_sorted` (`PT->SFT->DPO->RL`) beat `interleaved` by `+10.34 pp` GSM8K in Exp 04.

## Key verified findings so far

1. **Qwen2.5-1.5B joint vs sequential (`experiments/03_qwen_joint_reasoning_retention`, `37/37` H100 cells complete, `42.09` GPU-h):** At matched `W = 3.2e7` forward-equivalent tokens, `jr1` beats tuned `sequential` on GSM8K (`63.19%` vs `60.29%`; `+2.91 pp [+1.34, +4.47]`, `6/6` seeds, exact sign-flip `p = 0.03125`) while `sequential` stalls near the untouched base (`60.58%`). However, `jr1` fails ARC-Easy retention (`70.54%` vs base `71.59%`, `-1.05 pp`) and trails `replay` (`65.33%`), `aioli` (`64.72%`), `smooth_joint` (`64.59%`), and `fixed_joint` (`63.81%`), which all pass every practical criterion. MATH-500 drops below base (`45.20%`) across all six arms (`35.97%–38.93%`).
2. **Qwen2.5-1.5B matched-microbatch ordering (`experiments/04_qwen_matched_exposure_schedules`, `6/6` H100 cells complete, `7.79` GPU-h):** Given the **exact same 1,279 microbatches** (`352 PT, 326 SFT, 200 DPO, 401 RL`) and `lr=5e-6`, `stage_sorted` (`PT -> SFT -> DPO -> RL`) beats `interleaved` by **`+10.34 pp [+6.34, +14.33]` on GSM8K (`73.44%` vs `63.10%`)** and **`+7.53 pp [+3.05, +12.01]` on MATH-500 (`43.60%` vs `36.07%`)** in `3/3` seeds (`p-val=n/a`), at the cost of `-2.23 pp` ARC-Easy (`66.96%` vs `69.19%`, `-4.63 pp` vs base).
3. **Pythia-from-scratch (`experiments/05_pythia_scratch_joint_learning`, `27/27` V100 cells complete):** From random initialization (`14m`, `70m`, `160m`), joint training avoids post-training language-modeling collapse (`4.08–4.86` WikiText NLL vs `13.3–24.5` for `sequential`), though sequential's pre-post-training checkpoint (`3.69–4.59`) remains stronger than any joint endpoint and GSM8K stays at floor (`0–3%`).
4. **Vision ViT-Tiny/Small (`experiments/06_vision_scratch_joint_vs_posttrain`, `30/30` frozen + `20` A1 + `2` A2 exploratory = `52` cells complete):** Joint training strongly prevents source forgetting on Tiny-ImageNet (`+29.92 pp` at `n=5`), while target CIFAR-100 gain is inconclusive at `n=3` (`+1.40 pp [-2.36, +5.16]`) and marginal/positive at exploratory `n=5` (`+1.46 pp [0.14, 2.78]` Tiny, `+3.61 [0.97, 6.26]` Small).
5. **Initial Pythia pilot (`experiments/00_program/FINAL_REPORT.md`, `48/48` cells complete):** Improved over staged training, did not beat Aioli, and declined on early-checkpoint ARC-Easy vs untouched init.

## Links

- [Experiment index and live status](experiments/README.md)
- [Critical hypothesis audit (11-29-2026)](docs/HYPOTHESIS_AUDIT_11-29-2026.md)
- [Agent guide (`AGENTS.md` / `CLAUDE.md`)](AGENTS.md) and [Agent docs index](docs/agent-docs/INDEX.md)
- [Mega technical report (`latex/mega_tech_report.pdf`)](latex/mega_tech_report.pdf)
- [Frozen research and execution plan](experiments/00_program/PLAN.md) and [Pilot final report](experiments/00_program/FINAL_REPORT.md)
- [Exp 03 final results](experiments/03_qwen_joint_reasoning_retention/results.md) and [Exp 04 final results](experiments/04_qwen_matched_exposure_schedules/results.md)
- [Original proposal, preserved with limitations](experiments/00_program/original_proposal.md) and [Google Doc proposal](https://docs.google.com/document/d/1j_qSj77AdW0qhZHgQwYfpgLqeumpksd0E67-uj6VL9E/edit)
- [Related zip-mix project](https://github.com/brando90/zip-mix)
