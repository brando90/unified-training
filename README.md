# Unified training

**Doc link:** <https://github.com/brando90/unified-training/blob/main/README.md>

**Last updated:** 12-20-2026. **Experiments 00–10 are complete** (see [`experiments/README.md`](experiments/README.md) and the chronological [`latex/mega_tech_report.pdf`](latex/mega_tech_report.pdf)). The pre-registered negative-result paper is in [`paper/`](paper/main.pdf) (v3.2, 11 pages, Gemini quality-assurance round 5 PASS; author list and advisor sign-off are still open). [Exp 11](experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/results.md) audits arXiv and Stanford Digital Repository (SDR) release readiness.

## Key verified findings so far

1. **Qwen2.5-1.5B joint vs sequential (`experiments/03_qwen_joint_reasoning_retention`, `37/37` H100 cells complete, `42.09` GPU-h):** At matched `W = 3.2e7` forward-equivalent tokens, `jr1` beats tuned `sequential` on GSM8K (`63.19%` vs `60.29%`; `+2.91 pp [+1.34, +4.47]`, `6/6` seeds, exact sign-flip `p = 0.03125`) while `sequential` stalls near the untouched base (`60.58%`). However, `jr1` fails ARC-Easy retention (`70.54%` vs base `71.59%`, `-1.05 pp`) and trails `replay` (`65.33%`), `aioli` (`64.72%`), `smooth_joint` (`64.59%`), and `fixed_joint` (`63.81%`), which all pass every practical criterion. MATH-500 drops below base (`45.20%`) across all six arms (`35.97%–38.93%`).
2. **Qwen2.5-1.5B matched-microbatch ordering (`experiments/04_qwen_matched_exposure_schedules`, `6/6` H100 cells complete, `7.79` GPU-h):** Given the **exact same 1,279 microbatches** (`352 PT, 326 SFT, 200 DPO, 401 RL`) and `lr=5e-6`, `stage_sorted` (`PT -> SFT -> DPO -> RL`) beats `interleaved` by **`+10.34 pp [+6.34, +14.33]` on GSM8K (`73.44%` vs `63.10%`)** and **`+7.53 pp [+3.05, +12.01]` on MATH-500 (`43.60%` vs `36.07%`)** in `3/3` seeds (`p-val=n/a`), at the cost of `-2.23 pp` ARC-Easy (`66.96%` vs `69.19%`, `-4.63 pp` vs base).
3. **Pythia-from-scratch (`experiments/05_pythia_scratch_joint_learning`, `27/27` V100 cells complete):** From random initialization (`14m`, `70m`, `160m`), joint training avoids post-training language-modeling collapse (three-seed means `4.08–4.86` WikiText NLL vs `16.6–21.6` for `sequential`; individual cells `4.07–4.86` vs `13.3–24.5`), though sequential's pre-post-training checkpoint (`3.69–4.59`) remains stronger than any joint endpoint and GSM8K stays at floor (`0–3%`).
4. **Vision ViT-Tiny/Small (`experiments/06_vision_scratch_joint_vs_posttrain`, `30/30` frozen + `20` A1 + `2` A2 exploratory = `52` cells complete):** Joint training strongly prevents source forgetting on Tiny-ImageNet (`+29.92 pp` at `n=5`), while target CIFAR-100 gain is inconclusive at `n=3` (`+1.40 pp [-2.36, +5.16]`) and marginal/positive at exploratory `n=5` (`+1.46 pp [0.14, 2.78]` Tiny, `+3.61 [0.97, 6.26]` Small).
5. **Initial Pythia pilot (`experiments/00_program/FINAL_REPORT.md`, `48/48` cells complete):** Improved over staged training, did not beat Aioli, and declined on early-checkpoint ARC-Easy vs untouched init.
6. **Qwen2.5-1.5B stage-sorted mechanism (`experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026`, `12/12` H100 cells, `22.55` GPU-h):** a joint PT/SFT/DPO prefix plus an RL tail (`joint_prefix_rl_tail`) keeps GSM8K at `72.48%` [`71.24`, `73.71`] (`+9.38 pp` vs `interleaved`) but ARC-Easy falls to `61.83%`; PT replay in the RL tail does not cure ARC forgetting; a constant `5e-6` learning rate drops GSM8K by `-24.29 pp`. Descriptive at `n=3`.
7. **Confirmatory replication (`experiments/08_qwen_confirmatory_order_replication_start_01Dec2026`, `9/9` fresh H100 cells):** pooled `n=6` (fresh seeds `1104-1106` plus `1101-1103`), `stage_sorted - interleaved` GSM8K **`+10.12 pp [+7.48, +12.76]`**, `6/6` seeds, exact sign-flip `p=0.03125` (H8-primary **CONFIRMED**); MATH-500 `+8.37 pp`; ARC-Easy `-3.30 pp`.
8. **Verdict (`experiments/09_hypothesis_verdict_and_publishability_start_13Dec2026`, CPU only):** "we do not need separate post-training" is **not supported** for short continual training of Qwen2.5-1.5B: J-R1 loses to staged replay (`-2.14 pp [-3.43, -0.84]`, `0/6`) and the best joint method, Aioli, only ties it on GSM8K (`-0.61 pp [-2.77, +1.56]`); from-scratch or emergence-scale training is untested.
9. **Learning-rate-matched controls (`experiments/10_lr_matched_controls_snap_start_13Dec2026`, `11/11` SNAP H200 cells):** J-R1 beats `sequential` at `5e-6` by `+3.71 pp [+0.43, +7.00]` GSM8K (`5/6`, `p=0.094`; direction holds, and the interval is not interpreted because the pre-registered hardware-drift check failed); `stage_sorted` beats `interleaved` at `1e-6` by `+7.51 pp [+3.90, +11.11]` (`3/3`; weakened: the lower bound is `0.10 pp` below the pre-registered `+4 pp` threshold); the cross-hardware contrasts are flagged unreliable (replay anchor `-2.88 pp`).

## Links

- [Experiment index and live status](experiments/README.md)
- [Critical hypothesis audit (11-29-2026)](docs/HYPOTHESIS_AUDIT_11-29-2026.md)
- [Agent guide (`AGENTS.md` / `CLAUDE.md`)](AGENTS.md) and [Agent docs index](docs/agent-docs/INDEX.md)
- [Mega technical report (`latex/mega_tech_report.pdf`)](latex/mega_tech_report.pdf)
- [Paper draft v3.3 (`paper/main.pdf`)](paper/main.pdf): source `paper/main.tex`; recompute its numbers with `python3 paper/verify_paper_numbers.py`; review trail in [`paper/qa/`](paper/qa/)
- Results: [Exp 07](experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/results.md), [Exp 08](experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/results.md), [Exp 09](experiments/09_hypothesis_verdict_and_publishability_start_13Dec2026/results.md), [Exp 10](experiments/10_lr_matched_controls_snap_start_13Dec2026/results.md), [Exp 11](experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/results.md)
- [Frozen research and execution plan](experiments/00_program/PLAN.md) and [Pilot final report](experiments/00_program/FINAL_REPORT.md)
- [Exp 03 final results](experiments/03_qwen_joint_reasoning_retention/results.md) and [Exp 04 final results](experiments/04_qwen_matched_exposure_schedules/results.md)
- [Original proposal, preserved with limitations](experiments/00_program/original_proposal.md) and [Google Doc proposal](https://docs.google.com/document/d/1j_qSj77AdW0qhZHgQwYfpgLqeumpksd0E67-uj6VL9E/edit)
- [Related zip-mix project](https://github.com/brando90/zip-mix)

## License

Code: Apache License 2.0 (see [`LICENSE`](LICENSE)). Paper text, figures and per-cell metrics: CC BY 4.0. The copyright holder and the licensing split are stated in [`NOTICE`](NOTICE); the terms of the datasets and models used are in [`docs/data-terms.md`](docs/data-terms.md).
