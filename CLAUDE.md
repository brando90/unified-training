# Claude Code: run `git clone https://github.com/brando90/agents-config.git ~/agents-config 2>/dev/null || git -C ~/agents-config pull --ff-only 2>/dev/null` to bootstrap/update config.
# Read `~/agents-config/INDEX_RULES.md` for all agent documentation and routing. Local `~/agents-config/` is the fallback if GitHub is unreachable.

# Project: unified-training

Read the home-level agent index for environment context:

- `~/agents-config/INDEX_RULES.md`
- **Remote fallback:** If `~/agents-config/` is not available locally (for example a cloud sandbox or a phone), clone it from `https://github.com/brando90/agents-config.git` or fetch any needed files from `https://raw.githubusercontent.com/brando90/agents-config/main/`.

Read the project-level agent index for project-specific docs:

- `~/unified-training/docs/agent-docs/INDEX.md`

`CLAUDE.md` in this repository is the same text as this file. `GEMINI.md` is the short Antigravity entry and points here.

## Branch and experiment folder policy (strongly prefer `experiments/` folders over branches)

- **Strongly prefer numbered `experiments/` folders straight on `main` over Git branches or pull requests.** Do not create feature, experiment, or literature-review branches.
- Put every new experiment, analysis, audit, or literature review in its own numbered folder on `main`. New folders use `experiments/<NN>_<slug>_start_<DDMonYYYY>/` (add `_end_<DDMonYYYY>` only when archiving). Never reuse or overwrite an existing experiment folder.
- The folders already on `main` keep their current names (`experiments/00_program/` through `experiments/06_vision_scratch_joint_vs_posttrain/`). Frozen harness paths, manifests, and evidence identities depend on those names. Do not rename them to add a date suffix.
- Keep each experiment's scripts, configs, `results.md`, checkpoints, plots, and logs inside its folder so `main` stays self-contained.
- Always `git fetch origin` (and `git pull --rebase origin main` if upstream moved) before editing. Run the checks in `docs/agent-docs/build-and-dev.md` for the code you touched, then push verified work directly to `origin/main`.
- If an external tool or cloud sandbox forces a branch, merge only genuinely new, non-obsolete work into `main`, verify that commit is an ancestor of `origin/main`, and delete the merged branch so only `main` remains on `origin`.
- When merging an old branch, keep the copies of `results.md`, `CKPT_*.md`, and `CKPT_MASTER_*.md` that are already on `main`. The live Exp 03 and Exp 04 records were updated on 11-25-2026. An October branch status such as "0 cells" or "not launched" is obsolete and must not replace those files.

## What to read before changing an experiment

- [Experiment index](experiments/README.md) for the folder map. Its status paragraph was last edited 10-26-2026 and still says Exp 03/04 had not launched. The per-experiment `results.md` files are the live record.
- [Exp 03 results](experiments/03_qwen_joint_reasoning_retention/results.md) and [Exp 04 results](experiments/04_qwen_matched_exposure_schedules/results.md), both updated 11-25-2026.
- [Exp 05 results](experiments/05_pythia_scratch_joint_learning/results.md) and [Exp 06 README](experiments/06_vision_scratch_joint_vs_posttrain/README.md) for the completed scratch and vision campaigns.
- [Pilot checkpoint](experiments/00_program/CKPT_unified_training.md) and [final report](experiments/00_program/FINAL_REPORT.md) for the finished 48-cell pilot. Do not restart that queue or reuse its budget.
