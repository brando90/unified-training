# INDEX.md — unified-training

Load only the docs relevant to the current task.

Shared rules and machine notes live in `~/agents-config/INDEX_RULES.md`. If that checkout is missing, clone `https://github.com/brando90/agents-config.git` to `~/agents-config`, or read files from `https://raw.githubusercontent.com/brando90/agents-config/main/`.

## Docs

- [`overview.md`](overview.md) — what this repo measures, where the live status is, and which records are frozen
- [`architecture.md`](architecture.md) — experiment folders and where the code for each campaign lives
- [`build-and-dev.md`](build-and-dev.md) — how to run the deterministic checks
- [`branch-audit.md`](branch-audit.md) — 11-30-2026 audit of every non-`main` branch
- [`../../paper/main.tex`](../../paper/main.tex) — the paper; [`../../experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/results.md`](../../experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/results.md) lists what is still open before a public deposit

## Workflow

- Strongly prefer numbered `experiments/<NN>_<slug>_start_<DDMonYYYY>/` folders straight on `main` over Git branches or pull requests. Keep each run's scripts, configs, `results.md`, plots, and logs inside its folder and push verified work straight to `origin/main`.
- Do not rename `experiments/00_program/` through `experiments/06_vision_scratch_joint_vs_posttrain/`.
- Do not replace a `results.md` or `CKPT_*.md` on `main` with an older copy from a branch. Exp 03 and Exp 04 `results.md` were finalized 11-29-2026 (`37/37` and `6/6` H100 cells complete), Exp 08 on 12-13-2026 (`9/9`) and Exp 10 on 12-14-2026 (`11/11`).
- Authoritative policy lives in [`AGENTS.md`](../../AGENTS.md), [`CLAUDE.md`](../../CLAUDE.md), [`GEMINI.md`](../../GEMINI.md), [`.cursor/rules/experiments-over-branches.mdc`](../../.cursor/rules/experiments-over-branches.mdc), and `~/agents-config/INDEX_RULES.md`.
