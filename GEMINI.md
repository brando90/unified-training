# Gemini / Antigravity — unified-training

**Doc link:** <https://github.com/brando90/unified-training/blob/main/GEMINI.md>

**TLDR:** Work in a numbered experiment folder on `main`. Do not open a git branch. The project policy is [`AGENTS.md`](AGENTS.md), and [`CLAUDE.md`](CLAUDE.md) is the same text.

Bootstrap shared rules when they are missing:

```bash
git clone https://github.com/brando90/agents-config.git ~/agents-config 2>/dev/null || git -C ~/agents-config pull --ff-only 2>/dev/null
```

Then read `~/agents-config/INDEX_RULES.md` and [`docs/agent-docs/INDEX.md`](docs/agent-docs/INDEX.md). If GitHub is unreachable, use the local `~/agents-config/` copy.

## Experiment folders on `main`

- Put each new experiment in `experiments/<NN>_<slug>_start_<DDMonYYYY>/`. Do not reuse or rename a folder already on `main`. Existing homes `experiments/00_program/` through `experiments/06_vision_scratch_joint_vs_posttrain/` stay as they are.
- Fetch and fast-forward `main` before editing. Commit verified work straight to `main`.
- One writer per experiment folder. Read that folder's `README.md`, `results.md`, and any `CKPT_*.md` before changing it.
- A leftover branch is merged only for files `main` does not already have. Live `results.md`, `CKPT_*.md`, and `CKPT_MASTER_*.md` on `main` stay, including the Exp 03 and Exp 04 records updated 11-25-2026. After the unique files are on `origin/main`, the leftover branch can be deleted.
