# Claude Code: run `git clone https://github.com/brando90/agents-config.git ~/agents-config 2>/dev/null || git -C ~/agents-config pull --ff-only 2>/dev/null` to bootstrap/update config.
# Read `~/agents-config/INDEX_RULES.md` for all agent documentation and routing. Local `~/agents-config/` is the fallback if GitHub is unreachable.

# Project: unified-training

**Doc link:** <https://github.com/brando90/unified-training/blob/main/AGENTS.md>

**TLDR:** Test joint multi-objective training (pretraining, supervised fine-tuning, preference optimization, and reasoning reinforcement learning) vs sequential post-training. Work in numbered dated `experiments/` folders straight on `origin/main` (no feature branches or PRs), follow shared `agents-config` + `agent-sync` rules, pre-register frozen protocols, keep complete denominators, and report full verified metrics and uncertainty. `CLAUDE.md` is byte-identical to `AGENTS.md`; `GEMINI.md` is the Antigravity entry pointing here.

## Start here

- Refresh and read `~/agents-config/INDEX_RULES.md` (remote fallback: `https://raw.githubusercontent.com/brando90/agents-config/main/INDEX_RULES.md`).
- Read `~/agent-sync/PRIORITIES.md`, `~/agent-sync/coding/STATE.md`, and the last 20 lines of `~/agent-sync/coding/log.md` at task start; append one dated log line (and update `coding/STATE.md` if state changed) at task end (Rule 71).
- Read [`docs/agent-docs/INDEX.md`](docs/agent-docs/INDEX.md) for the repository layout and [`docs/agent-docs/build-and-dev.md`](docs/agent-docs/build-and-dev.md) for deterministic CPU unit checks.

## Branch and experiment folder policy (no branches, everything straight to `main`)

- **Merge all branches and PRs to `main` by default; prefer numbered dated `experiments/` folders over branches and issues:** Commit and push verified work directly to `origin/main` (`brando90/unified-training`). Do not create feature, experiment, or literature-review branches or pull requests (`PR`).
- **Folder naming & lifecycle (Rules 39, 88):** Put every new experiment, analysis, or audit in `experiments/<NN>_<descriptive_setup>_start_<DDMonYYYY>/` (next free two-digit number, local `America/Los_Angeles` date; add `_end_<DDMonYYYY>` only when archiving to `experiments/archive/`). Never reuse or overwrite an existing experiment folder.
- **Preserve frozen paths:** Existing folders `experiments/00_program/` through `experiments/06_vision_scratch_joint_vs_posttrain/` keep their exact names because frozen harness paths, manifests, and SHA-256 evidence identities depend on them. Do not rename them to add a date suffix.
- **Colocation & index updates:** Keep each experiment's `README.md`, frozen `PROTOCOL.md`, scripts, configs, `results.md`, checkpoints (`CKPT_*.md`), plots, and logs inside its folder, and update [`experiments/README.md`](experiments/README.md) in the same commit.
- **Drain stray branches cleanly:** Always `git fetch origin` (and `git pull --rebase origin main` if upstream moved) before editing. If any non-`main` branch or open PR exists locally or on `origin`, inspect its diff against `main` so no unique work is lost (never overwrite newer `results.md` or `CKPT_*.md` on `main` with stale branch text), merge cleanly into `main`, push `origin/main`, and delete the merged branch so only `origin/main` remains.
- **Synchronized instructions & clean staging:** Keep `AGENTS.md`, `CLAUDE.md`, and [`.cursor/rules/`](.cursor/rules/) ([`merge-to-main.mdc`](.cursor/rules/merge-to-main.mdc), [`experiment-folders-on-main.mdc`](.cursor/rules/experiment-folders-on-main.mdc), [`experiments-over-branches.mdc`](.cursor/rules/experiments-over-branches.mdc)) synchronized, with `AGENTS.md` and `CLAUDE.md` byte-identical (`cmp -s AGENTS.md CLAUDE.md`). Stage with explicit pathspecs (`git add -- <files>`), never `git add -A`. Do not edit root `.gitignore` unless Brando explicitly asks. Never commit model weights, raw per-item dumps, secrets, or credentials.

## Scientific, reporting, and cluster standards

- **Pre-registration & measurement contract (Rule 76):** Commit a frozen `PROTOCOL.md` with hypotheses, measurement contract (oracle, intended, literal compliance, degenerate, baselines), work/compute target, exact denominators, and decision rules **before** launching measured runs.
- **Complete denominators & honest uncertainty (Hard Rule 11):** Never drop failed, interrupted, or unstarted cells from denominators. Report exact counts, means, sample standard deviations (SD), 95% paired Student's `t` or cluster bootstrap intervals, exact sign-flip p-values (or `p-val=n/a` when descriptive), realized per-objective exposures, and GPU wall hours. Never mix GPU SKUs or precisions silently.
- **Plots & documents (Rules 68, 92, 93, 95):** Call `ax.grid(True)` on every Matplotlib data subplot and put metric, split, denominator, and subtraction order in axis labels. Maintain live `results.md` (Rule 37) and `CKPT_<task>.md` (Rule 44); update `latex/mega_tech_report.pdf` (Rule 93); mirror finished results into ONE link-shared dated Google Doc (Rules 68, 92) and Agent Sync Drive folder (Rule 95).
- **Cluster dispatch & notifications (Rules 14, 26, 70, 78):** On Sherlock, always include `#SBATCH --mail-type=END,FAIL` and `#SBATCH --mail-user=brando.science@gmail.com` (`BEGIN` only for >= 6 h or headline runs). Send `[RUN START]` and `[RUN DONE]` emails to `brando.science@gmail.com` (To `brando.science@gmail.com` only: no Cc, no Bcc; Brando, 12-28-2026) for cluster/long jobs, and ping chat + email when new verified results land.
- **Deterministic checks & opt-in QA (Hard Rule 3):** Run relevant `pytest` / `unittest` suites, `cmp -s AGENTS.md CLAUDE.md`, and `git diff --check` before pushing. Model-reviewer quality assurance (`light qa`, `mid qa`, `mega qa`) is explicit opt-in only.

## Automatic Claude and Codex jobs (Brando, 11-03-2026)

Applies to every job that calls Claude or Codex without a person typing each turn: cron, launchd, queues, loops, supervisors, watchers, tmux, headless. Full rule: [automation rules](https://github.com/brando90/agents-config/blob/main/rules/automation.md); job list: [manifest](https://github.com/brando90/agents-config/blob/main/automation/manifest.md).

- **Transcript log:** a full transcript goes to a log path chosen before the job starts. No `--no-session-persistence`, `--ephemeral` or equivalent. A job with no log path does not start.
- **End condition:** a time limit, item count or stop file; nothing loops forever.
- **Manifest:** the job is listed (what it does, account, schedule, log path, stop command, stop-email) before its first start.
- **Ceiling:** queue gates stop at 80% of the weekly limit, all-model and Fable meters.
- **Stop email:** when a job that was looping stops, it emails `brando.science@gmail.com` only (no Cc or Bcc; Brando, 12-28-2026): what it was doing, why it stopped, suggested next steps (even "done, ignore").
- **No restart** of a stopped job without Brando's yes. Background jobs default to Sonnet 5.5 at medium effort; Opus or Fable at max only with his yes per job.

## What to read before changing an experiment

- [`experiments/README.md`](experiments/README.md) — master index across all campaigns.
- [`experiments/00_program/FINAL_REPORT.md`](experiments/00_program/FINAL_REPORT.md) and [`CKPT_unified_training.md`](experiments/00_program/CKPT_unified_training.md) — completed 48-cell pilot (do not restart or reuse its budget).
- [`experiments/03_qwen_joint_reasoning_retention/results.md`](experiments/03_qwen_joint_reasoning_retention/results.md) and [`experiments/04_qwen_matched_exposure_schedules/results.md`](experiments/04_qwen_matched_exposure_schedules/results.md) — Qwen2.5-1.5B H100 campaign.
- [`experiments/05_pythia_scratch_joint_learning/results.md`](experiments/05_pythia_scratch_joint_learning/results.md) and [`experiments/06_vision_scratch_joint_vs_posttrain/results.md`](experiments/06_vision_scratch_joint_vs_posttrain/results.md) — completed scratch Pythia and ViT campaigns.
- [`experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/results.md`](experiments/07_qwen_stage_sorted_mechanism_and_replay_tail_start_29Nov2026/results.md) — Qwen2.5-1.5B mechanism follow-up (`12/12` H100 cells).
- [`experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/results.md`](experiments/08_qwen_confirmatory_order_replication_start_01Dec2026/results.md) and [`experiments/10_lr_matched_controls_snap_start_13Dec2026/results.md`](experiments/10_lr_matched_controls_snap_start_13Dec2026/results.md) — confirmatory fresh-seed replication (`9/9` H100 cells, pooled `n=6`) and learning-rate-matched controls (`11/11` SNAP H200 cells, frozen `PREREG.md` first).
- [`experiments/09_hypothesis_verdict_and_publishability_start_13Dec2026/results.md`](experiments/09_hypothesis_verdict_and_publishability_start_13Dec2026/results.md) and [`experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/results.md`](experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/results.md) — hash-pinned hypothesis verdict with the publishability checklist, and the release-readiness audit (per-item dumps, identifiers, open author decisions).
- [`paper/`](paper/main.tex) — the pre-registered negative-result paper (`main.tex`, `main.bbl`, `refs.bib`, `qa/` review trail). Rebuild with `pdflatex` twice; recompute its numbers with `python3 paper/verify_paper_numbers.py`; never edit a reported number by hand.
