# Mega QA checkpoint, 12-20-2026, unified-training

Written before launch so a compaction or restart can resume.

- QA_SHA (origin/main at dispatch): d552d175e1a0b5c2cea7bb27eb8a76709e2830c9
- Review base before this session's work: fe67949
- Pinned worktree (detached, clean): ~/.worktrees/unified-training/qa
- Evidence folder: ~/Documents/agent-reports/12-20-2026-unified-training-mega-qa/
- Prompt: question.md. Seats: seats.json. Runner output: qa-run/. Run log: run.log.
- Runner: ~/agents-config/tools/mega-qa-runner/mega_qa_runner.py (exit 0 all MERGE, 1 DO-NOT-MERGE, 2 INCOMPLETE, 3 error)
- Launch: CODEX_HOME=<scratchpad>/codex_home_qa timeout 3600 python3 <runner> --prompt-file question.md --workdir <worktree> --out qa-run --config seats.json --timeout 3300
- Usage before launch: weekly all models 52%, weekly Fable 92% (Fable not used; Opus 5.5 at max for the Claude seat). Stop rule: 80% weekly.

## Seats as launched (requested; actual model and effort confirmed by one-line probes)

1. Gemini via agy: gemini-4-carbon, effort high, --sandbox.
2. Claude Code: opus alias resolved to claude-opus-5-5 by a probe, effort max, no MCP, project settings only.
3. Codex: gpt-6.3-astra, model_reasoning_effort ultra (probe header), isolated CODEX_HOME (auth.json symlink plus minimal config), apps and hooks disabled, workspace-write sandbox.
4. Cursor agent: grok-4.7-xhigh, sandbox enabled, MCP servers not approved. Chosen for provider diversity (Gemini, Anthropic and OpenAI are already seated).

## Pending after the run

1. Collate collated.md, deduplicate, verify each finding against the repo, fix confirmed issues, rerun checks.
2. Save reports under experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/mega_qa/ after a secrets and path scan; update results.md section 4 and row B4; push to main.
3. Remove the worktree (git worktree remove) and keep this evidence folder.
4. Append one line to ~/agent-sync/coding/log.md.
5. Final report with ranked next steps.

## Run status

- Launched 17:51 local on 12-20-2026; all four seat processes confirmed alive at +47 s (codex, agy, agent, claude). Runner timeout 3300 s per seat, outer timeout 3600 s, so the latest end is about 18:51.
- Background task id in the Claude Code session: buridgmzu. The run log is run.log; the last line is "runner exit=N".

## 18:30-19:00 local, 12-20-2026: mega QA result and Claude-seat retry
- Run 1 (qa-run/) finished 18:15: agy, codex, cursor-grok valid DO-NOT-MERGE; claude no-verdict (report printed 3 times, ends DO-NOT-MERGE). Not waived.
- Retry of the Claude seat ONLY, same prompt, same pinned worktree (d552d17), subagent tools disabled: out dir qa-run-claude-retry/, launched in background. Weekly all-models 54% at launch (ceiling 80%); Fable 92% unused.
- Fixes in progress on top of d552d17 in ~/unified-training (see TRIAGE.md for the finding list and decisions).
