The paper’s headline numbers match the raw cells. The snapshot is still not a sound arXiv/SDR release: the draft is unfinished, and a deposit would publish per-item benchmark dumps plus cluster and personal identifiers.

## What I verified

| Check | Result | How |
|---|---|---|
| Paper headline means, paired contrasts, CIs, sign-flip p-values | PASS | Independent recompute from `cell_summaries_final.json`, Exp 07/08 `cell_metrics.json`, and 11 Exp 10 `summary.json` files; Student-t with `df=n-1`, exact two-sided sign-flip |
| Hash pins | PASS | SHA-256 of the four pinned inputs, including Exp 10 concatenated summaries `4291b2d2…d7d8` |
| `python3 experiments/09_*/verify_verdict.py` | PASS | Exit 0; hashes matched |
| `python3 paper/verify_paper_numbers.py` | PASS | Exit 0; output identical to `paper/verify_paper_numbers_output.txt` |
| GSM8K item dump vs summary | PASS | `seq5e6_s1101` items: 820/1319 = summary `acc` |
| LC-AUC, Aioli weights, retention guard, work, PT drop, RL updates, controller overhead | PASS | Recomputed from receipts / `lc` / charged work |
| Exp 08 CONFIRMED gates | PASS | Fresh `+9.91 [+0.92, +18.89]`, 3/3 positive, mean ≥ +5; pooled `+10.12`, CI lower `+7.48` ≥ +2, `p=0.03125` |
| Exp 10 PREREG arithmetic | PASS | H10-A1 CI excludes 0; H10-B1 lower bound `+3.90` misses `+4`; replay anchor `−2.88` |
| `cmp -s AGENTS.md CLAUDE.md` | PASS | Byte-identical |
| Exp 11 unit tests | PASS | `5 passed` |
| Exp 08 / Exp 07 / evaluate / p05 tests | PASS | 9, 11, 23+2 skip, 9 passed |
| `ITEMS_SHA256SUMS.txt` | PASS | `sha256sum -c`: 165 OK, 0 failed; disk set equals manifest |
| Credential scan | PASS | No Hugging Face / OpenAI-style / GitHub / AWS / Google / Slack / private-key / bearer hits |
| Paper and mega-report compile | PASS | `pdflatex` twice; paper 11 pages, report 14 pages |
| `audit_release.py` on this snapshot | FAIL | Snapshot has no `.git`; `git ls-files` exits 128 |
| Documented Exp 03 data tests | FAIL | Missing `ahocorasick`; prompt-string assertion fails |
| Documented pilot tests | FAIL | macOS has no `/proc`; prepared pilot data absent; one float equality fail |
| `analyze_exp10.py` | NOT CHECKED | Script writes `analysis_output.json`; numbers recomputed independently instead |
| Release tags | NOT CHECKED | No git metadata in this snapshot |

## Findings

### Blocker

**B1. A public deposit would expose SUNetIDs, cluster paths, personal emails, and a Mac home path**

- Files: `experiments/03_qwen_joint_reasoning_retention/collect/cell_summaries_final.json` (for example lines 60, 138: `"/scratch/users/<cluster-user>/ut_jr1/..."`); all 11 Exp 10 `collected/runs10/*/eval/full_100/summary.json` files (for example `seq5e6_s1101/.../summary.json` line 28: `"/lfs/skampere2/0/<cluster-user>/ut_exp10/runs/10/seq5e6_s1101/ckpt_100"`); `AGENTS.md` lines 30 and 41 (`<email>`, `<email>`); `experiments/CKPT_MASTER_<agent-session-id>.md` line 10 (`/Users/<user>/unified-training`).
- Independent scan of the snapshot: `<cluster-user>` in 117 files, `/lfs/` in 78, `/scratch/users/` in 44, SNAP hostnames in 93, gmail in 32, `/Users/<user>` in 4. 12 of 14 hash-pinned verifier inputs contain identifiers.
- Counterexample: depositing the tree as-is, which Exp 11 `results.md` section 5 item 3 recommends, publishes the SUNetID `<cluster-user>` inside cluster paths. Exp 09 S4 asks for those paths to be removed or cleared before deposit. Scrub a derivative copy and regenerate the pin table, or keep identifiers out of the SDR package.

### Major

**M1. The paper is still a draft and is not submittable**

- `paper/main.tex` lines 11–12: `\todo{final author list, affiliations and advisor sign-off (B5)}` and `\date{Draft v3, December 14, 2026}`.
- Line 121: `\todo{tag a release; scrub cluster paths before an SDR deposit}`.
- `pdftotext paper/main.pdf` shows both TODOs and “Draft v3”.
- README and Exp 11 call the paper v3.2; the source date line still says Draft v3. Gemini round 5 reviewed v3.1 (`paper/qa/gemini_paper_qa_round5.md`). `paper/qa/response_round4.md` records later v3.2 edits. B4 is not an independent PASS on the current source.
- Remove TODOs, set the real author list and date, rebuild the PDF, then rerun independent review.

**M2. 165 per-item evaluation dumps and 11 training logs are in the tree, against `AGENTS.md` and Exp 09 S2**

- Count: 165 `items_*.jsonl` files, 46,650,152 bytes; 11 `log.jsonl` files, 26,035,343 bytes.
- `items_gsm8k.jsonl` and `items_math500.jsonl` store gold answers and full generations, for example `gsm8k:test:2` gold `7E+4` with the model’s chain-of-thought. `items_lc_mmlu.jsonl` stores MMLU item ids and gold letters.
- `AGENTS.md` line 23: “Never commit model weights, raw per-item dumps, secrets, or credentials.” Exp 03 `PROTOCOL.md` line 125: per-item outputs stay off Git. Exp 09 S2: exclude generations unless benchmark terms allow them.
- No `verify_*` / `analyze_*` script reads these dumps. Keep the SHA-256 manifest, archive the dumps outside the deposit, and drop them from the public package.

**M3. Exp 11 inventory numbers do not describe this commit**

- `experiments/11_*/results.md` lines 4, 25, 71 and `experiments/README.md` line 29 say 661 tracked files, audited commit `fe67949`.
- `experiments/11_*/audit_output.json` says `"audited_commit": "fe67949..."` and `"tracked_files": 670`. Snapshot file count before tests: 670.
- Identifier table in `results.md` (for example `<cluster-user>` 116 files, `/lfs/` 75) disagrees with `audit_output.json` (`<cluster-user>` 117, `/lfs/` 78).
- The narrative is the parent tree; the JSON is the current tree, still labeled `fe67949`. Re-run the audit on the tagged commit and make `results.md`, `experiments/README.md`, and `audit_output.json` agree.

**M4. H10-A1 is labeled “survives” after the pre-registered hardware rule failed**

- `experiments/10_*/PREREG.md` lines 32–34: if either anchor `|Δ| > 2.0` pp, cross-hardware contrasts are UNRELIABLE and “the verdict then uses only the direction of H10-A1”.
- Replay anchor: H200 `62.40` vs H100 `65.28` = `−2.88` pp.
- `paper/main.tex` abstract line 18: “the J-R1 advantage survives, at +3.71 pp [+0.43, +7.00]”, then later “read by direction only”. Section 4.5 line 103: “the pre-registered rule scores the advantage as surviving LR matching.”
- The `+0.43` pp lower bound is a cross-hardware interval. After H10-A2, the licensed claim is direction only. README finding 9 and `latex/results/10_*.tex` line 5 also say SURVIVES.
- Rewrite the verdict to match PREREG: direction holds; the CI “survives” label does not apply while the hardware flag is UNRELIABLE.

**M5. Licensing and package items required by Exp 09 S1–S2 are still open**

- `LICENSE` is Apache-2.0 text, 11,357 bytes, no copyright-holder line, no `NOTICE`.
- No CC-BY-4.0 statement for the paper or metrics.
- No whole-tree `SHA256SUMS.txt`; root README does not pin torch/transformers (those pins live in Exp 03/08 protocols: torch 2.6.0+cu124, transformers 4.57.6).
- Exp 11 itself marks S1 OPEN, S2 PARTLY OPEN, S3 OPEN.

**M6. `experiments/09_*/results.md` is stale relative to the paper and later experiments**

- Line 4 and section 8: “Exp 10 running”; B3 “IN PROGRESS”; “Paper draft v2”; “Gemini QA … round 3 pending”; TLDR still says Exp 10 is running.
- Current paper is v3.2 and includes Exp 10. A reader following `AGENTS.md` “what to read before changing an experiment” gets a pre-Exp-10 status page.

**M7. New Exp 10 LaTeX headline calls Part B “lr-matched interleaved”**

- `latex/results/10_lr_matched_controls_snap_start_13Dec2026.tex` line 5 and `latex/mega_results.tex` line 13: “stage_sorted beats lr-matched interleaved (1e-6)”.
- Part B compares `stage_sorted` at `5e-6` with `interleaved` at `1e-6`. The paper was corrected after Gemini round 5; the new fragment reintroduces the old label. The fragment body at line 8 is accurate (“interleaved at its own lower learning rate”).

### Minor

**m1. Version labels disagree.** `paper/main.tex` date is Draft v3, 14 Dec 2026. README, overview, and Exp 11 say v3.2. Gemini round 5 is titled v3.1.

**m2. `docs/agent-docs/architecture.md` line 19** says `verify_paper_numbers.py` “recomputes every paper number from raw cells”. The script’s own docstring says it covers numbers that `verify_verdict.py` does not. Exp 03 Table 1 and LC-AUC are outside that script. I recomputed those separately; they match.

**m3. `paper/make_fig1.py` never calls `ax.grid(True)`**, contrary to `AGENTS.md` line 29.

**m4. Table 2 footnotes start at `b`** (`paper/main.tex` lines 78–80).

**m5. Abstract ARC cost drops the minus signs:** “at a cost of 3.30 pp [1.49, 5.11]” (`paper/main.tex` line 18). The signed contrast is `−3.30 [−5.11, −1.49]`.

**m6. Documented local checks are incomplete on this host.** `docs/agent-docs/build-and-dev.md` Exp 03 commands: `jr1.test_data` needs `pyahocorasick`; `test_prompt_matches_campaign_copy` looks for a one-line `return "..."` that `jr1_campaign.py` lines 680–684 no longer contain. Pilot tests need Linux `/proc` and gitignored prepared data.

**m7. `audit_release.py` scan gaps.** `TEXT_SUFFIX` skips `LICENSE`, `SHA256SUMS`, `CELL_DONE`, `.sha256`, PDFs, and PNGs. It inventories with `git ls-files`, so an unpacked snapshot cannot run the documented command. I scanned those files separately and found no credentials.

**m8. Mega report omits Exp 11** (`latex/mega_meta.tex` `\MegaCount{9}`). Compile succeeds, with overfull boxes up to 73 pt.

**m9. `paper/main.tex` line 113 still says sequential has “about 138 RL updates”.** That is correct for Exp 03 (mean 138). Exp 10 sequential at `5e-6` used 162–175 RL updates (mean 166.7). Optional clarification only.

**m10. `experiments/README.md` line 5** says 0 failed cells across all campaigns. That matches the recorded denominators I checked for Exps 03, 04, 07, 08, and 10.

## Area summaries

**A. Paper claims against evidence.** No numerical findings. Abstract, Tables 1–3, Exp 07 table, preference ranges, DPO losses, anchors, and the Exp 10 contrasts all match independent recomputation to the reported rounding. Verdict words that are numerically grounded (`CONFIRMED` for H8-primary, `weakened` for H10-B1, J-R1 ARC fail, “false” for the strong hypothesis in this regime) match the frozen rules and the cells. The unsupported verdict wording is the H10-A1 “survives” label in M4.

**B. Statistical validity.** Pairing by seed is the right unit. Exp 03 and Exp 08 confirmatory contrasts were pre-registered. Exp 08 pooling of sealed seeds 1101–1103 with fresh 1104–1106 is what `PROTOCOL.md` froze; the fresh-seed gate also passed. n=3 results are correctly treated as descriptive. Other p-values are unadjusted, as the paper says. The hardware-rule application is the problem (M4). Cross-hardware pairing of H100 Exp 03/04 arms with H200 Exp 10 arms is disclosed, but the “survives” wording still uses the CI rule that H10-A2 suspends.

**C. Release hygiene.** No credentials found. Do not deposit: 165 item dumps (46.7 MB) with gold labels and generations; 11 training logs (26.0 MB); SUNetID/cluster paths; gmail addresses; Mac paths; incomplete license/NOTICE/CC-BY metadata. `ITEMS_SHA256SUMS.txt` is correct. `audit_release.py` detects the identifier classes it claims, but its committed `results.md` counts are for a 661-file parent, and the script cannot run without git. Recommendation: do not deposit the tagged tree as-is.

**D. Documentation consistency.** `AGENTS.md` and `CLAUDE.md` match. Folder names and Exp 03/04/07/08/10 completion counts match the records. Failures: Exp 11 661 vs 670 (M3), stale Exp 09 status (M6), paper version labels (m1), architecture overclaim (m2), documented tests that fail here (m6), `audit_release.py` requiring git (m7).

**E. Technical-report fragments.** Exp 08 and Exp 09 fragment numbers match the corresponding `results.md` files and my recomputation. Exp 10 numbers match; the Part B “lr-matched interleaved” headline does not (M7). Both the paper and the mega report compiled with TeX Live 2024.

**F. Other.** The scientific negative result is in better shape than the release package. What must change before arXiv/SDR: finish B5 and strip TODOs; stop calling H10-A1 “survives” after the failed drift check; scrub or exclude identifiers; exclude per-item dumps and training logs; fix license/package metadata; tag a release; align Exp 11 counts with the tagged tree; refresh Exp 09 status; correct the Exp 10 LaTeX headline; rerun independent review on that frozen source.

The current commit is not a sound basis for an arXiv submission or an SDR deposit.

VERDICT: DO-NOT-MERGE
