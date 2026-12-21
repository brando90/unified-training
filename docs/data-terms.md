# Terms of the datasets and models used

**Doc link:** <https://github.com/brando90/unified-training/blob/main/docs/data-terms.md>
**Date:** 12-20-2026. **Status:** a source reading, not legal advice. Each row was read on 12-20-2026 from the dataset or model card, the original repository or the original paper; `UNVERIFIED` marks what could not be read in a primary source. The copyright holder and the license split of this repository are in [`NOTICE`](../NOTICE). Scope: the Qwen2.5-1.5B experiments (03, 04, 07, 08, 10) and the Pythia experiment 05; the vision experiment 06 uses other data that is not reviewed here.

## What this repository redistributes

Nothing from these datasets in the current tree: no benchmark questions, gold answers or model generations are tracked (a probe for the first GSM8K test question and the first MATH-500 problem finds nothing; the only tracked JSON-lines files are two Exp 06 vision result files; `p05_results.tgz` holds no per-item files). The Exp 10 per-item dumps, which did hold benchmark items, gold answers and generations, were removed on 12-20-2026 ([`ARCHIVED.md`](../experiments/10_lr_matched_controls_snap_start_13Dec2026/collected/runs10/ARCHIVED.md)). **Git history still holds them** (last commit: `c8f65fe`), so a curated derivative must be built from an export of the current tree and not from history. None of the licenses below mentions model generations; if generations are published next to dataset text, the dataset's notice and share-alike terms attach to that text.

## Terms (revision read in parentheses)

| Item | License | Duty | Caveat |
|---|---|---|---|
| `openai/gsm8k`, main (740312a) | MIT (card and repository `LICENSE`) | Keep the 2021 OpenAI notice and permission text with copies; no share-alike | None found. |
| `HuggingFaceH4/MATH-500` (6e4ed1a) | The card states no license (UNVERIFIED). Upstream Hendrycks MATH and OpenAI PRM800K are MIT | Upstream MIT: keep the Hendrycks (2021) and OpenAI (2023) notices | The 500 problems are a random draw from the MATH test set. The original MATH dataset on Hugging Face was disabled after a copyright notice (Jan 2025) from Art of Problem Solving, which alleges the problems and solutions copy its proprietary material, so the MIT label may not clear the text. Treat redistribution of MATH-500 text as unresolved. |
| `cais/mmlu` (c30699e); only the `test` split is used | MIT | Keep the 2020 Hendrycks notice | The questions were hand-collected from freely available online sources and the paper states no permission. The `auxiliary_train` split mixes ARC, MC_TEST, OBQA and RACE items (licenses UNVERIFIED; unused here). |
| `allenai/ai2_arc`, ARC-Easy (210d026) | CC BY-SA 4.0 (card metadata only; the card's licensing section is empty) | Credit the creators, link the license, mark changes; adaptations under BY-SA 4.0 or a compatible license | Table 7 of the ARC paper says the largest source (about 65% of the Easy items) was supplied for non-commercial research and some items carry third-party copyright notices; the card mentions neither, so non-research redistribution is UNVERIFIED. |
| `Salesforce/wikitext`, wikitext-2-raw-v1 (b08601e) | CC BY-SA 3.0 (card metadata also lists the GNU Free Documentation License; the card body says CC BY-SA 4.0) | Attribution, license link, keep notices; share-alike for adaptations | The text is extracted from Wikipedia Good and Featured articles; the card contradicts itself on the license version. |
| `HuggingFaceH4/ultrafeedback_binarized` (3949bf5), upstream `openbmb/UltraFeedback` (40b4365) | MIT (both cards; upstream `LICENSE`, 2023 THUNLP) | Keep the notice; the card asks, but does not require, citing the UltraFeedback paper | The completions are third-party model outputs (17 models, among them GPT-4, GPT-3.5-turbo, Bard and Llama-2-chat) with GPT-4 ratings. The Llama 2 Community License bars using Llama outputs to improve other language models (except Llama 2 derivatives), and OpenAI's current terms bar using output to build competing models, with narrow carve-outs. Terms of the other models and of the prompt sources are UNVERIFIED. This matters for DPO on these preferences; this note draws no conclusion. |
| `EleutherAI/lambada_openai` (900124b) | Card metadata MIT; card body "Modified MIT" (OpenAI gpt-2 repository); upstream LAMBADA CC BY 4.0 | Keep the OpenAI notice; credit Paperno et al. for the upstream data | The passages come from BookCorpus novels whose copyright status neither the Zenodo record nor the paper addresses; the card does not say which license governs the data file. |
| `Qwen/Qwen2.5-1.5B` (8faed76) | Apache-2.0 | Give recipients the license, keep notices, mark modified files | Only the 3B and 72B sizes use a different license. The training data is not described on the card. |
| `EleutherAI/pythia-160m` (50f5173) | Apache-2.0 | As for Qwen | The card says research use, not deployment (guidance, not a license term). Trained on the Pile, whose component licenses are UNVERIFIED. The Hugging Face repository has no `LICENSE` file; the text is on GitHub. |

## What follows for this project (my reading)

1. The current tree needs no further attribution beyond the citations already in the paper.
2. Do not publish per-item dumps for ARC-Easy, WikiText (share-alike) or MATH-500 (unresolved) without accepting those terms; the private tarball stays private.
3. Decide whether the paper's data statement should mention that the UltraFeedback completions are third-party model outputs.

UNVERIFIED overall: the MATH-500 license itself; ARC's license beyond the card metadata; the terms of Bard, WizardLM, Vicuna, Alpaca, UltraLM, MPT and StarChat; the licenses of ShareGPT, FLAN, Evol-Instruct, UltraChat, MC_TEST, OBQA and RACE; the Pile's components; OpenAI's 2023-era terms. No canary string or request not to publish test sets in plain text was found in any card, README or paper read.
