# Archived files (removed from `main` on 12-20-2026)

The per-item evaluation dumps (`<cell>/eval/*/items_*.jsonl`, 165 files, 46.7 MB) and the per-step training logs (`<cell>/log.jsonl`, 11 files, 26.0 MB) of the 11 Exp 10 cells were removed from `main`, because the repository policy (`AGENTS.md`) says never to commit raw per-item dumps. They hold benchmark items, gold answers and model generations. No verification or analysis script reads them: the paper's recomputation scripts read only the `summary.json` and receipt files that stay here (the paper's Reproducibility paragraph lists the few quoted, not recomputed, values).

Git history keeps them, so the removal changes what the next commit publishes, not what is already public. The last commit that holds them is `c8f65fe`. Restore and verify from the repository root:

```bash
git checkout c8f65fe -- experiments/10_lr_matched_controls_snap_start_13Dec2026/collected/runs10
shasum -a 256 -c experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/ITEMS_SHA256SUMS.txt   # Linux: sha256sum -c
shasum -a 256 -c experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/LOGS_SHA256SUMS.txt
```

A private copy of the 176 files outside Git (one tarball, 12,564,830 bytes, kept by the author and not in this repository) has sha256 `10cda8d648a7184590fe584009de43f52f103918d0ec9a37c8599efbb854ceaa`; before the files were removed, the tarball was extracted and all 176 files matched the two manifests.
