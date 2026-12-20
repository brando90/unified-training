# Exp 11: arXiv v1 and Stanford Digital Repository (SDR) release readiness

**Doc link:** <https://github.com/brando90/unified-training/blob/main/experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/README.md>
**Started:** 12-20-2026. **Status:** COMPLETE (CPU-only audit; no GPU, no model calls, nothing published or deleted). Results: [`results.md`](results.md).

**Question.** Which items of Exp 09 section 5 (B1 to B6 for arXiv, S1 to S4 for SDR) are still open, and what in the repository blocks a public deposit?

**Files.**
- [`audit_release.py`](audit_release.py): read-only, standard-library audit (file inventory by class, credential scan, identifier scan split by hash-pinned inputs, per-item dump check, LICENSE and paper TODO check, release tags). It never prints a matched secret.
- [`test_audit_release.py`](test_audit_release.py): five deterministic unit tests on synthetic inputs.
- [`audit_output.json`](audit_output.json): the audit result for the audited commit named inside it.
- [`ITEMS_SHA256SUMS.txt`](ITEMS_SHA256SUMS.txt): `sha256sum` manifest of the 165 tracked per-item evaluation dumps.

**Run.**

```bash
cd experiments/11_arxiv_sdr_release_readiness_start_20Dec2026
python3 -m pytest -q test_audit_release.py
python3 audit_release.py --write
(cd ../.. && sha256sum -c experiments/11_arxiv_sdr_release_readiness_start_20Dec2026/ITEMS_SHA256SUMS.txt | tail -1)
```
