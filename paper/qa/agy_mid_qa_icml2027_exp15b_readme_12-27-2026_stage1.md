**TLDR-start:** [unified-training: Stage 1 Round-5 Mid Quality Assurance (QA) audit] Performing a read-only technical and statistical audit of commit `1727c78` in `/Users/brandomiranda/unified-training`, covering Experiment 15 Wave 2 (`AMENDMENT_01.md`, Slurm batch script, configurations, SHA-256 hashes, tokenizer settings, and analysis script), root `README.md` claims against verified paper numbers and Experiments 14–16 interim results, and International Conference on Machine Learning (ICML) 2027 readiness scoring.
### Stage 1 Technical & Statistical Audit — Round-5 Mid QA (`unified-training`, commit `1727c78`)

Audited strictly read-only against disk at commit `1727c78562b8bb034c1e8be0776894e6f2bb5248` (`0` files edited). Deterministic checks run read-only:
- `python3 paper/verify_paper_numbers.py` → `OK: hashes matched; numbers recomputed from raw cells`
- `pytest -p no:cacheprovider -q experiments/15_second_family_and_scale_replication_start_25Dec2026/test_readiness_exp15.py` → `3 passed`

---

### 1. Audit Summary (Verdict: **CONDITIONAL HOLD — 1 Launch Blocker, 1 High-Risk Operational/Gate Discrepancy, 12 Minor Findings**)

Do **not** submit [cells15_partB_and_3b_lr.sbatch](file:///Users/brandomiranda/unified-training/experiments/15_second_family_and_scale_replication_start_25Dec2026/cells15_partB_and_3b_lr.sbatch) until **BLOCKER-1** (the broken `USR1` requeue trap paired with a tight `03:30:00` wall limit) is fixed. **BLOCKER-2** (readiness-gate `STOP`-stripping vs. frozen `jr1.train` un-cut reinforcement learning [RL] rollouts) should be checked with a 2-minute un-cut probe on `ibm-granite/granite-3.3-2b-base` before committing 13 NVIDIA H100 Graphics Processing Unit (GPU) cells.

---

### 2. Concrete Findings (`BLOCKER` / `MINOR` / `PASS`)

#### BLOCKERS

1. **[BLOCKER-1] Broken `USR1` requeue trap overwrites `common.sh`, removes restart cap, and risks silent cell abandonment under tight `03:30:00` wall limit**
   - **Files:** [cells15_partB_and_3b_lr.sbatch](file:///Users/brandomiranda/unified-training/experiments/15_second_family_and_scale_replication_start_25Dec2026/cells15_partB_and_3b_lr.sbatch#L8-L26), [common.sh](file:///Users/brandomiranda/unified-training/experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1/sherlock/common.sh#L7-L26)
   - **Evidence:** Line 22 sources `common.sh`, which already installs `_jr1_on_usr1` (lines 7–16) with a `JR1_MAX_REQUEUE=3` restart cap, `scontrol requeue "$SLURM_JOB_ID"`, and no `exit 0`. Line 26 then **overwrites** that trap with:
     `trap 'jr1_log "Caught USR1; requeuing ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; exit 0' USR1`
   - **Three failure modes:**
     1. *No requeue cap:* drops `SLURM_RESTART_COUNT < JR1_MAX_REQUEUE`, allowing infinite requeues on stuck/slow cells.
     2. *Silent-abandonment `exit 0` race:* `jr1_run` (`common.sh` L19–26) runs Python in the background and waits in a loop so `USR1` fires immediately. Calling `exit 0` inside the trap exits the batch shell with status `0` while Python is still alive and Slurm is processing the requeue request asynchronously; if `exit 0` completes before requeue transitions state (or if `scontrol` hits a transient hiccup), Slurm can record `COMPLETED (0:0)` with no `CELL_DONE` and silently abandon the cell.
     3. *High likelihood of hitting `USR1` at `3h15m`:* `-t 03:30:00` with `--signal=B:USR1@900` gives only `3h15m` usable wall time. In [readiness_wave2_summary.json](file:///Users/brandomiranda/unified-training/experiments/15_second_family_and_scale_replication_start_25Dec2026/readiness_wave2_summary.json#L218), `granite-3.3-2b-base` took `1033.1 s` (`~516 s`/mode) vs. `261.8 s` for `Qwen2.5-3B` ([readiness_wave1_summary.json](file:///Users/brandomiranda/unified-training/experiments/15_second_family_and_scale_replication_start_25Dec2026/readiness_wave1_summary.json#L214)), and `Qwen2.5-3B` Part A already required `-t 04:00:00` ([experiments/15_.../results.md](file:///Users/brandomiranda/unified-training/experiments/15_second_family_and_scale_replication_start_25Dec2026/results.md#L23)). A full training run (`1,279` microbatches, `401` RL updates) plus 5 learning-curve (`lc`) and 1 full Hugging Face (`hf`) evaluation easily approaches or exceeds `3h15m`.
   - **Required fix:** Delete line 26 (use `common.sh`'s `_jr1_on_usr1`), raise `-t 06:00:00` (matching [cells14.sbatch](file:///Users/brandomiranda/unified-training/experiments/14_same_hardware_lr_schedule_and_mechanism_start_25Dec2026/cells14.sbatch#L8) and [cells16.sbatch](file:///Users/brandomiranda/unified-training/experiments/16_rl_mechanism_lr_kl_entropy_start_25Dec2026/cells16.sbatch#L8)), and add `--resume` to `base_granite` evaluation on line 55.

2. **[BLOCKER-2] Readiness-gate RL probe strips `STOP` strings, but frozen `jr1.train` `loss_rl` does NOT — unverified RL signal & runtime risk for `granite-3.3-2b-base`**
   - **Files:** [readiness_exp15.py](file:///Users/brandomiranda/unified-training/experiments/15_second_family_and_scale_replication_start_25Dec2026/readiness_exp15.py#L129-L150), [jr1/train.py](file:///Users/brandomiranda/unified-training/experiments/03_qwen_joint_reasoning_retention/expt_v1/jr1[agy] print timeout after 5m0s with turn in progress; returning partial output
error: print timeout after 5m0s with the turn still in progress; the response is partial
AGY_ERROR: {"short_error":"print timeout after 5m0s with the turn still in progress; the response is partial","status":"DEADLINE_EXCEEDED","retryable":false,"reason":"print_timeout"}
