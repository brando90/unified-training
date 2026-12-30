"""Synthetic full-suite fixtures for the frozen six-contrast analysis."""
import json
import math

import pytest

import analyze_exp15 as A


def _cell(root, arm, seed=None, correct=600):
    cell = root / (arm if seed is None else f"{arm}_s{seed}")
    path = cell / "eval" / ("full_000" if seed is None else "full_100")
    path.mkdir(parents=True)
    summary = {"suite": "full", "status": "complete", "complete": True}
    for bench, n in A.DENOMINATORS.items():
        hits = correct if bench == "gsm8k" else n // 2
        summary[bench] = {"n": n, "expected_n": None if bench in ("pref", "wikitext") else n,
                          "complete": True, "acc": hits / n, "correct": hits}
    summary["arc_easy"]["acc_raw"] = 0.75
    summary["wikitext"].update(nll_per_token=2.1, tokens=12000, correct=None, acc=None)
    (path / "summary.json").write_text(json.dumps(summary))
    (cell / "env.json").write_text(json.dumps({"code_commit": A.CODE, "gpu": {"name": "NVIDIA H100 80GB HBM3"}}))
    if seed is not None:
        order = "stage_sorted" if arm.startswith("stage_sorted_") else "interleaved"
        cfg = arm.removeprefix(order + "_")
        exposure = {
            obj: {"examples": examples, "updates": updates, "optimizer_steps": updates,
                  "target_tokens": examples * 8, "tokens": examples * 16}
            for obj, updates, examples in [("pt", 352, 2816), ("sft", 326, 2608),
                                            ("dpo", 200, 800), ("rl", 401, 1604)]
        }
        exposure["rl"].update(optimizer_steps=70, informative_groups=90, zero_variance_groups=1514,
                              rollouts=12832, generated_tokens=900000)
        receipt = {"status": "complete", "seed": seed, "config_sha256": A.CONFIG_SHA[cfg],
                   "replay": {"order": order, "schedule_sha256": A.SCHEDULE_SHA},
                   "updates": 1279, "optimizer_steps": 948, "exposure": exposure,
                   "precision": {"compute": "bf16", "master": "fp32"}, "work_total": 30000000, "wall_s": 3600}
        (cell / "receipt.json").write_text(json.dumps(receipt))
    (cell / "CELL_DONE").touch()
    return cell


def test_analyze_exp15_partA_and_partB(tmp_path):
    # Part C supplies both low-rate stage-sorted arms.
    for base in ("base_granite", "base_3b"):
        _cell(tmp_path, base)
    for seed in A.SEEDS:
        for arm, count in [("interleaved_granite_lr5e-6", 460), ("stage_sorted_granite_lr5e-6", 592),
                           ("interleaved_granite_lr1e-6", 500), ("stage_sorted_granite_lr1e-6", 606),
                           ("interleaved_3b_lr1e-6", 950), ("stage_sorted_3b_lr1e-6", 1056),
                           ("interleaved_3b", 880), ("stage_sorted_3b", 940)]:
            _cell(tmp_path, arm, seed, count)
    res = A.analyze(tmp_path, list(A.SEEDS))
    assert res["n_complete"] == res["n_planned"] == len(res["ledger"]) == 26
    assert res["bases"]["base_granite"]["arc_easy_raw"] == 75
    assert res["arms"]["stage_sorted_3b"][1102]["arc_easy"] == 50
    assert res["ledger"]["stage_sorted_3b_s1103"]["exposure"]["rl"]["optimizer_steps"] == 70
    assert res["verdicts"] == {"H15_A1": "REPLICATES", "H15_A2": "REVERSES", "H15_A3": "REPLICATES",
                               "H15_B1": "REPLICATES", "H15_B2": "REPLICATES", "H15_B3": "REPLICATES"}
    for key, delta in [("H15_B1", 132), ("H15_B2", 92), ("H15_B3", 106), ("H15_A3", 106)]:
        assert res["contrasts"][key]["gsm8k"]["mean"] == pytest.approx(delta * 100 / 1319)


@pytest.mark.parametrize("seeds", [[], [1101], [1101, 1102, 1102], [1101, 1102, 1104], [1103, 1102, 1101]])
def test_fixed_seeds(tmp_path, seeds):
    with pytest.raises(ValueError, match="seeds"):
        A.analyze(tmp_path, seeds)


def test_paired_gate_and_uncertainty(tmp_path):
    for seed, delta in zip(A.SEEDS, (1, 2, 3)):
        _cell(tmp_path, "interleaved_3b", seed)
        cell = _cell(tmp_path, "stage_sorted_3b", seed, 600 + delta)
    res = A.analyze(tmp_path, list(A.SEEDS))
    assert res["n_complete"] == 6
    assert res["verdicts"] == {"H15_A1": "ATTENUATED_OR_INCONCLUSIVE"}
    g = res["contrasts"]["H15_A1"]["gsm8k"]
    unit = 100 / 1319
    assert g["diffs"] == pytest.approx([unit, 2 * unit, 3 * unit])
    assert g["sd"] == pytest.approx(unit)
    assert g["lo"] == pytest.approx((2 - 4.30265273 / math.sqrt(3)) * unit)
    assert g["hi"] == pytest.approx((2 + 4.30265273 / math.sqrt(3)) * unit)
    assert g["p_signflip"] == 0.25
    assert A._ci95([-1, -2, 0])["p_signflip"] == 0.5
    assert A._ci95([-1, 0, 1])["p_signflip"] == 1
    (cell / "CELL_DONE").unlink()
    res = A.analyze(tmp_path, list(A.SEEDS))
    assert res["ledger"][cell.name]["status"] == "missing_cell_done"
    assert not res["contrasts"] and not res["verdicts"]


@pytest.mark.parametrize("path,field,value", [
    ("summary", "status", "partial"), ("summary", "complete", False), ("summary", "suite", "lc"),
    ("summary", "arc_easy.acc_raw", None), ("summary", "wikitext.nll_per_token", math.nan),
    ("summary", "gsm8k.acc", 0.99), ("summary", "mmlu.complete", False),
    ("receipt", "status", "interrupted"), ("receipt", "seed", 1102), ("receipt", "config_sha256", "wrong"),
    ("receipt", "wall_s", math.inf), ("receipt", "work_total", math.nan),
    ("receipt", "replay.order", "stage_sorted"), ("receipt", "replay.schedule_sha256", "wrong"),
    ("receipt", "exposure.rl.informative_groups", 0), ("receipt", "exposure.sft.updates", 325),
    *[("summary", bench + ".n", 1) for bench in A.DENOMINATORS],
])
def test_invalid_cell_cannot_contribute(tmp_path, path, field, value):
    cell = _cell(tmp_path, "interleaved_3b", 1101)
    file = cell / ("eval/full_100/summary.json" if path == "summary" else "receipt.json")
    data = obj = json.loads(file.read_text())
    *parts, key = field.split(".")
    for part in parts:
        obj = obj[part]
    obj[key] = value
    file.write_text(json.dumps(data))
    res = A.analyze(tmp_path, list(A.SEEDS))
    assert res["ledger"][cell.name]["status"] == "invalid"
    assert res["n_complete"] == 0
    assert not res["arms"]["interleaved_3b"]


def test_missing_receipt_or_bad_json_and_base_marker(tmp_path):
    cell = _cell(tmp_path, "interleaved_3b", 1101)
    (cell / "receipt.json").unlink()
    base = _cell(tmp_path, "base_3b")
    (base / "CELL_DONE").unlink()
    other = _cell(tmp_path, "base_granite")
    (other / "eval/full_000/summary.json").write_text("{")
    res = A.analyze(tmp_path, list(A.SEEDS))
    assert res["n_complete"] == 0
    assert not res["bases"]
    assert res["ledger"][cell.name]["status"] == "invalid"
    assert res["ledger"][base.name]["status"] == "missing_cell_done"
    assert res["ledger"][other.name]["status"] == "invalid"

def test_full_cell_requires_matching_hardware_and_code(tmp_path):
    cell = _cell(tmp_path, "base_3b")
    for gpu, code in (("H200", A.CODE), ("NVIDIA H100 PCIe", A.CODE),
                      ("NVIDIA H100 NVL", A.CODE), (A.GPU, "wrong")):
        (cell / "env.json").write_text(json.dumps({"code_commit": code, "gpu": {"name": gpu}}))
        res = A.analyze(tmp_path, list(A.SEEDS))
        assert res["ledger"][cell.name]["status"] == "invalid"
        assert res["n_complete"] == 0
