import copy, gzip, json, pathlib, sys
import pytest

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import exp13_metrics as M
import rescore_exp13 as R
from jr1.common import exact_reward, extract_answer


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def write_jsonl(path, rows, opener=open):
    path.parent.mkdir(parents=True, exist_ok=True)
    with opener(path, "wt") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def rows_fixture():
    return [
        {"id": "a", "question": "Question A", "answer": "work #### 42"},
        {"id": "b", "question": "Question B", "answer": "work #### 5"},
    ]


def make_full_cell(root, ragged=False):
    data = root / "data"
    tag = "cell"
    cell = data / tag
    cell.mkdir(parents=True)
    rows = rows_fixture()
    gsm8k = root / "gsm8k.jsonl"
    write_jsonl(gsm8k, rows)
    full_rounds = []
    for round_index in range(R.N_ROUNDS):
        samples = []
        for item_index, row in enumerate(rows):
            if item_index == 0 and round_index == 0:
                text, truncated = "work #### 42", True
            elif item_index == 0:
                text, truncated = "no numeric answer", False
            else:
                text, truncated = "work #### 5", False
            samples.append({"text": text, "truncated": truncated, "gen_tokens": 512 if truncated else 10})
        full_rounds.append(samples)
    rounds = copy.deepcopy(full_rounds)
    if ragged:
        rounds[-1] = rounds[-1][:1]
    for round_index, samples in enumerate(rounds):
        write_jsonl(cell / f"samples_r{round_index}.jsonl.gz", samples, gzip.open)
    mv = lambda gold, text: False
    strict, lenient, preds = [], [], []
    for samples in full_rounds:
        strict.append([bool(exact_reward(sample["text"], row["answer"])) for sample, row in zip(samples, rows)])
        lenient.append([M.lenient_correct(sample["text"], extract_answer(row["answer"]), mv) for sample, row in zip(samples, rows)])
        preds.append([extract_answer(sample["text"]) for sample in samples])
    rate, pass8, majority = M.sample_metrics(strict, preds)
    rate_lenient, pass8_lenient, _ = M.sample_metrics(lenient, preds)
    majority_correct = [pred == extract_answer(row["answer"]) for pred, row in zip(majority, rows)]
    items = {
        "ids": [row["id"] for row in rows], "strict": [True, True], "extractable": [True, True],
        "lenient": [True, True], "gen_tokens": [10, 10], "nll_tok": [1.0, 1.0],
        "nll_ans": [0.1, 0.1], "rate": rate, "pass8": pass8, "maj": majority_correct,
        "rate_len": rate_lenient, "pass8_len": pass8_lenient,
    }
    with gzip.open(cell / "items_exp13.json.gz", "wt") as f:
        json.dump(items, f)
    env = {
        "evaluator_sha256": R.EVAL_SHA, "metrics_sha256": R.METRICS_SHA,
        "gsm8k_sha256": R.sha256_path(gsm8k), "math_verify": True, "gpu": "test GPU",
        "sample_seeds": list(range(9100, 9100 + R.N_ROUNDS)), "temperature": 0.7, "top_p": 1.0,
        "torch": "2.6.0+cu124", "transformers": "4.57.6", "model_sha256": "a" * 64,
    }
    mean = lambda values: sum(values) / len(values)
    metrics = {
        "tag": tag, "env": env,
        "m0": {"stored_summary_correct": 2, "rescored_correct": 2, "rescore_matches": True},
        "m1": {"nll_tok_item_mean": 1.0, "nll_ans_item_mean": 0.1},
        "m2": {
            "mean_pass_rate": mean(rate), "pass8": mean(pass8), "maj8": mean(majority_correct),
            "mean_pass_rate_lenient": mean(rate_lenient), "pass8_lenient": mean(pass8_lenient),
            "truncated_per_round": [sum(bool(sample["truncated"]) for sample in samples) for samples in rounds],
            "mean_gen_tokens_sampled": 10.0, "max_new_sampled": 512,
        },
        "m3": {
            "strict_acc": 1.0, "lenient_acc": 1.0, "extractable_frac": 1.0,
            "acc_among_extractable": 1.0, "n": 2, "n_extractable": 2,
            "mean_gen_tokens_greedy": 10.0,
        },
        "wall_s": 1.0,
    }
    write_json(cell / "metrics.json", metrics)
    write_json(cell / "env.json", env)
    stored = root / "stored.jsonl"
    write_jsonl(stored, [{"id": row["id"], "correct": True, "truncated": False, "text": row["answer"]} for row in rows])
    manifest = root / "cells.tsv"
    manifest.write_text(f"{tag}\t/tmp/ckpt\t{stored}\t0\n")
    return {"data": data, "cell": cell, "rows": rows, "gsm8k": gsm8k, "manifest": manifest, "metrics": metrics}


def test_truncated_samples_are_wrong_and_do_not_vote(tmp_path):
    fixture = make_full_cell(tmp_path)
    rounds, _ = R.read_samples(fixture["data"], "cell", 2)
    scored = R.score_samples(rounds, fixture["rows"], lambda gold, text: False)
    assert scored["counts"] == {"truncated": 1, "strict_credited_truncated": 1, "lenient_credited_truncated": 1}
    assert scored["strict"][0][0] is False and scored["lenient"][0][0] is False
    assert scored["preds"][0][0] is None
    metrics, _, _ = R.sampled_metrics(scored, fixture["rows"])
    assert metrics["mean_pass_rate"] == 0.5
    assert metrics["pass8"] == 0.5
    assert metrics["maj8"] == 0.5
    assert fixture["metrics"]["m2"]["mean_pass_rate"] == 0.5625
    assert fixture["metrics"]["m2"]["pass8"] == 1.0
    assert fixture["metrics"]["m2"]["maj8"] == 1.0


def test_ragged_and_missing_rounds_are_rejected(tmp_path):
    fixture = make_full_cell(tmp_path, ragged=True)
    with pytest.raises(ValueError, match="expected 2"):
        R.read_samples(fixture["data"], "cell", 2)
    (fixture["cell"] / "samples_r0.jsonl.gz").unlink()
    with pytest.raises(ValueError, match="missing"):
        R.read_samples(fixture["data"], "cell", 2)


def test_m4_lenient_includes_strict_and_discloses_generation_deviation(tmp_path):
    fixture = make_full_cell(tmp_path)
    data = fixture["data"]
    cell = data / "base_8shot"
    cell.mkdir()
    env = copy.deepcopy(fixture["metrics"]["env"])
    write_json(cell / "metrics.json", {"tag": "base_8shot", "env": env, "m4": {
        "n": 2, "strict": 0, "lenient": 0, "extractable": 0, "truncated": 1, "mean_gen_tokens": 0,
    }})
    write_json(cell / "env.json", env)
    samples = [
        {"id": "a", "text": "The answer is 42. Ignore 41", "truncated": False, "gen_tokens": 10},
        {"id": "b", "text": "work #### 5", "truncated": True, "gen_tokens": 20},
    ]
    write_jsonl(cell / "m4_items.jsonl.gz", samples, gzip.open)
    corrected, _, _ = R.rescore_m4_cell(data, fixture["rows"], lambda gold, text: False,
                                        R.sha256_path(fixture["gsm8k"]), 2, R.SCORER_VERSIONS)
    assert corrected["m4"]["strict"] == 1
    assert corrected["m4"]["lenient"] == 2
    assert corrected["m4"]["extractable"] == 1
    assert corrected["m4"]["truncated"] == 1
    assert corrected["m4"]["mean_gen_tokens"] == 15
    assert corrected["rescoring"]["protocol_status"] == "DEVIATION_DISCLOSED_NOT_FROZEN_COMPLIANT"
    assert corrected["rescoring"]["generation_deviations"]


def test_rescore_all_preserves_original_and_writes_corrected_evidence(tmp_path):
    fixture = make_full_cell(tmp_path)
    original_bytes = (fixture["cell"] / "metrics.json").read_bytes()
    out = tmp_path / "corrected"
    result = R.rescore_all(fixture["data"], fixture["manifest"], fixture["gsm8k"], out,
                           expected_n=2, expected_cells=1, expected_gsm8k_sha=None,
                           versions=R.SCORER_VERSIONS, mv=lambda gold, text: False)
    assert result["cells"] == 1
    assert (fixture["cell"] / "metrics.json").read_bytes() == original_bytes
    corrected = R.load_json(out / "cell" / "metrics.json")
    assert corrected["m2"]["mean_pass_rate"] == 0.5
    assert corrected["m2"]["pass8"] == 0.5
    assert corrected["m2"]["maj8"] == 0.5
    assert corrected["m0"]["item_rescore_all"] is True
    assert corrected["m0"]["item_rescore_matches"] == 2
    assert corrected["m3"]["truncated"] == 0
    assert corrected["rescoring"]["counts"]["truncated"] == 1
    assert (out / "cell" / "DONE").read_text() == "rescore_v1\n"
    items = R.load_json(out / "cell" / "items_exp13.json.gz", gzip.open)
    assert items["rate"] == [0.0, 1.0]
    assert items["pass8"] == [False, True]
    assert items["maj"] == [False, True]


def test_failed_rescore_leaves_no_final_or_temporary_output(tmp_path):
    fixture = make_full_cell(tmp_path, ragged=True)
    out = tmp_path / "corrected"
    with pytest.raises(ValueError, match="expected 2"):
        R.rescore_all(fixture["data"], fixture["manifest"], fixture["gsm8k"], out,
                      expected_n=2, expected_cells=1, expected_gsm8k_sha=None,
                      versions=R.SCORER_VERSIONS, mv=lambda gold, text: False)
    assert not out.exists()
    assert list(tmp_path.glob(".rescore-exp13-*")) == []


def test_version_mismatch_and_invalid_items_are_rejected(tmp_path):
    with pytest.raises(RuntimeError, match="scorer version mismatch"):
        R.validate_versions({"math-verify": "0.8.0", "latex2sympy2_extended": "1.11.0"})
    with pytest.raises(ValueError, match="item array"):
        R.validate_items({"ids": ["a", "b"]}, rows_fixture(), 2)


def test_deterministic_gzip_and_atomic_refusal_to_overwrite(tmp_path):
    value = {"b": [1, 2], "a": True}
    assert R.gzip_json_bytes(value) == R.gzip_json_bytes(value)
    fixture = make_full_cell(tmp_path)
    out = tmp_path / "corrected"
    out.mkdir()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        R.rescore_all(fixture["data"], fixture["manifest"], fixture["gsm8k"], out,
                      expected_n=2, expected_cells=1, expected_gsm8k_sha=None,
                      versions=R.SCORER_VERSIONS, mv=lambda gold, text: False)


def test_stored_evidence_accepts_eval_directory_from_cells_tsv(tmp_path):
    fixture = make_full_cell(tmp_path)
    eval_dir = tmp_path / "eval_full_100"
    eval_dir.mkdir()
    stored_src = R.Path(fixture["manifest"].read_text().strip().split("\t")[2])
    (eval_dir / "items_gsm8k.jsonl").write_text(stored_src.read_text())
    parts = fixture["manifest"].read_text().strip().split("\t")
    parts[2] = str(eval_dir)
    fixture["manifest"].write_text("\t".join(parts) + "\n")
    out = tmp_path / "corrected_dir"
    R.rescore_all(fixture["data"], fixture["manifest"], fixture["gsm8k"], out,
                  expected_n=2, expected_cells=1, expected_gsm8k_sha=None,
                  versions=R.SCORER_VERSIONS, mv=lambda gold, text: False)
    corrected = R.load_json(out / "cell" / "metrics.json")
    assert corrected["m0"]["item_rescore_all"] is True
