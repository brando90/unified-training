#!/usr/bin/env python3
"""Rescore cached Exp 13 outputs on CPU without model inference or overwriting inputs."""
import argparse, copy, gzip, hashlib, importlib.metadata, io, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "03_qwen_joint_reasoning_retention" / "expt_v1"))
import exp13_metrics as M
from jr1.common import exact_reward, extract_answer

N_ITEMS = 1319
N_ROUNDS = 8
EVAL_SHA = "2bf3bfd5e63454de18584b3692f6ad1f30bf9588b9f24e997c3fca54116c22c5"
METRICS_SHA = "3f3b2e723d9e21052517df522d45571aca0252d8db22dc59c8b407a31e029387"
GSM8K_SHA = "153639f96ac7036a5b2f3e89da8b0ba097147774a6ec27f8ed3f2509b779f8c8"
SCORER_VERSIONS = {"math-verify": "0.9.0", "latex2sympy2_extended": "1.11.0"}
RESCORE_VERSION = "1.0.0"
ITEM_ARRAYS = ["strict", "extractable", "lenient", "gen_tokens", "nll_tok", "nll_ans", "rate", "pass8", "maj", "rate_len", "pass8_len"]


def sha256_path(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path, opener=open):
    with opener(path, "rt") as f:
        return json.load(f)


def load_jsonl(path, opener=open):
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def atomic_write(path, data):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def json_bytes(value):
    return (json.dumps(value, indent=1, sort_keys=True) + "\n").encode()


def gzip_json_bytes(value):
    raw = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
        f.write(json.dumps(value, sort_keys=True).encode())
    return raw.getvalue()


def scorer_versions():
    return {name: importlib.metadata.version(name) for name in SCORER_VERSIONS}


def validate_versions(actual):
    wrong = {name: (actual.get(name), want) for name, want in SCORER_VERSIONS.items() if actual.get(name) != want}
    if wrong:
        raise RuntimeError(f"scorer version mismatch: {wrong}; required {SCORER_VERSIONS}")


def math_verify_fn():
    from math_verify import parse, verify
    return lambda gold, text: verify(parse(gold), parse(text))


def read_manifest(path, expected_cells):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            tag, ckpt, stored, regen = line.split("\t")
            rows.append({"tag": tag, "ckpt": ckpt, "stored": stored, "regen": regen})
    tags = [row["tag"] for row in rows]
    if len(rows) != expected_cells or len(set(tags)) != len(tags):
        raise ValueError(f"manifest has {len(rows)} rows and {len(set(tags))} unique tags; expected {expected_cells} unique cells")
    if expected_cells == 53 and "base_8shot" not in tags:
        raise ValueError("manifest is missing base_8shot")
    return rows


def read_test_rows(path, expected_n):
    rows = load_jsonl(path)
    ids = [row["id"] for row in rows]
    if len(rows) != expected_n or len(set(ids)) != expected_n:
        raise ValueError(f"GSM8K rows {len(rows)} / unique ids {len(set(ids))}; expected {expected_n}")
    return rows


def validate_items(items, rows, expected_n):
    if items.get("ids") != [row["id"] for row in rows]:
        raise ValueError("item ids differ from GSM8K order")
    for key in ITEM_ARRAYS:
        if key not in items or not isinstance(items[key], list) or len(items[key]) != expected_n:
            raise ValueError(f"item array {key} is missing or has the wrong length")


def read_samples(data, tag, expected_n, expected_rounds=N_ROUNDS):
    rounds, hashes = [], []
    for round_index in range(expected_rounds):
        path = Path(data) / tag / f"samples_r{round_index}.jsonl.gz"
        if not path.exists():
            raise ValueError(f"{tag}: missing {path.name}")
        rows = load_jsonl(path, gzip.open)
        if len(rows) != expected_n:
            raise ValueError(f"{tag} round {round_index}: {len(rows)} rows, expected {expected_n}")
        for item in rows:
            if not {"text", "truncated", "gen_tokens"} <= set(item):
                raise ValueError(f"{tag} round {round_index}: sample lacks text/truncated/gen_tokens")
        rounds.append(rows)
        hashes.append(sha256_path(path))
    return rounds, hashes


def score_samples(rounds, test_rows, mv):
    strict, lenient, preds = [], [], []
    counts = {"truncated": 0, "strict_credited_truncated": 0, "lenient_credited_truncated": 0}
    for samples in rounds:
        strict_round, lenient_round, pred_round = [], [], []
        for sample, row in zip(samples, test_rows):
            truncated = bool(sample["truncated"])
            strict_raw = bool(exact_reward(sample["text"], row["answer"]))
            gold = extract_answer(row["answer"])
            lenient_raw = M.lenient_correct(sample["text"], gold, mv)
            counts["truncated"] += truncated
            counts["strict_credited_truncated"] += truncated and strict_raw
            counts["lenient_credited_truncated"] += truncated and lenient_raw
            strict_round.append(False if truncated else strict_raw)
            lenient_round.append(False if truncated else lenient_raw)
            pred_round.append(None if truncated else extract_answer(sample["text"]))
        strict.append(strict_round)
        lenient.append(lenient_round)
        preds.append(pred_round)
    return {"strict": strict, "lenient": lenient, "preds": preds, "counts": counts}


def sampled_metrics(scored, test_rows):
    rate, pass8, majority = M.sample_metrics(scored["strict"], scored["preds"])
    rate_lenient, pass8_lenient, _ = M.sample_metrics(scored["lenient"], scored["preds"])
    mean = lambda values: sum(values) / len(values)
    metrics = {
        "mean_pass_rate": mean(rate), "pass8": mean(pass8),
        "maj8": mean([pred == extract_answer(row["answer"]) for pred, row in zip(majority, test_rows)]),
        "mean_pass_rate_lenient": mean(rate_lenient), "pass8_lenient": mean(pass8_lenient),
    }
    arrays = {"rate": rate, "pass8": pass8, "rate_len": rate_lenient, "pass8_len": pass8_lenient}
    return metrics, arrays, majority


def stored_evidence(path, items, metrics, test_rows, mv, expected_n):
    if not path:
        return {"m0": {}, "m3": {}}
    stored_file = Path(path)
    if stored_file.is_dir():
        stored_file = stored_file / "items_gsm8k.jsonl"
    stored = load_jsonl(stored_file)
    if len(stored) != expected_n or [row["id"] for row in stored] != [row["id"] for row in test_rows]:
        raise ValueError(f"stored items differ for {stored_file}")
    strict = [bool(exact_reward(row["text"], test["answer"])) for row, test in zip(stored, test_rows)]
    lenient = [M.lenient_correct(row["text"], extract_answer(test["answer"]), mv) for row, test in zip(stored, test_rows)]
    extractable = [M.has_marker_answer(row["text"]) for row in stored]
    for key, recomputed in (("strict", strict), ("lenient", lenient), ("extractable", extractable)):
        if items[key] != recomputed:
            raise ValueError(f"stored item array {key} differs from independent rescoring")
    n_extractable = sum(extractable)
    if not n_extractable:
        raise ValueError("zero extractable stored outputs; accuracy among extractable is undefined")
    mean = lambda values: sum(values) / len(values)
    expected_m3 = {
        "strict_acc": mean(strict), "lenient_acc": mean(lenient),
        "extractable_frac": mean(extractable),
        "acc_among_extractable": sum(ok for ok, ex in zip(strict, extractable) if ex) / n_extractable,
        "n": expected_n, "n_extractable": n_extractable,
    }
    if all("gen_tokens" in row for row in stored):
        expected_m3["mean_gen_tokens_greedy"] = mean([row["gen_tokens"] for row in stored])
    for key, want in expected_m3.items():
        got = metrics["m3"].get(key)
        if got is None or abs(got - want) > 1e-12:
            raise ValueError(f"stored M3 {key}={got} != independently recomputed {want}")
    rescored_correct = sum(strict)
    if metrics["m0"].get("rescored_correct") != rescored_correct:
        raise ValueError("stored M0 rescored count differs from independent item rescoring")
    if metrics["m0"].get("rescore_matches") is not True:
        raise ValueError("stored M0 aggregate parity gate failed")
    have_correct = all("correct" in row for row in stored)
    matches = None
    if have_correct:
        stored_correct = sum(bool(row["correct"]) for row in stored)
        if metrics["m0"].get("stored_summary_correct") != stored_correct:
            raise ValueError("stored summary count differs from stored item labels")
        matches = sum(bool(row["correct"]) == ok for row, ok in zip(stored, strict))
    have_truncated = all("truncated" in row for row in stored)
    truncated = sum(bool(row["truncated"]) for row in stored) if have_truncated else None
    return {
        "m0": {"stored_item_correct_available": have_correct, "item_rescore_matches": matches,
               "item_rescore_total": expected_n if have_correct else None,
               "item_rescore_all": (matches == expected_n) if have_correct else None,
               "cached_item_arrays_match_independent_rescore": True},
        "m3": {"stored_truncated_available": have_truncated, "truncated": truncated},
    }


def check_env(env, gsm8k_sha):
    if env.get("evaluator_sha256") != EVAL_SHA or env.get("metrics_sha256") != METRICS_SHA:
        raise ValueError("evaluator or metrics hash differs from the frozen pins")
    if env.get("gsm8k_sha256") != gsm8k_sha or env.get("math_verify") is not True:
        raise ValueError("GSM8K hash or math-verify gate differs")
    expected = {"sample_seeds": list(range(9100, 9100 + N_ROUNDS)), "temperature": 0.7, "top_p": 1.0,
                "transformers": "4.57.6"}
    for key, want in expected.items():
        if env.get(key) != want:
            raise ValueError(f"environment {key}={env.get(key)!r} != frozen {want!r}")
    if not str(env.get("torch", "")).startswith("2.6.0"):
        raise ValueError(f"environment torch={env.get('torch')!r} != frozen 2.6.0 series")
    if len(env.get("model_sha256", "")) != 64:
        raise ValueError("environment model_sha256 is missing or malformed")


def rescore_full_cell(data, tag, stored_path, test_rows, mv, gsm8k_sha, expected_n=N_ITEMS, versions=None):
    versions = scorer_versions() if versions is None else versions
    cell_dir = Path(data) / tag
    original_metrics_path = cell_dir / "metrics.json"
    original_items_path = cell_dir / "items_exp13.json.gz"
    metrics = load_json(original_metrics_path)
    items = load_json(original_items_path, gzip.open)
    validate_items(items, test_rows, expected_n)
    check_env(metrics.get("env", {}), gsm8k_sha)
    rounds, sample_hashes = read_samples(data, tag, expected_n)
    scored = score_samples(rounds, test_rows, mv)
    sampled, arrays, majority = sampled_metrics(scored, test_rows)
    truncated_rounds = [sum(bool(sample["truncated"]) for sample in samples) for samples in rounds]
    if metrics["m2"].get("truncated_per_round") != truncated_rounds:
        raise ValueError(f"{tag}: cached truncation counts differ from metrics.json")
    corrected_items = copy.deepcopy(items)
    corrected_items.update(arrays)
    corrected_items["maj"] = [pred == extract_answer(row["answer"]) for pred, row in zip(majority, test_rows)]
    corrected = copy.deepcopy(metrics)
    corrected["m2"].update(sampled)
    corrected["m2"]["truncated_per_round"] = truncated_rounds
    evidence = stored_evidence(stored_path, items, metrics, test_rows, mv, expected_n)
    corrected["m0"].update(evidence["m0"])
    corrected["m3"].update(evidence["m3"])
    separate_env_path = cell_dir / "env.json"
    separate_env = load_json(separate_env_path)
    corrected["rescoring"] = {
        "version": RESCORE_VERSION, "script_sha256": sha256_path(__file__),
        "original_metrics_sha256": sha256_path(original_metrics_path),
        "original_items_sha256": sha256_path(original_items_path),
        "separate_env_sha256": sha256_path(separate_env_path),
        "separate_env_matches_metrics": separate_env == metrics.get("env"),
        "sample_sha256": sample_hashes, "scorer_versions": versions,
        "counts": scored["counts"], "sample_alignment": "positional; cached samples contain no item ids",
        "per_round_gpu": "unavailable in cached files",
    }
    return corrected, corrected_items, separate_env


def rescore_m4_cell(data, test_rows, mv, gsm8k_sha, expected_n=N_ITEMS, versions=None):
    versions = scorer_versions() if versions is None else versions
    cell_dir = Path(data) / "base_8shot"
    original_metrics_path = cell_dir / "metrics.json"
    original_items_path = cell_dir / "m4_items.jsonl.gz"
    metrics = load_json(original_metrics_path)
    check_env(metrics.get("env", {}), gsm8k_sha)
    samples = load_jsonl(original_items_path, gzip.open)
    if len(samples) != expected_n or [row["id"] for row in samples] != [row["id"] for row in test_rows]:
        raise ValueError("M4 item ids or row count differ")
    strict, lenient, extractable = [], [], []
    for sample, row in zip(samples, test_rows):
        gold = extract_answer(row["answer"])
        parsed = M.cot_strict(sample["text"])
        strict_ok = parsed == gold
        strict.append(strict_ok)
        lenient.append(strict_ok or M.lenient_correct(sample["text"], gold, mv))
        extractable.append(parsed is not None)
    truncated = sum(bool(row["truncated"]) for row in samples)
    if metrics["m4"].get("truncated") != truncated:
        raise ValueError("M4 cached truncation count differs from metrics.json")
    corrected = copy.deepcopy(metrics)
    corrected["m4"].update({
        "n": expected_n, "strict": sum(strict), "lenient": sum(lenient),
        "extractable": sum(extractable), "truncated": truncated,
        "mean_gen_tokens": sum(row["gen_tokens"] for row in samples) / expected_n,
    })
    corrected["rescoring"] = {
        "version": RESCORE_VERSION, "script_sha256": sha256_path(__file__),
        "original_metrics_sha256": sha256_path(original_metrics_path),
        "original_items_sha256": sha256_path(original_items_path),
        "scorer_versions": versions,
        "generation_deviations": ["cached generation used the extra stop '\\nQ:'; rescoring cannot undo that deviation"],
        "protocol_status": "DEVIATION_DISCLOSED_NOT_FROZEN_COMPLIANT",
    }
    separate_env = load_json(cell_dir / "env.json")
    return corrected, None, separate_env


def write_cell(root, tag, metrics, items, separate_env):
    destination = Path(root) / tag
    destination.mkdir()
    atomic_write(destination / "metrics.json", json_bytes(metrics))
    atomic_write(destination / "env.json", json_bytes(separate_env))
    if items is not None:
        atomic_write(destination / "items_exp13.json.gz", gzip_json_bytes(items))
    atomic_write(destination / "DONE", b"rescore_v1\n")


def run_analyzer(analyzer, data, analysis_out):
    analysis_out = Path(analysis_out)
    analysis_out.parent.mkdir(parents=True, exist_ok=True)
    if analysis_out.exists():
        raise FileExistsError(f"refusing to overwrite {analysis_out}")
    fd, tmp = tempfile.mkstemp(prefix="." + analysis_out.name + ".", dir=analysis_out.parent)
    os.close(fd)
    try:
        subprocess.run([sys.executable, str(analyzer), "--data", str(data), "--out", tmp], check=True)
        os.replace(tmp, analysis_out)
    except Exception:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def rescore_all(data, cells, gsm8k, out, analyzer=None, analysis_out=None, expected_n=N_ITEMS,
                expected_cells=53, expected_gsm8k_sha=GSM8K_SHA, versions=None, mv=None):
    versions = scorer_versions() if versions is None else versions
    validate_versions(versions)
    manifest = read_manifest(cells, expected_cells)
    test_rows = read_test_rows(gsm8k, expected_n)
    gsm8k_sha = sha256_path(gsm8k)
    if expected_gsm8k_sha is not None and gsm8k_sha != expected_gsm8k_sha:
        raise ValueError(f"GSM8K sha256 {gsm8k_sha} != frozen {expected_gsm8k_sha}")
    data, out = Path(data), Path(out)
    actual_tags = {path.name for path in data.iterdir() if path.is_dir() and (path / "metrics.json").exists()}
    expected_tags = {row["tag"] for row in manifest}
    if actual_tags != expected_tags:
        raise ValueError(f"data/manifest tags differ: missing {sorted(expected_tags - actual_tags)}, extra {sorted(actual_tags - expected_tags)}")
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".rescore-exp13-", dir=out.parent))
    mv = math_verify_fn() if mv is None else mv
    try:
        for row in manifest:
            if row["tag"] == "base_8shot":
                metrics, items, env = rescore_m4_cell(data, test_rows, mv, gsm8k_sha, expected_n, versions)
            else:
                metrics, items, env = rescore_full_cell(data, row["tag"], row["stored"], test_rows, mv, gsm8k_sha, expected_n, versions)
            write_cell(temporary, row["tag"], metrics, items, env)
        os.replace(temporary, out)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    if analyzer is not None:
        if analysis_out is None:
            raise ValueError("--analysis-out is required with --analyzer")
        run_analyzer(analyzer, out, analysis_out)
    return {"cells": len(manifest), "out": str(out), "analysis_out": str(analysis_out) if analysis_out else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--cells", required=True)
    parser.add_argument("--gsm8k", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--analyzer")
    parser.add_argument("--analysis-out")
    args = parser.parse_args()
    if bool(args.analyzer) != bool(args.analysis_out):
        parser.error("--analyzer and --analysis-out must be supplied together")
    print(json.dumps(rescore_all(args.data, args.cells, args.gsm8k, args.out, args.analyzer, args.analysis_out), indent=1))


if __name__ == "__main__":
    main()
