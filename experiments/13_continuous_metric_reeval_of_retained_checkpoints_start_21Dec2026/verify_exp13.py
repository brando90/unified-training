#!/usr/bin/env python3
"""Independently verify Exp 13 cell evidence, contrasts, and analysis provenance."""
import argparse, gzip, itertools, json, math, random, statistics as st, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rescore_exp13 as R

SEEDS04, SEEDS08, SEEDS03 = [1101, 1102, 1103], [1104, 1105, 1106], [1101, 1102, 1103, 1104, 1105, 1106]
METHODS03 = ["jr1", "replay", "sequential", "aioli", "fixed_joint", "smooth_joint"]
REQUIRED = ["nll_tok", "pass_rate", "lenient", "acc_extractable"]
EXPLORATORY = {"C1a_exp04_only", "C1b_exp08_only"}
GETTERS = {
    "strict_em": lambda m: 100 * m["m3"]["strict_acc"],
    "nll_tok": lambda m: -m["m1"]["nll_tok_item_mean"],
    "nll_ans": lambda m: -m["m1"]["nll_ans_item_mean"],
    "pass_rate": lambda m: 100 * m["m2"]["mean_pass_rate"],
    "pass8": lambda m: 100 * m["m2"]["pass8"],
    "maj8": lambda m: 100 * m["m2"]["maj8"],
    "lenient": lambda m: 100 * m["m3"]["lenient_acc"],
    "extractable": lambda m: 100 * m["m3"]["extractable_frac"],
    "acc_extractable": lambda m: 100 * m["m3"]["acc_among_extractable"],
}
ITEM_KEYS = {"strict_em": ("strict", 100), "pass_rate": ("rate", 100), "lenient": ("lenient", 100), "nll_tok": ("nll_tok", -1)}
T975 = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582, 6: 2.446912, 7: 2.364624}


def t_ci(values):
    n = len(values)
    if n < 2:
        raise ValueError("t interval requires at least two pairs")
    mean = st.mean(values)
    half = T975[n - 1] * st.stdev(values) / n ** 0.5
    return mean, mean - half, mean + half


def signflip_p(values):
    observed = abs(sum(values))
    hits = 0
    signs = list(itertools.product([1, -1], repeat=len(values)))
    for sign in signs:
        hits += abs(sum(a * b for a, b in zip(sign, values))) >= observed - 1e-12
    return hits / len(signs)


def classify(lo, hi):
    return "+" if lo > 0 else "-" if hi < 0 else "0"


def relation(paper, metric):
    if metric == paper:
        return "survives"
    if paper == "0":
        return "new"
    if metric == "0":
        return "attenuated"
    return "reverses"


def verdict(paper, relations):
    required = [relations[key] for key in REQUIRED]
    if "reverses" in required or "survives" not in required:
        return "FAILS"
    return "SURVIVES" if all(value == "survives" for value in required) else "PARTIAL"


def contrast(cells, name, pairs):
    missing = sorted({tag for pair in pairs for tag in pair if tag not in cells})
    if missing:
        return {"name": name, "evaluable": False, "missing": missing, "parity_failed": []}
    result = {"name": name, "evaluable": True, "n": len(pairs), "pairs": [list(pair) for pair in pairs], "metrics": {}}
    for key, getter in GETTERS.items():
        differences = [getter(cells[a]) - getter(cells[b]) for a, b in pairs]
        mean, lo, hi = t_ci(differences)
        result["metrics"][key] = {"diffs": differences, "mean": mean, "lo": lo, "hi": hi,
                                  "p_signflip": signflip_p(differences), "class": classify(lo, hi),
                                  "n_positive": sum(value > 0 for value in differences)}
    paper = result["metrics"]["strict_em"]["class"]
    result["paper_class"] = paper
    result["relation"] = {key: relation(paper, value["class"]) for key, value in result["metrics"].items()}
    result["verdict"] = verdict(paper, result["relation"])
    strict = result["metrics"]["strict_em"]["mean"]
    if paper in ("+", "-") and abs(strict) > 1e-12:
        lenient_ratio = result["metrics"]["lenient"]["mean"] / strict
        extractable_ratio = result["metrics"]["acc_extractable"]["mean"] / strict
        result["format"] = {"lenient_over_strict": lenient_ratio, "acc_extractable_over_strict": extractable_ratio,
                            "format_driven": bool(lenient_ratio < 0.5 or extractable_ratio < 0.5)}
    return result


def contrast_pairs():
    c1 = [(f"exp04_stage_sorted_s{s}", f"exp04_interleaved_s{s}") for s in SEEDS04]
    c1 += [(f"exp08_stage_sorted_s{s}", f"exp08_interleaved_s{s}") for s in SEEDS08]
    pairs = {
        "C1_stage_sorted_minus_interleaved_pooled6": c1,
        "C1a_exp04_only": c1[:3], "C1b_exp08_only": c1[3:],
        "C2_stage_sorted_minus_joint_prefix_rl_tail": [(f"exp08_stage_sorted_s{s}", f"exp08_joint_prefix_rl_tail_s{s}") for s in SEEDS08],
    }
    for name, a, b in [("C3", "jr1", "sequential"), ("C4", "jr1", "replay"), ("C5", "aioli", "replay"), ("C6", "replay", "sequential")]:
        pairs[f"{name}_{a}_minus_{b}"] = [(f"exp03_{a}_s{s}", f"exp03_{b}_s{s}") for s in SEEDS03]
    for method in METHODS03:
        pairs[f"C7_{method}_minus_base"] = [(f"exp03_{method}_s{s}", "exp03_base") for s in SEEDS03]
    return pairs


def close(a, b, tolerance=1e-9):
    return a is not None and b is not None and abs(a - b) <= tolerance


def compare_contrast(name, computed, recorded, failures):
    if computed["evaluable"] != recorded.get("evaluable"):
        failures.append(f"{name}: evaluable {recorded.get('evaluable')} != computed {computed['evaluable']}")
        return
    if not computed["evaluable"]:
        for key in ("missing", "parity_failed"):
            if sorted(computed.get(key, [])) != sorted(recorded.get(key, [])):
                failures.append(f"{name}: {key} differs")
        return
    if computed["n"] != recorded.get("n") or computed["pairs"] != recorded.get("pairs"):
        failures.append(f"{name}: pairs or n differs")
    for key in ("paper_class", "verdict"):
        if computed[key] != recorded.get(key):
            failures.append(f"{name}: {key} {recorded.get(key)} != computed {computed[key]}")
    if set(computed["metrics"]) != set(recorded.get("metrics", {})):
        failures.append(f"{name}: metric keys differ")
    if ("format" in computed) != ("format" in recorded):
        failures.append(f"{name}: format-report presence differs")
    for key, metric in computed["metrics"].items():
        other = recorded.get("metrics", {}).get(key, {})
        for field in ("mean", "lo", "hi", "p_signflip"):
            if not close(metric[field], other.get(field)):
                failures.append(f"{name}/{key}: {field} {other.get(field)} != computed {metric[field]}")
        for field in ("class", "n_positive"):
            if metric[field] != other.get(field):
                failures.append(f"{name}/{key}: {field} differs")
        if len(metric["diffs"]) != len(other.get("diffs", [])) or any(not close(a, b) for a, b in zip(metric["diffs"], other.get("diffs", []))):
            failures.append(f"{name}/{key}: per-seed differences differ")
        if computed["relation"][key] != recorded.get("relation", {}).get(key):
            failures.append(f"{name}/{key}: relation differs")
    if "format" in computed:
        for key, value in computed["format"].items():
            other = recorded.get("format", {}).get(key)
            if isinstance(value, bool):
                if value != other:
                    failures.append(f"{name}/format: {key} differs")
            elif not close(value, other):
                failures.append(f"{name}/format: {key} differs")


def pearson(x, y):
    mx, my = st.mean(x), st.mean(y)
    sx = sum((value - mx) ** 2 for value in x) ** 0.5
    sy = sum((value - my) ** 2 for value in y) ** 0.5
    if not sx or not sy:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        rank = (i + j - 1) / 2 + 1
        for k in range(i, j):
            result[order[k]] = rank
        i = j
    return result


def kendall_tau_b(x, y):
    concordant = discordant = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            product = (x[i] - x[j]) * (y[i] - y[j])
            concordant += product > 0
            discordant += product < 0
    n0 = len(x) * (len(x) - 1) / 2
    n1 = sum(count * (count - 1) / 2 for count in Counter(x).values())
    n2 = sum(count * (count - 1) / 2 for count in Counter(y).values())
    denominator = ((n0 - n1) * (n0 - n2)) ** 0.5
    return (concordant - discordant) / denominator if denominator else None


def bootstrap_values(differences, draws):
    n = len(differences)
    rng = random.Random(13)
    means = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return st.mean(differences), means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def item_bootstrap(data, pairs, draws):
    loaded = {tag: R.load_json(Path(data) / tag / "items_exp13.json.gz", gzip.open) for pair in pairs for tag in pair}
    ids = loaded[pairs[0][0]]["ids"]
    for tag, items in loaded.items():
        if items["ids"] != ids:
            raise ValueError(f"item ids differ for {tag}")
        for field, _ in ITEM_KEYS.values():
            if len(items[field]) != len(ids):
                raise ValueError(f"item array {field} has wrong length for {tag}")
    result = {}
    for key, (field, scale) in ITEM_KEYS.items():
        differences = [0.0] * len(ids)
        for a, b in pairs:
            for i in range(len(ids)):
                differences[i] += scale * (float(loaded[a][field][i]) - float(loaded[b][field][i])) / len(pairs)
        mean, lo, hi = bootstrap_values(differences, draws)
        result[key] = {"mean": mean, "lo": lo, "hi": hi, "class": classify(lo, hi), "n_items": len(ids)}
    return result


def load_cells(data):
    return {path.name: R.load_json(path / "metrics.json") for path in Path(data).iterdir()
            if path.is_dir() and (path / "metrics.json").exists()}


def validate_rescoring(tag, metrics, rescoring, original_data, failures, warnings):
    if not rescoring:
        failures.append(f"{tag}: corrected rescoring provenance is missing")
        return
    if rescoring.get("script_sha256") != R.sha256_path(R.__file__):
        failures.append(f"{tag}: rescorer hash differs")
    if rescoring.get("scorer_versions") != R.SCORER_VERSIONS:
        failures.append(f"{tag}: rescorer scorer versions differ")
    if rescoring.get("counts", {}).get("truncated") != sum(metrics["m2"]["truncated_per_round"]):
        failures.append(f"{tag}: rescored truncation count differs")
    if rescoring.get("per_round_gpu") != "unavailable in cached files":
        warnings.append(f"{tag}: unexpected per-round GPU provenance")
    if metrics.get("m0", {}).get("item_rescore_all") is not True:
        failures.append(f"{tag}: item-level parity did not pass")
    if metrics.get("m0", {}).get("cached_item_arrays_match_independent_rescore") is not True:
        failures.append(f"{tag}: cached item arrays did not match independent rescoring")
    if metrics.get("m3", {}).get("truncated") is None:
        failures.append(f"{tag}: stored truncation count is missing")
    if not original_data:
        return
    original_dir = Path(original_data) / tag
    original_path = original_dir / "metrics.json"
    original = R.load_json(original_path)
    if rescoring.get("original_metrics_sha256") != R.sha256_path(original_path):
        failures.append(f"{tag}: original metrics hash differs")
    original_items = original_dir / "items_exp13.json.gz"
    if not original_items.exists() or rescoring.get("original_items_sha256") != R.sha256_path(original_items):
        failures.append(f"{tag}: original item-array hash differs or is unavailable")
    sample_hashes = rescoring.get("sample_sha256", [])
    if len(sample_hashes) != R.N_ROUNDS:
        failures.append(f"{tag}: expected {R.N_ROUNDS} sample hashes")
    for index, want in enumerate(sample_hashes):
        sample = original_dir / f"samples_r{index}.jsonl.gz"
        if not sample.exists() or R.sha256_path(sample) != want:
            failures.append(f"{tag}: original sample hash differs or is unavailable for round {index}")
    for key in ("mean_pass_rate", "pass8", "mean_pass_rate_lenient", "pass8_lenient"):
        if metrics["m2"][key] > original["m2"][key] + 1e-12:
            failures.append(f"{tag}: corrected {key} increased after truncations were made wrong")


def validate_cell(tag, metrics, recorded_cell, require_rescoring, original_data, failures, warnings):
    try:
        R.check_env(metrics.get("env", {}), R.GSM8K_SHA)
    except ValueError as error:
        failures.append(f"{tag}: {error}")
    if metrics.get("m0", {}).get("rescore_matches") is not True:
        failures.append(f"{tag}: aggregate count parity is not true")
    if metrics.get("m3", {}).get("n") != R.N_ITEMS:
        failures.append(f"{tag}: M3 n is not {R.N_ITEMS}")
    for key, getter in GETTERS.items():
        try:
            value = getter(metrics)
            if value is None or not math.isfinite(value):
                failures.append(f"{tag}: {key} is undefined or non-finite")
            if recorded_cell and key in recorded_cell and not close(value, recorded_cell[key]):
                failures.append(f"{tag}: recorded cell {key} differs from metrics.json")
        except (KeyError, TypeError) as error:
            failures.append(f"{tag}: {key} cannot be computed: {error}")
    if require_rescoring:
        validate_rescoring(tag, metrics, metrics.get("rescoring"), original_data, failures, warnings)


def sensitivity(contrasts, cells):
    rows = []
    for name, result in contrasts.items():
        if not result["evaluable"]:
            continue
        for index, (a, b) in enumerate(result["pairs"]):
            rows.append({"contrast": name, "pair_index": index, "a": a, "b": b,
                         "gpu_a": cells[a]["env"]["gpu"], "gpu_b": cells[b]["env"]["gpu"],
                         "same_gpu": cells[a]["env"]["gpu"] == cells[b]["env"]["gpu"],
                         "differences": {key: result["metrics"][key]["diffs"][index] for key in REQUIRED + ["strict_em"]}})
    return rows


def regeneration_report(cells):
    rows = []
    for tag, metrics in sorted(cells.items()):
        m0 = metrics.get("m0", {})
        if "regen_correct" not in m0:
            continue
        difference = m0["regen_correct"] - m0["stored_summary_correct"]
        rows.append({"tag": tag, "gpu": metrics["env"]["gpu"], "stored": m0["stored_summary_correct"],
                     "regenerated": m0["regen_correct"], "difference": difference,
                     "flag_over_5": abs(difference) > 5,
                     "item_agreement": m0.get("regen_item_agreement"),
                     "text_identical": m0.get("regen_text_identical")})
    return rows


def wall_report(cells):
    by_gpu = defaultdict(lambda: {"cells": 0, "wall_s": 0.0})
    missing = []
    for tag, metrics in sorted(cells.items()):
        if "wall_s" not in metrics:
            missing.append(tag)
            continue
        gpu = metrics["env"]["gpu"]
        by_gpu[gpu]["cells"] += 1
        by_gpu[gpu]["wall_s"] += metrics["wall_s"]
    return {"by_gpu": dict(by_gpu), "missing_wall_s": missing}


def compare_recorded_analysis(analysis, computed, full, all_cells, failures):
    recorded = analysis.get("contrasts", {})
    if set(computed) != set(recorded):
        failures.append(f"contrast keys differ: missing {sorted(set(computed) - set(recorded))}, extra {sorted(set(recorded) - set(computed))}")
    for name, result in computed.items():
        if name in recorded:
            compare_contrast(name, result, recorded[name], failures)
    parity = sum(m["m0"]["rescore_matches"] is True for m in full.values())
    if analysis.get("n_cells_evaluated") != len(full) or analysis.get("n_parity_ok") != parity:
        failures.append("analysis cell or parity denominator differs")
    if "base_8shot" in all_cells and analysis.get("m4_base_8shot") != all_cells["base_8shot"].get("m4"):
        failures.append("recorded M4 differs from metrics.json")


def contrast_summaries(computed):
    summaries = {}
    for name, result in computed.items():
        if not result["evaluable"]:
            summaries[name] = {"evaluable": False, "exploratory": name in EXPLORATORY}
            continue
        strict = result["metrics"]["strict_em"]
        summaries[name] = {"evaluable": True, "exploratory": name in EXPLORATORY, "n": result["n"],
                           "verdict": result["verdict"], "strict_mean": strict["mean"],
                           "strict_lo": strict["lo"], "strict_hi": strict["hi"], "strict_p": strict["p_signflip"],
                           "nll_raw_mean": -result["metrics"]["nll_tok"]["mean"],
                           "required_relations": {key: result["relation"][key] for key in REQUIRED}}
    return summaries


def validate_m4(all_cells, require_rescoring, original_data, failures, warnings):
    if "base_8shot" not in all_cells:
        return
    metrics = all_cells["base_8shot"]
    if metrics.get("m4", {}).get("n") != R.N_ITEMS:
        failures.append("M4 n is not 1319")
    if metrics.get("m4", {}).get("strict", 0) > metrics.get("m4", {}).get("lenient", 0):
        failures.append("M4 strict count exceeds strict-or lenient count")
    if not require_rescoring:
        return
    rescoring = metrics.get("rescoring", {})
    if rescoring.get("script_sha256") != R.sha256_path(R.__file__):
        failures.append("M4 rescorer hash differs")
    if rescoring.get("scorer_versions") != R.SCORER_VERSIONS:
        failures.append("M4 scorer versions differ")
    if rescoring.get("protocol_status") != "DEVIATION_DISCLOSED_NOT_FROZEN_COMPLIANT":
        failures.append("M4 generation deviation is not disclosed")
    else:
        warnings.append("M4 cached generation used an extra stop and is not frozen-protocol compliant")
    if original_data:
        original_path = Path(original_data) / "base_8shot" / "metrics.json"
        if rescoring.get("original_metrics_sha256") != R.sha256_path(original_path):
            failures.append("M4 original metrics hash differs")


def add_c1_checks(data, analysis, computed, usable, report, skip_item_bootstrap, bootstrap_draws, failures):
    c1 = computed["C1_stage_sorted_minus_interleaved_pooled6"]
    if not c1["evaluable"]:
        return
    pairs = c1["pairs"]
    token_gaps = [usable[a]["m3"]["mean_gen_tokens_greedy"] - usable[b]["m3"]["mean_gen_tokens_greedy"] for a, b in pairs]
    strict_diffs = c1["metrics"]["strict_em"]["diffs"]
    correlations = {"pearson": pearson(strict_diffs, token_gaps),
                    "spearman": pearson(ranks(strict_diffs), ranks(token_gaps)),
                    "kendall_tau_b": kendall_tau_b(strict_diffs, token_gaps)}
    report["C1_token_correlations"] = correlations
    report["C1_token_gap_per_seed"] = token_gaps
    if not close(correlations["pearson"], analysis.get("C1_corr_strict_diff_vs_token_diff")):
        failures.append("C1 Pearson correlation differs")
    if skip_item_bootstrap:
        return
    try:
        bootstrap = item_bootstrap(data, pairs, bootstrap_draws)
        report["item_bootstrap_C1"] = bootstrap
        for key, values in bootstrap.items():
            other = analysis.get("item_bootstrap_C1", {}).get(key, {})
            for field in ("mean", "lo", "hi"):
                if not close(values[field], other.get(field)):
                    failures.append(f"C1 bootstrap {key}/{field} differs")
            if values["class"] != other.get("class") or values["n_items"] != other.get("n_items"):
                failures.append(f"C1 bootstrap {key} class or denominator differs")
    except (FileNotFoundError, ValueError) as error:
        failures.append(f"C1 item bootstrap could not be recomputed: {error}")


def add_duplicate_report(analysis, stale_analysis, report, warnings):
    if not stale_analysis:
        return
    tag = "exp03_smooth_joint_s1102"
    current_cell = analysis.get("cells", {}).get(tag, {})
    stale_cell = stale_analysis.get("cells", {}).get(tag, {})
    differences = {key: {"stale": stale_cell.get(key), "current": current_cell.get(key)}
                   for key in sorted(set(current_cell) | set(stale_cell)) if current_cell.get(key) != stale_cell.get(key)}
    report["duplicate_cell_differences"] = differences
    if set(differences) - {"gpu"}:
        warnings.append("duplicate cell has non-GPU aggregate differences")


def verify(data, analysis, manifest=None, require_rescoring=False, original_data=None,
           stale_analysis=None, skip_item_bootstrap=False, bootstrap_draws=10000):
    failures, warnings = [], []
    all_cells = load_cells(data)
    full = {tag: metrics for tag, metrics in all_cells.items() if "m3" in metrics}
    if len(all_cells) != 53 or len(full) != 52 or "base_8shot" not in all_cells:
        failures.append(f"denominator total/full/M4 = {len(all_cells)}/{len(full)}/{'base_8shot' in all_cells}; expected 53/52/True")
    if manifest:
        expected = {row["tag"] for row in R.read_manifest(manifest, 53)}
        if set(all_cells) != expected:
            failures.append("data tags differ from cells13.tsv")
    usable = {}
    for tag, metrics in full.items():
        validate_cell(tag, metrics, analysis.get("cells", {}).get(tag), require_rescoring, original_data, failures, warnings)
        separate = Path(data) / tag / "env.json"
        if separate.exists() and R.load_json(separate) != metrics.get("env"):
            warnings.append(f"{tag}: separate env.json differs from metrics.env")
        if require_rescoring and separate.exists() and metrics.get("rescoring"):
            orig_separate = (Path(original_data) / tag / "env.json") if original_data else separate
            if metrics["rescoring"].get("separate_env_sha256") != R.sha256_path(orig_separate):
                failures.append(f"{tag}: separate environment hash differs")
            elif orig_separate != separate and R.load_json(separate) != R.load_json(orig_separate):
                failures.append(f"{tag}: separate env.json content differs from original")
        usable[tag] = metrics
    computed = {name: contrast(usable, name, pairs) for name, pairs in contrast_pairs().items()}
    compare_recorded_analysis(analysis, computed, full, all_cells, failures)
    if require_rescoring:
        warnings.append("cached samples have positional alignment and no per-round GPU provenance")
    else:
        warnings.append("original mode: count parity checked; corrected M2, item parity, and stored truncation fields are not required")
    validate_m4(all_cells, require_rescoring, original_data, failures, warnings)
    report = {"status": "FAIL" if failures else "PASS", "failures": failures, "warnings": warnings,
              "denominator": {"total": len(all_cells), "full": len(full), "parity_ok": sum(m["m0"]["rescore_matches"] is True for m in full.values())},
              "contrasts": contrast_summaries(computed), "sensitivity": sensitivity(computed, usable),
              "regeneration": regeneration_report(usable), "wall": wall_report(all_cells)}
    add_c1_checks(data, analysis, computed, usable, report, skip_item_bootstrap, bootstrap_draws, failures)
    add_duplicate_report(analysis, stale_analysis, report, warnings)
    report["status"] = "FAIL" if failures else "PASS"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--cells")
    parser.add_argument("--original-data")
    parser.add_argument("--stale-analysis")
    parser.add_argument("--out")
    parser.add_argument("--require-rescoring", action="store_true")
    parser.add_argument("--skip-item-bootstrap", action="store_true")
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    args = parser.parse_args()
    stale = R.load_json(args.stale_analysis) if args.stale_analysis else None
    report = verify(args.data, R.load_json(args.analysis), args.cells, args.require_rescoring,
                    args.original_data, stale, args.skip_item_bootstrap, args.bootstrap_draws)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            raise FileExistsError(f"refusing to overwrite {out}")
        R.atomic_write(out, R.json_bytes(report))
    print(json.dumps({"status": report["status"], "denominator": report["denominator"],
                      "failures": report["failures"], "warnings": report["warnings"]}, indent=1))
    sys.exit(1 if report["failures"] else 0)


if __name__ == "__main__":
    main()
