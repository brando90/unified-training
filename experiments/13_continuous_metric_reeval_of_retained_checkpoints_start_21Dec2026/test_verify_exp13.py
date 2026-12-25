import copy, gzip, json, pathlib, sys
import pytest

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import verify_exp13 as V

DATA = HERE / "collected" / "original" / "out"
ANALYSIS = HERE / "qa" / "original" / "analysis_exp13.json"
STALE = HERE / "qa" / "original" / "analysis_exp13_0931_stale.json"
CELLS = HERE / "cells13.tsv"
C1 = "C1_stage_sorted_minus_interleaved_pooled6"


def load(path):
    return json.loads(path.read_text())


def original_report(**kwargs):
    options = {"manifest": CELLS, "stale_analysis": load(STALE), "skip_item_bootstrap": True}
    options.update(kwargs)
    return V.verify(DATA, load(ANALYSIS), **options)


def test_original_aggregate_independent_verification():
    report = original_report()
    assert report["status"] == "PASS", report["failures"]
    assert report["denominator"] == {"total": 53, "full": 52, "parity_ok": 52}
    assert len(report["contrasts"]) == 14
    assert sum(value["exploratory"] for value in report["contrasts"].values()) == 2
    assert report["contrasts"][C1]["strict_mean"] == pytest.approx(10.121304018195604)
    assert report["contrasts"][C1]["verdict"] == "FAILS"
    assert set(report["duplicate_cell_differences"]) == {"gpu"}
    assert [row["tag"] for row in report["regeneration"] if row["flag_over_5"]] == [
        "exp04_interleaved_s1103", "exp08_interleaved_s1104"]
    assert report["wall"]["missing_wall_s"] == ["base_8shot"]
    assert sum(row["wall_s"] for row in report["wall"]["by_gpu"].values()) / 3600 == pytest.approx(37.9152, abs=0.0001)
    assert set(report["C1_token_correlations"]) == {"pearson", "spearman", "kendall_tau_b"}
    assert sum(row["same_gpu"] for row in report["sensitivity"] if row["contrast"] == C1) == 3


def test_original_aggregate_fails_corrected_provenance_gate():
    report = original_report(require_rescoring=True)
    assert report["status"] == "FAIL"
    assert any("rescoring provenance is missing" in failure for failure in report["failures"])


def test_tampered_analysis_is_detected():
    cells = V.load_cells(DATA)
    full = {tag: metrics for tag, metrics in cells.items() if "m3" in metrics}
    computed = V.contrast(full, C1, V.contrast_pairs()[C1])
    recorded = copy.deepcopy(load(ANALYSIS)["contrasts"][C1])
    recorded["metrics"]["strict_em"]["mean"] += 1
    failures = []
    V.compare_contrast(C1, computed, recorded, failures)
    assert any("strict_em: mean" in failure for failure in failures)


def test_statistics_relations_and_verdicts():
    mean, lo, hi = V.t_ci([1, 2, 3])
    assert mean == 2 and lo < 2 < hi
    assert V.signflip_p([1] * 6) == 2 / 64
    assert V.classify(0.1, 0.5) == "+"
    assert V.classify(-1, 1) == "0"
    assert V.relation("+", "+") == "survives"
    assert V.relation("+", "0") == "attenuated"
    assert V.relation("+", "-") == "reverses"
    assert V.relation("0", "+") == "new"
    relations = {key: "survives" for key in V.REQUIRED}
    assert V.verdict("+", relations) == "SURVIVES"
    relations["nll_tok"] = "reverses"
    assert V.verdict("+", relations) == "FAILS"


def test_bootstrap_and_correlation_identities():
    assert V.bootstrap_values([1.0] * 10, 200) == (1.0, 1.0, 1.0)
    x, y = [1, 2, 3], [2, 4, 6]
    assert V.pearson(x, y) == pytest.approx(1)
    assert V.pearson(V.ranks(x), V.ranks(y)) == pytest.approx(1)
    assert V.kendall_tau_b(x, y) == pytest.approx(1)


def test_item_bootstrap_loader_and_constant_differences(tmp_path):
    pairs = V.contrast_pairs()[C1]
    for a, b in pairs:
        for tag, value in ((a, 1.0), (b, 0.0)):
            directory = tmp_path / tag
            directory.mkdir(parents=True)
            items = {"ids": ["a", "b"], "strict": [value, value], "rate": [value, value],
                     "lenient": [value, value], "nll_tok": [value / 2, value / 2]}
            with gzip.open(directory / "items_exp13.json.gz", "wt") as f:
                json.dump(items, f)
    result = V.item_bootstrap(tmp_path, pairs, 200)
    assert result["strict_em"]["mean"] == pytest.approx(100.0)
    assert result["strict_em"]["lo"] == pytest.approx(100.0)
    assert result["strict_em"]["hi"] == pytest.approx(100.0)
    assert result["strict_em"]["class"] == "+" and result["strict_em"]["n_items"] == 2
    assert result["nll_tok"]["mean"] == pytest.approx(-0.5)
    assert result["nll_tok"]["class"] == "-"


def test_separate_env_sha_checks_original_bytes_and_semantic_equality(tmp_path):
    orig = tmp_path / "orig" / "cell"
    corr = tmp_path / "corr" / "cell"
    orig.mkdir(parents=True)
    corr.mkdir(parents=True)
    env_dict = {"b": 2, "a": 1}
    (orig / "env.json").write_text(json.dumps(env_dict, indent=4) + "\n")
    (corr / "env.json").write_text(json.dumps(env_dict, sort_keys=True))
    orig_sha = V.R.sha256_path(orig / "env.json")
    assert orig_sha != V.R.sha256_path(corr / "env.json")
    orig_sep = (tmp_path / "orig") / "cell" / "env.json"
    assert V.R.sha256_path(orig_sep) == orig_sha
    assert V.R.load_json(corr / "env.json") == V.R.load_json(orig_sep)
