import hashlib
import json

import numpy as np
import pytest

import analyze as a
import extract as e


def test_matrix():
    plan = dict(e.pairs())
    assert len(plan) == 5
    assert len({cell for contrast in plan.values() for pair in contrast for cell in pair}) == 42
    assert plan[e.ORDER][2][0] == "exp04_stage_sorted_s1103"
    assert plan[e.ORDER][3][1] == "exp08_interleaved_s1104"


@pytest.mark.parametrize("symbol,delta,p", [("0", 0, 1), ("+", 1, 2/64), ("-", -1, 2/64)])
def test_constant(symbol, delta, p):
    r = a.estimate({symbol * 6: e.N}, [e.N * delta] * 6, 0, 50)
    assert r["crossed99"] == r["paired_t95"] == [100 * delta] * 2
    assert r["sign_flip_p"] == p


def test_matches_literal_resampling():
    hist = {"+--++-": 700, "0-----": 19, "------": 600}
    rows = np.array([[-1]*6]*600 + [[0]+[-1]*5]*19 + [[1,-1,-1,1,1,-1]]*700)
    expected = rows.sum(axis=0)
    rng = np.random.Generator(np.random.PCG64(20261232))
    samples = []
    for _ in range(75):
        seeds = rng.integers(0, 6, size=6)
        freq = rng.multinomial(e.N, np.array([600, 19, 700])/e.N)
        items = np.repeat([0, 600, 619], freq)
        samples.append(rows[items][:, seeds].mean() * 100)
    stats = a.estimate(hist, expected, 2, 75)
    np.testing.assert_allclose(stats["crossed99"], np.quantile(samples, [.005, .995]))
    with pytest.raises(ValueError):
        a.estimate(hist, -expected, 2, 75)


@pytest.mark.parametrize("bad", [{"000000": 1318}, {"00000?": e.N}, {"------": -1}, {"++": e.N}])
def test_histogram_rejects_invalid_data(bad):
    with pytest.raises(ValueError):
        a.unpack(bad)


def test_item_checks(monkeypatch):
    monkeypatch.setattr(e, "N", 2)
    row = b'{"id":"a","correct":true,"gold":"42"}\n'
    data = row + row.replace(b'"a"', b'"b"')
    pin = [hashlib.sha256(data).hexdigest(), 2]
    assert len(e.read_scores(data, pin, "arm")) == 2
    with pytest.raises(ValueError, match="hash"):
        e.read_scores(data + b" ", pin, "arm")
    with pytest.raises(ValueError, match="invalid"):
        e.read_scores(row*2, [hashlib.sha256(row*2).hexdigest(), 2], "arm")
