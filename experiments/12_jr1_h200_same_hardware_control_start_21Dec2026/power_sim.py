"""Exp 12 sensitivity check, run before any Exp 12 cell started (PREREG.md, 'Sensitivity').
Monte Carlo: n = 6 paired seed differences drawn Normal(mu, sd); each draw is classified with the PREREG H12-1 rules.
SAME-HARDWARE CONFIRMED = lower bound of the 95% t interval > 0 and exact sign-flip p <= 0.05 (at n = 6 that needs all six
differences > 0, p = 2/64 = 0.03125); DIRECTION ONLY = not confirmed, mean > 0 and >= 4 of 6 positive; NOT SUPPORTED = rest.
Usage: python3 power_sim.py   (needs numpy; fixed seed 12121, 20000 draws per cell, deterministic)."""
import itertools, statistics as st
import numpy as np

T975, T95 = 2.570582, 2.015048   # Student t quantiles, df = 5
N_DRAWS = 20000


def tci(x):
    n = len(x); m = st.mean(x); h = T975 * st.stdev(x) / n ** 0.5
    return m, m - h, m + h


def signflip(d):
    o = abs(sum(d))
    return sum(abs(sum(s * x for s, x in zip(sg, d))) >= o - 1e-12 for sg in itertools.product([1, -1], repeat=len(d))) / 2 ** len(d)


def classify(x):
    m, lo, hi = tci(x); k = sum(v > 0 for v in x)
    if lo > 0 and k == 6 and signflip(x) <= 0.05:
        return "CONFIRMED"
    return "DIRECTION" if (m > 0 and k >= 4) else "NOT_SUPPORTED"


if __name__ == "__main__":
    rng = np.random.default_rng(12121)
    print(f"n=6 paired differences ~ Normal(mu, sd); {N_DRAWS} draws per row; probabilities of each PREREG H12-1 outcome")
    print(f"{'sd':>4} {'mu':>5} | {'CONFIRMED':>9} {'DIRECTION ONLY':>14} {'NOT SUPPORTED':>13}")
    for sd in (2.0, 3.1, 4.0):
        for mu in (0.0, 1.0, 2.0, 3.0, 3.71, 5.0):
            c = {"CONFIRMED": 0, "DIRECTION": 0, "NOT_SUPPORTED": 0}
            for _ in range(N_DRAWS):
                c[classify(list(rng.normal(mu, sd, 6)))] += 1
            print(f"{sd:4.1f} {mu:5.2f} | {c['CONFIRMED'] / N_DRAWS:9.3f} {c['DIRECTION'] / N_DRAWS:14.3f} {c['NOT_SUPPORTED'] / N_DRAWS:13.3f}")
    # approximate 80%-power minimum detectable mean difference of a two-sided 5% one-sample t test at n = 6
    t80 = 0.919544  # Student t quantile, df = 5, upper tail 0.20
    for sd in (2.0, 3.1, 4.0):
        print(f"approx MDE (80% power, t test, n=6) at sd={sd}: {(T975 + t80) * sd / 6 ** 0.5:.2f} pp")
