"""Exp 10 analysis, written before any Exp 10 result existed (PREREG.md decision rules H10-A1, H10-A2, H10-B1).
Usage: python3 analyze_exp10.py <runs10_dir>   where <runs10_dir>/<name>_s<seed>/eval/full_100/summary.json exist.
Reference cells: Exp 03/04 cell_summaries_final.json (sha256 pinned). Every planned cell is listed, missing ones too.
Amended 12-20-2026 after mega QA (decision rules and all numbers unchanged): the hardware-drift flag is tri-state (a missing
anchor no longer crashes); the H10-A1 verdict line states that under UNRELIABLE drift the verdict rests on direction only
(PREREG H10-A2), and the H10-B1 line carries the caveat; analysis_output.json is written only when all planned cells exist."""
import hashlib, itertools, json, os, statistics as st, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REF = os.path.join(ROOT, "experiments/03_qwen_joint_reasoning_retention/collect/cell_summaries_final.json")
REF_SHA = "b3d66983ecf3409a18677b9cb36c072c6e90c919d0a029de80b7d7dd81525816"
T975 = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582}
B = ["gsm8k", "math500", "mmlu", "arc_easy"]
PLAN = [("seq5e6", s) for s in range(1101, 1107)] + [("anchor_seq1e6", 1101), ("anchor_replay", 1101)] + \
       [("int1e6", s) for s in range(1101, 1104)]


def ci(x):
    n = len(x); m = st.mean(x)
    if n < 2: return m, float("nan"), float("nan")
    h = T975[n - 1] * st.stdev(x) / n ** 0.5; return m, m - h, m + h


def signflip(d):
    o = abs(sum(d)); return sum(abs(sum(s * x for s, x in zip(sg, d))) >= o - 1e-12
                               for sg in itertools.product([1, -1], repeat=len(d))) / 2 ** len(d)


def main(runs, out_json=None):
    raw = open(REF, "rb").read(); assert hashlib.sha256(raw).hexdigest() == REF_SHA, "reference hash"
    ref = json.loads(raw); e3, e4 = ref["exp03"], ref["exp04"]
    r3 = lambda m, s, b: e3[f"{m}_s{s}"]["full"][b]["acc"] * 100
    r4 = lambda o, s, b: e4[f"{o}_s{s}"]["full"][b]["acc"] * 100
    got = {}
    print("== Denominator (all planned cells) ==")
    for name, s in PLAN:
        p = os.path.join(runs, f"{name}_s{s}", "eval", "full_100", "summary.json")
        done = os.path.exists(os.path.join(runs, f"{name}_s{s}", "CELL_DONE"))
        if os.path.exists(p) and done:
            j = json.load(open(p)); got[(name, s)] = {b: j[b]["acc"] * 100 for b in B}
            print(f"  {name}_s{s}: DONE", {b: round(v, 2) for b, v in got[(name, s)].items()})
        else:
            print(f"  {name}_s{s}: MISSING ({'eval incomplete' if os.path.isdir(os.path.join(runs, f'{name}_s{s}')) else 'not started'})")
    out = {}
    print("== H10-A2 hardware/code drift (H200 - H100, seed 1101) ==")
    drift_flags, drift_missing = [], False   # tri-state: a missing anchor must not crash the analysis (QA 12-20-2026)
    for name, m in [("anchor_seq1e6", "sequential"), ("anchor_replay", "replay")]:
        if (name, 1101) in got:
            d = {b: got[(name, 1101)][b] - r3(m, 1101, b) for b in B}; out[f"drift_{m}"] = d
            drift_flags.append(abs(d["gsm8k"]) <= 2.0)
            print(f"  {name}: " + "  ".join(f"{b} {v:+.2f}" for b, v in d.items()))
        else:
            drift_missing = True; print(f"  {name}: MISSING")
    # PREREG H10-A2: either |delta| > 2.0 pp flags cross-hardware contrasts UNRELIABLE (a present anchor decides that
    # even if the other is missing); both within 2.0 pp and none missing is RELIABLE; otherwise UNKNOWN.
    drift_ok = False if (False in drift_flags) else (None if drift_missing else True)
    print(f"  cross-hardware contrasts: {'RELIABLE' if drift_ok else ('UNRELIABLE' if drift_ok is False else 'UNKNOWN (anchor missing)')}")
    seeds = [s for s in range(1101, 1107) if ("seq5e6", s) in got]
    print(f"== H10-A1 (n={len(seeds)} seeds: {seeds}) Exp03 arm - sequential_lr5e-6 ==")
    for m in ["jr1", "aioli", "smooth_joint", "fixed_joint", "replay", "sequential"]:
        for b in B:
            if len(seeds) < 2: continue
            d = [r3(m, s, b) - got[("seq5e6", s)][b] for s in seeds]; mm, lo, hi = ci(d)
            tag = ""
            if m == "jr1" and b == "gsm8k":
                if drift_ok is False:
                    # PREREG H10-A2: with UNRELIABLE cross-hardware contrasts "the verdict then uses only the
                    # direction of H10-A1". The interval is printed but is not what decides the verdict.
                    basis = "direction only (H10-A2: cross-hardware UNRELIABLE; interval not interpreted)"
                    tag = "  -> " + ("DIRECTION POSITIVE" if mm > 0 else "DIRECTION NOT POSITIVE: ATTRIBUTED TO LR CONFOUND") + f" [{basis}]"
                else:
                    basis = "interval"
                    tag = "  -> " + ("SURVIVES LR matching" if lo > 0 else "ATTRIBUTED TO LR CONFOUND")
                if len(seeds) < 6: tag += f" (PROVISIONAL: n={len(seeds)}<6)"
                out["H10_A1"] = {"mean": mm, "lo": lo, "hi": hi, "p": signflip(d), "n": len(seeds), "verdict_basis": basis}
            print(f"  {m:12s} {b:8s} {mm:+.2f} [{lo:+.2f}, {hi:+.2f}] p={signflip(d):.4f} ({sum(x > 0 for x in d)}/{len(d)}){tag}")
    if seeds:
        print("  sequential_lr5e-6 means:", {b: round(st.mean(got[("seq5e6", s)][b] for s in seeds), 2) for b in B})
    bs = [s for s in range(1101, 1104) if ("int1e6", s) in got]
    print(f"== H10-B1 (n={len(bs)}) Exp04 arm - interleaved_lr1e-6 ==")
    for o in ["stage_sorted", "interleaved"]:
        for b in B:
            if len(bs) < 2: continue
            d = [r4(o, s, b) - got[("int1e6", s)][b] for s in bs]; mm, lo, hi = ci(d); tag = ""
            if o == "stage_sorted" and b == "gsm8k":
                tag = "  -> " + ("SURVIVES" if lo > 4 else ("LR-DEPENDENT" if lo <= 0 <= hi else "WEAKENED"))
                if drift_ok is False: tag += " [interval rule as pre-registered; cross-hardware contrast flagged UNRELIABLE by H10-A2]"
            print(f"  {o:12s} {b:8s} {mm:+.2f} [{lo:+.2f}, {hi:+.2f}]{tag}")
    payload = {"cells": {f"{k[0]}_s{k[1]}": v for k, v in got.items()}, **out}
    if out_json is None:
        # Default CLI run: never overwrite the committed output with an analysis of partial data.
        if len(got) == len(PLAN): out_json = os.path.join(os.path.dirname(__file__), "analysis_output.json")
        else: print(f"NOTE: partial data ({len(got)}/{len(PLAN)} planned cells); analysis_output.json not written")
    if out_json is not None:
        with open(out_json, "w") as fh: json.dump(payload, fh, indent=1)
    return payload


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "collected", "runs10"))
