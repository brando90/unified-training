"""Exp 12 analysis, written before any Exp 12 result existed (PREREG.md decision rules H12-1, H12-2, H12-3).
Usage: python3 analyze_exp12.py [<runs12_dir>]   where <runs12_dir>/jr1h200_s<seed>/ holds CELL_DONE, receipt.json, env.json and
eval/full_100/summary.json (default: collected/runs12 beside this file). CPU only.

Inputs (all sha256-pinned or committed):
  S200 = the six Exp 10 sequential_lr5e-6 cells on H200 (collected/runs10/seq5e6_s*, six summaries concatenated in seed order, SEQ_PIN);
  J100 = the six Exp 03 jr1 cells on H100 (collect/cell_summaries_final.json, REF_SHA);
  J200 = the six new Exp 12 jr1 cells on H200.
Contrasts (GSM8K primary, paired by seed, 95% Student-t interval, exact two-sided sign-flip p):
  D = J200 - S200 (primary, same hardware, H12-1);  delta = J200 - J100 (drift, H12-2);  C = J100 - S200 (Exp 10 cross-hardware contrast).
  Identity C = D - delta is asserted per seed, and mean(C) is cross-checked against the committed Exp 10 H10_A1 mean.
Every planned cell is listed, missing ones too. A cell that is missing, unfinished, off-stack (not skampere2 H200, wrong code commit or
config hash, not complete) or evaluated on a partial benchmark makes the run INCOMPLETE: no verdict is printed and analysis_output.json is
never written. The verdict is computed with the exact rules of the PREREG (functions primary_verdict and drift_label)."""
import hashlib, itertools, json, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
E10 = os.path.join(ROOT, "experiments", "10_lr_matched_controls_snap_start_13Dec2026")
REF = os.path.join(ROOT, "experiments", "03_qwen_joint_reasoning_retention", "collect", "cell_summaries_final.json")
REF_SHA = "b3d66983ecf3409a18677b9cb36c072c6e90c919d0a029de80b7d7dd81525816"
SEQ_DIR = os.path.join(E10, "collected", "runs10")
SEQ_PIN = "17498478f366551d82ac16b3e27c2ab8d9ad8b9a8b050437d03302badfa493c0"   # seq5e6_s1101..s1106 eval/full_100/summary.json, concatenated
EXP10_JSON = os.path.join(E10, "analysis_output.json")
DEFAULT_RUNS = os.path.join(HERE, "collected", "runs12")
DEFAULT_OUT = os.path.join(HERE, "analysis_output.json")
CFG_SHA = "00a61b20bf7dfb5659902f6b8033030c346233aedeeae4136da8549412298b05"      # Exp 03 protocol_v1/jr1.json
CODE_COMMIT = "7556ea4e3857d279fd0ae9854dafe17faa20deed"
SEEDS = list(range(1101, 1107))
T975 = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582}   # two-sided 95%, df = n - 1
T95 = {1: 6.313752, 2: 2.919986, 3: 2.353363, 4: 2.131847, 5: 2.015048}     # one-sided 5% (90% two-sided interval), df = n - 1
B = ["gsm8k", "math500", "mmlu", "arc_easy"]
DRIFT_PP = 2.0


def ci(x, table=T975):
    n = len(x); m = st.mean(x)
    if n < 2: return m, float("nan"), float("nan")
    h = table[n - 1] * st.stdev(x) / n ** 0.5; return m, m - h, m + h


def signflip(d):
    o = abs(sum(d)); return sum(abs(sum(s * x for s, x in zip(sg, d))) >= o - 1e-12
                               for sg in itertools.product([1, -1], repeat=len(d))) / 2 ** len(d)


def contrast(d):
    m, lo, hi = ci(d); m90, lo90, hi90 = ci(d, T95)
    return {"mean": m, "lo": lo, "hi": hi, "lo90": lo90, "hi90": hi90, "p": signflip(d), "n": len(d), "positive": sum(x > 0 for x in d)}


def primary_verdict(d):
    """PREREG H12-1 on the six paired same-hardware differences D (GSM8K, percentage points)."""
    c = contrast(d)
    if c["lo"] > 0 and c["p"] <= 0.05: return "SAME-HARDWARE CONFIRMED"
    if c["mean"] > 0 and c["positive"] >= 4: return "DIRECTION ONLY"
    return "NOT SUPPORTED (REVERSED)" if c["hi"] < 0 else "NOT SUPPORTED"


def drift_label(delta):
    """PREREG H12-2: DRIFT PRESENT if |mean| > 2.0 pp else WITHIN 2.0 PP; plus EQUIVALENT WITHIN ±2.0 PP if the 90% interval lies inside."""
    c = contrast(delta)
    lab = "DRIFT PRESENT" if abs(c["mean"]) > DRIFT_PP else "WITHIN 2.0 PP"
    return lab + ("; EQUIVALENT WITHIN ±2.0 PP" if (c["lo90"] > -DRIFT_PP and c["hi90"] < DRIFT_PP) else "")


def fmt(c, unit="pp"):
    return f"{c['mean']:+.2f} {unit} [{c['lo']:+.2f}, {c['hi']:+.2f}], exact sign-flip p={c['p']:.5f}, {c['positive']}/{c['n']} seeds positive"


def cell_dir(runs, seed): return os.path.join(runs, f"jr1h200_s{seed}")


def check_cell(runs, seed):
    """Return (summary_dict or None, receipt, env, problems). A cell is usable only if problems == []."""
    d = cell_dir(runs, seed); p = os.path.join(d, "eval", "full_100", "summary.json")
    if not os.path.isdir(d): return None, None, None, ["not started"]
    if not os.path.exists(os.path.join(d, "CELL_DONE")) or not os.path.exists(p): return None, None, None, ["unfinished (no CELL_DONE or no summary.json)"]
    j = json.load(open(p)); r = json.load(open(os.path.join(d, "receipt.json"))); e = json.load(open(os.path.join(d, "env.json")))
    bad = []
    if r.get("status") != "complete": bad.append(f"receipt status {r.get('status')!r}")
    if r.get("method") != "jr1" or r.get("seed") != seed: bad.append("receipt method/seed mismatch")
    if r.get("config_sha256") != CFG_SHA: bad.append("config hash differs from Exp 03 jr1.json")
    if (r.get("versions") or {}).get("repo_head") != CODE_COMMIT: bad.append("code commit differs from 7556ea4")
    if e.get("code_commit") != CODE_COMMIT: bad.append("env.json code commit differs")
    if "skampere2" not in str(e.get("host")): bad.append(f"host {e.get('host')!r} is not skampere2")
    if "H200" not in json.dumps(e.get("gpu")) and "H200" not in str(j.get("device")): bad.append("GPU is not an H200")
    if "H200" not in str(j.get("device")): bad.append(f"evaluation device {j.get('device')!r} is not an H200")
    if not j.get("complete", False) or not all(j[b].get("complete", False) for b in B + ["wikitext"]): bad.append("evaluation incomplete")
    if j["gsm8k"].get("n") != 1319: bad.append(f"GSM8K n={j['gsm8k'].get('n')} (expected 1319)")
    return j, r, e, bad


def main(runs=DEFAULT_RUNS, out_json=None):
    raw = open(REF, "rb").read(); assert hashlib.sha256(raw).hexdigest() == REF_SHA, "Exp 03 reference hash"
    e3 = json.loads(raw)["exp03"]
    seq_raw = b"".join(open(os.path.join(SEQ_DIR, f"seq5e6_s{s}", "eval", "full_100", "summary.json"), "rb").read() for s in SEEDS)
    assert hashlib.sha256(seq_raw).hexdigest() == SEQ_PIN, "Exp 10 seq5e6 summaries hash"
    S = {s: json.load(open(os.path.join(SEQ_DIR, f"seq5e6_s{s}", "eval", "full_100", "summary.json"))) for s in SEEDS}
    J100 = {s: e3[f"jr1_s{s}"]["full"] for s in SEEDS}
    print("== Denominator (all planned Exp 12 cells) ==")
    cells, problems = {}, False
    for s in SEEDS:
        j, r, e, bad = check_cell(runs, s)
        if bad: problems = True; print(f"  jr1h200_s{s}: " + ("MISSING" if j is None else "INVALID") + " - " + "; ".join(bad))
        else:
            cells[s] = (j, r, e); print(f"  jr1h200_s{s}: DONE gsm8k={j['gsm8k']['acc'] * 100:.2f} ({j['gsm8k']['correct']}/{j['gsm8k']['n']}), "
                                        f"train wall {r['wall_s'] / 3600:.2f} h, eval wall {j['wall_s'] / 3600:.2f} h, resumes={r.get('resumes')}, {j.get('device')}")
    if problems or len(cells) != len(SEEDS):
        print(f"== INCOMPLETE: {len(cells)}/{len(SEEDS)} cells usable; no verdict, nothing written (PREREG: no verdict on a partial run) ==")
        return {"complete": False, "usable": sorted(cells)}
    acc = lambda x, b: x[b]["acc"] * 100
    nll = lambda x: x["wikitext"]["nll_per_token"]
    out = {"complete": True, "seeds": SEEDS, "pins": {"ref_sha": REF_SHA, "seq5e6_summaries_sha256": SEQ_PIN}, "cells": {}, "per_seed": {}}
    out["pins"]["jr1h200_summaries_sha256"] = hashlib.sha256(b"".join(open(os.path.join(cell_dir(runs, s), "eval", "full_100", "summary.json"), "rb").read() for s in SEEDS)).hexdigest()
    for s, (j, r, e) in cells.items():
        out["cells"][f"jr1h200_s{s}"] = {"train_wall_s": r["wall_s"], "eval_wall_s": j["wall_s"], "resumes": r.get("resumes"), "peak_memory_bytes": r.get("peak_memory_bytes"),
                                          "host": e.get("host"), "device": j.get("device"), "timestamp": e.get("timestamp")}
    # ---- primary and drift on GSM8K ----
    metrics = {}
    for b in B:
        J2 = [acc(cells[s][0], b) for s in SEEDS]; S2 = [acc(S[s], b) for s in SEEDS]; J1 = [acc(J100[s], b) for s in SEEDS]
        metrics[b] = {"J200": J2, "S200": S2, "J100": J1, "D": [a - c for a, c in zip(J2, S2)], "delta": [a - c for a, c in zip(J2, J1)], "C": [a - c for a, c in zip(J1, S2)]}
    J2 = [nll(cells[s][0]) for s in SEEDS]; S2 = [nll(S[s]) for s in SEEDS]; J1 = [nll(J100[s]) for s in SEEDS]
    metrics["wikitext_nll"] = {"J200": J2, "S200": S2, "J100": J1, "D": [a - c for a, c in zip(J2, S2)], "delta": [a - c for a, c in zip(J2, J1)], "C": [a - c for a, c in zip(J1, S2)]}
    g = metrics["gsm8k"]
    for i in range(len(SEEDS)):   # exact identity C = D - delta, seed by seed
        assert abs(g["C"][i] - (g["D"][i] - g["delta"][i])) < 1e-9, f"identity C = D - delta fails at seed {SEEDS[i]}"
    if os.path.exists(EXP10_JSON):
        e10 = json.load(open(EXP10_JSON))["H10_A1"]["mean"]
        assert abs(st.mean(g["C"]) - e10) < 1e-6, f"mean C {st.mean(g['C'])} differs from the committed Exp 10 H10_A1 mean {e10}"
    print("== GSM8K per seed (%, full evaluation at ckpt_100) ==")
    print("  seed   J200(H200 jr1)  S200(H200 seq)  J100(H100 jr1)     D=J200-S200   delta=J200-J100   C=J100-S200")
    for i, s in enumerate(SEEDS):
        print(f"  {s}   {g['J200'][i]:13.2f}  {g['S200'][i]:14.2f}  {g['J100'][i]:14.2f}   {g['D'][i]:+11.2f}   {g['delta'][i]:+15.2f}   {g['C'][i]:+11.2f}")
    print(f"  mean   {st.mean(g['J200']):13.2f}  {st.mean(g['S200']):14.2f}  {st.mean(g['J100']):14.2f}   {st.mean(g['D']):+11.2f}   {st.mean(g['delta']):+15.2f}   {st.mean(g['C']):+11.2f}")
    print(f"== Identity C = D - delta holds per seed (|error| < 1e-9); mean C = {st.mean(g['C']):+.4f} equals the committed Exp 10 H10_A1 mean ==")
    cD, cd, cC = contrast(g["D"]), contrast(g["delta"]), contrast(g["C"])
    verdict, drift = primary_verdict(g["D"]), drift_label(g["delta"])
    print("== H12-1 (primary) same-hardware contrast D = jr1(H200) - sequential_lr5e-6(H200), GSM8K, n=6 ==")
    print("  " + fmt(cD)); print(f"  VERDICT: {verdict}")
    print("== H12-2 (secondary) drift delta = jr1(H200) - jr1(H100), GSM8K, n=6 ==")
    print("  " + fmt(cd, "pp") + f"; seeds negative {sum(x < 0 for x in g['delta'])}/6; 90% interval [{cd['lo90']:+.2f}, {cd['hi90']:+.2f}]")
    print(f"  LABEL: {drift} (Exp 10 one-seed anchors: -1.44 pp sequential, -2.88 pp replay)")
    print("== Reference: Exp 10 cross-hardware contrast C = jr1(H100) - sequential_lr5e-6(H200), GSM8K ==")
    print("  " + fmt(cC))
    print("== H12-3 (descriptive) secondary metrics: D = jr1(H200) - sequential_lr5e-6(H200); delta = jr1(H200) - jr1(H100); C = Exp 10 cross-hardware ==")
    sec = {}
    for b in B[1:] + ["wikitext_nll"]:
        u = "NLL" if b == "wikitext_nll" else "pp"; m = metrics[b]
        sec[b] = {k: contrast(m[k]) for k in ("D", "delta", "C")}
        print(f"  {b} (positive = jr1 {'worse' if b == 'wikitext_nll' else 'better'}):")
        for k, lab in (("D", "same-hardware D"), ("delta", "drift delta"), ("C", "cross-hardware C")):
            c = sec[b][k]; print(f"    {lab:17s} {c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] {u}, p={c['p']:.5f}, {c['positive']}/{c['n']} positive")
    out["metrics"] = metrics
    out["H12_1"] = {**cD, "verdict": verdict}
    out["H12_2"] = {**cd, "label": drift, "seeds_negative": sum(x < 0 for x in g["delta"])}
    out["C_exp10_cross_hardware"] = cC
    out["H12_3"] = sec
    if out_json:
        json.dump(out, open(out_json, "w"), indent=1); print(f"== wrote {out_json} ==")
    return out


if __name__ == "__main__":
    runs = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RUNS
    res = main(runs, out_json=DEFAULT_OUT if os.path.isdir(runs) else None)
    sys.exit(0 if res.get("complete") else 3)
