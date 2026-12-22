"""Exp 13 pure metric functions (no torch). Parsers reuse jr1.common (the paper's strict parser); everything else is new."""
import json, re, statistics as st, itertools, random
from decimal import Decimal, InvalidOperation

NUMBER = re.compile(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:/\d+)?")


def norm_number(raw):
    raw = raw.replace(",", "")
    try:
        if "/" in raw:
            a, b = raw.split("/"); v = Decimal(a) / Decimal(b)
        else:
            v = Decimal(raw)
        return str(v.normalize()) if v.is_finite() else None
    except (InvalidOperation, ZeroDivisionError):
        return None


def strict_extract(text):  # identical to jr1.common.extract_answer (checked by test against it when importable)
    tail = text.rsplit("####", 1)[-1] if "####" in text else text
    f = NUMBER.findall(tail)
    return norm_number(f[-1]) if f else None


def has_marker_answer(text):
    """Extractable under the strict format contract: a '####' marker followed by a number."""
    return "####" in text and bool(NUMBER.findall(text.rsplit("####", 1)[-1]))


def last_number(text):
    f = NUMBER.findall(text)
    return norm_number(f[-1]) if f else None


def lenient_correct(text, gold, mv=None):
    """Lenient = last number anywhere in the completion equals gold, OR math-verify(parse(gold), parse(text))."""
    if last_number(text) == gold:
        return True
    if mv is not None:
        try:
            return bool(mv(gold, text))
        except Exception:
            return False
    return False


def cot_strict(text):  # M4 8-shot parser: 'The answer is N'
    m = re.findall(r"[Tt]he answer is\s*\$?(-?[0-9][0-9,]*\.?[0-9]*)", text)
    return norm_number(m[0].rstrip(".")) if m else None


def item_nll(logps, ans_mask):
    """logps: per-token log-probs of the reference continuation; ans_mask: bool per token (final-answer tokens)."""
    n = len(logps)
    tok = -sum(logps) / n
    a = [-lp for lp, m in zip(logps, ans_mask) if m]
    return {"nll_tok": tok, "nll_ans": (sum(a) if a else None), "n_tok": n, "n_ans": len(a)}


def answer_mask(offsets, text):
    """True for tokens overlapping the final number after the last '####' (chars [start, len))."""
    i = text.rfind("####")
    if i < 0:
        return [False] * len(offsets)
    start = i + 4
    while start < len(text) and text[start] == " ":
        start += 1
    return [e > start and s < len(text) for s, e in offsets]


def sample_metrics(correct_by_round, preds_by_round):
    """correct_by_round[r][i] bool; preds_by_round[r][i] strict answer or None. Returns per-item arrays and summary."""
    k, n = len(correct_by_round), len(correct_by_round[0])
    rate = [sum(correct_by_round[r][i] for r in range(k)) / k for i in range(n)]
    pass_k = [any(correct_by_round[r][i] for r in range(k)) for i in range(n)]
    maj = []
    for i in range(n):
        votes = {}
        for r in range(k):
            p = preds_by_round[r][i]
            if p is not None:
                votes.setdefault(p, [0, r])[0] += 1
        if not votes:
            maj.append(None); continue
        best = max(votes.items(), key=lambda kv: (kv[1][0], -kv[1][1]))[0]
        maj.append(best)
    return rate, pass_k, maj


def t975(df):
    from math import isfinite
    T = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582, 6: 2.446912, 7: 2.364624}
    return T[df]


def t_ci(xs):
    n = len(xs); m = st.mean(xs)
    h = t975(n - 1) * st.stdev(xs) / n ** 0.5
    return m, m - h, m + h


def signflip_p(d):
    obs = abs(sum(d)); hit = tot = 0
    for s in itertools.product([1, -1], repeat=len(d)):
        tot += 1; hit += abs(sum(a * b for a, b in zip(s, d))) >= obs - 1e-12
    return hit / tot


def classify(lo, hi, higher_is_paper_direction=True):
    """'+' interval excludes 0 above, '-' below, '0' includes 0."""
    return "+" if lo > 0 else "-" if hi < 0 else "0"


def item_bootstrap(diff_items, B=10000, seed=13):
    rng = random.Random(seed); n = len(diff_items); ms = []
    for _ in range(B):
        ms.append(sum(diff_items[rng.randrange(n)] for _ in range(n)) / n)
    ms.sort()
    return st.mean(diff_items), ms[int(0.025 * B)], ms[int(0.975 * B) - 1]
