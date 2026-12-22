"""Exp 13 inference-only evaluator (GSM8K test, n=1319, the paper's prompt). One checkpoint per call.
Usage: python eval_exp13.py --tag stage_sorted_s1104 --ckpt DIR --stored DIR/eval/full_100 --out OUT --regen-greedy 1
       python eval_exp13.py --tag base_8shot --ckpt MODEL --cot8 --out OUT
Needs PYTHONPATH=<repo>/experiments/03_qwen_joint_reasoning_retention/expt_v1 (jr1 package)."""
import argparse, gzip, hashlib, json, os, platform, re, sys, time
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_metrics as M

SEEDS = [9100 + r for r in range(8)]
TEMP, TOP_P, K = 0.7, 1.0, 8
MAX_NEW_GREEDY, MAX_NEW_SAMPLE, MAX_NEW_COT = 1024, 512, 256
GREEDY_BATCH, SAMPLE_BATCH, NLL_BATCH = 64, 220, 16
STOP = ["\nProblem:", "\nSolve the problem."]
COT_STOP = ["\n\nQ:", "\nQ:"]
COT8 = [("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?", "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6."),
 ("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?", "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5."),
 ("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?", "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39."),
 ("Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?", "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is 8."),
 ("Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?", "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. The answer is 9."),
 ("There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?", "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29. The answer is 29."),
 ("Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?", "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls. The answer is 33."),
 ("Olivia has $23. She bought five bagels for $3 each. How much money does she have left?", "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8. The answer is 8.")]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def log(m): print(f"[exp13 {time.strftime('%H:%M:%S')}] {m}", file=sys.stderr, flush=True)


def gen(model, tok, prompts, max_new, batch, sample, stop, seed=None):
    import torch
    eos, pad = tok.eos_token_id, tok.pad_token_id
    order = sorted(range(len(prompts)), key=lambda i: (-len(prompts[i]), i)); out = [None] * len(prompts)
    if seed is not None: torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]; w = max(len(prompts[i]) for i in idx)
        ids = torch.tensor([[pad] * (w - len(prompts[i])) + prompts[i] for i in idx], device="cuda")
        att = torch.tensor([[0] * (w - len(prompts[i])) + [1] * len(prompts[i]) for i in idx], device="cuda")
        kw = dict(do_sample=True, temperature=TEMP, top_p=TOP_P, top_k=0) if sample else dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_new, pad_token_id=pad, eos_token_id=eos, stop_strings=stop, tokenizer=tok, use_cache=True, **kw)
        for row, i in zip(g[:, w:].tolist(), idx):
            hit = eos in row; row = row[:row.index(eos) + 1] if hit else row
            text = tok.decode([t for t in row if t != eos], skip_special_tokens=True)
            cut = min((j for j in (text.find(x) for x in stop) if j >= 0), default=-1)
            if cut >= 0: out[i] = {"text": text[:cut], "gen_tokens": len(row), "truncated": False}
            else: out[i] = {"text": text, "gen_tokens": len(row), "truncated": (not hit) and len(row) >= max_new}
        log(f"gen {min(s + batch, len(order))}/{len(order)}")
    return out


def nll_pass(model, tok, rows, prompt_fn):
    import torch
    from jr1.data import strip_calculator
    res = [None] * len(rows)
    for s in range(0, len(rows), NLL_BATCH):
        chunk = list(range(s, min(s + NLL_BATCH, len(rows)))); seqs = []
        for i in chunk:
            ctx = prompt_fn(rows[i]["question"]); cont = " " + strip_calculator(rows[i]["answer"]).strip()
            nctx = len(tok.encode(ctx, add_special_tokens=False))
            enc = tok(ctx + cont, add_special_tokens=False, return_offsets_mapping=True)
            seqs.append((enc["input_ids"], enc["offset_mapping"], nctx, len(ctx), ctx + cont))
        w = max(len(x[0]) for x in seqs)
        ids = torch.tensor([x[0] + [tok.pad_token_id] * (w - len(x[0])) for x in seqs], device="cuda")
        att = torch.tensor([[1] * len(x[0]) + [0] * (w - len(x[0])) for x in seqs], device="cuda")
        with torch.no_grad():
            lp = torch.log_softmax(model(input_ids=ids, attention_mask=att).logits.float(), -1)
        for k, (i, (tids, offs, nctx, lctx, full)) in enumerate(zip(chunk, seqs)):
            pos = list(range(nctx, len(tids)))
            logps = [lp[k, p - 1, tids[p]].item() for p in pos]
            coffs = [(offs[p][0] - lctx, offs[p][1] - lctx) for p in pos]
            res[i] = M.item_nll(logps, M.answer_mask(coffs, full[lctx:]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--stored")
    ap.add_argument("--out", required=True); ap.add_argument("--regen-greedy", type=int, default=0); ap.add_argument("--cot8", action="store_true"); ap.add_argument("--limit", type=int, default=0, help="plumbing smoke test only")
    ap.add_argument("--data-root", default="/scratch/users/brando9/ut_jr1/data"); ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B")
    a = ap.parse_args(); t0 = time.time()
    import torch, transformers
    from jr1.common import extract_answer, exact_reward, prompt as gprompt
    from jr1.evaluate import load_hf
    out = Path(a.out) / a.tag; out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(f"{a.data_root}/eval/gsm8k_test.jsonl")]
    assert len(rows) == 1319
    if a.limit: rows = rows[:a.limit]
    N = len(rows)
    golds = [extract_answer(r["answer"]) for r in rows]
    try:
        from math_verify import parse, verify
        mv = lambda g, t: verify(parse(g), parse(t))
    except Exception: mv = None
    tokp = a.ckpt if Path(a.ckpt, "tokenizer_config.json").exists() else a.tokenizer
    model, tok = load_hf(a.ckpt, tokp, torch.device("cuda"))
    env = {"tag": a.tag, "ckpt": a.ckpt, "evaluator_sha256": sha(__file__), "metrics_sha256": sha(M.__file__.replace(".pyc", ".py")),
           "gsm8k_sha256": sha(f"{a.data_root}/eval/gsm8k_test.jsonl"), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "transformers": transformers.__version__, "python": platform.python_version(), "sample_seeds": SEEDS, "temperature": TEMP, "top_p": TOP_P,
           "math_verify": mv is not None, "model_sha256": sha(Path(a.ckpt) / "model.safetensors")}
    (out / "env.json").write_text(json.dumps(env, indent=1)); log(f"env {env['gpu']}")
    res = {"tag": a.tag, "env": env}; items = {}
    if a.cot8:  # M4: base, 8-shot chain of thought, greedy
        shots = "".join(f"Q: {q}\nA: {r}\n\n" for q, r in COT8)
        prompts = [tok.encode(shots + f"Q: {r['question']}\nA:", add_special_tokens=False) for r in rows]
        g = gen(model, tok, prompts, MAX_NEW_COT, 32, False, COT_STOP)
        st_ok = [M.cot_strict(x["text"]) == golds[i] for i, x in enumerate(g)]
        le_ok = [M.lenient_correct(x["text"], golds[i], mv) for i, x in enumerate(g)]
        res["m4"] = {"n": N, "strict": sum(st_ok), "lenient": sum(le_ok), "extractable": sum(M.cot_strict(x["text"]) is not None for x in g),
                     "truncated": sum(x["truncated"] for x in g), "mean_gen_tokens": sum(x["gen_tokens"] for x in g) / N}
        with gzip.open(out / "m4_items.jsonl.gz", "wt") as f:
            for r, x in zip(rows, g): f.write(json.dumps({"id": r["id"], **x}) + "\n")
        (out / "metrics.json").write_text(json.dumps(res, indent=1)); log("done m4"); return
    # M0 / M3 on stored greedy outputs (the paper's own generations)
    stored = [json.loads(l) for l in open(Path(a.stored) / "items_gsm8k.jsonl")][:N]
    ssum = json.load(open(Path(a.stored) / "summary.json"))
    assert [s["id"] for s in stored] == [r["id"] for r in rows]
    re_ok = [bool(exact_reward(s["text"], r["answer"])) for s, r in zip(stored, rows)]
    res["m0"] = {"stored_summary_correct": ssum["gsm8k"]["correct"], "rescored_correct": sum(re_ok), "rescore_matches": (sum(re_ok) == ssum["gsm8k"]["correct"]) if not a.limit else None,
                 "stored_items_sha256": sha(Path(a.stored) / "items_gsm8k.jsonl")}
    if res["m0"]["rescore_matches"] is False: log("PARITY FAIL on stored items"); (out / "metrics.json").write_text(json.dumps(res, indent=1)); sys.exit(3)
    items["strict"] = re_ok
    items["extractable"] = [M.has_marker_answer(s["text"]) for s in stored]
    items["lenient"] = [M.lenient_correct(s["text"], golds[i], mv) for i, s in enumerate(stored)]
    items["gen_tokens"] = [s["gen_tokens"] for s in stored]
    if a.regen_greedy:
        prompts = [tok.encode(gprompt(r["question"]), add_special_tokens=False) for r in rows]
        g = gen(model, tok, prompts, MAX_NEW_GREEDY, GREEDY_BATCH, False, STOP)
        rg = [bool(exact_reward(x["text"], r["answer"])) for x, r in zip(g, rows)]
        res["m0"].update(regen_correct=sum(rg), regen_item_agreement=sum(x == y for x, y in zip(rg, re_ok)), regen_text_identical=sum(x["text"] == s["text"] for x, s in zip(g, stored)))
        with gzip.open(out / "greedy_regen.jsonl.gz", "wt") as f:
            for r, x in zip(rows, g): f.write(json.dumps({"id": r["id"], **x}) + "\n")
    # M1
    nl = nll_pass(model, tok, rows, gprompt)
    items["nll_tok"] = [x["nll_tok"] for x in nl]; items["nll_ans"] = [x["nll_ans"] for x in nl]
    # M2
    prompts = [tok.encode(gprompt(r["question"]), add_special_tokens=False) for r in rows]
    cs, cl, ps, trunc, toks = [], [], [], [], []
    for r_i, sd in enumerate(SEEDS):
        pth = out / f"samples_r{r_i}.jsonl.gz"
        if pth.exists(): g = [json.loads(l) for l in gzip.open(pth, "rt")]
        else:
            g = gen(model, tok, prompts, MAX_NEW_SAMPLE, SAMPLE_BATCH, True, STOP, seed=sd)
            with gzip.open(pth, "wt") as f:
                for x in g: f.write(json.dumps(x) + "\n")
        cs.append([bool(exact_reward(x["text"], r["answer"])) for x, r in zip(g, rows)])
        cl.append([M.lenient_correct(x["text"], golds[i], mv) for i, x in enumerate(g)])
        ps.append([extract_answer(x["text"]) for x in g]); trunc.append(sum(x["truncated"] for x in g)); toks.append(sum(x["gen_tokens"] for x in g) / N)
    rate, pk, maj = M.sample_metrics(cs, ps); rate_l, pk_l, _ = M.sample_metrics(cl, ps)
    items.update(rate=rate, pass8=pk, maj=[m == golds[i] for i, m in enumerate(maj)], rate_len=rate_l, pass8_len=pk_l)
    mean = lambda x: sum(x) / len(x)
    res["m1"] = {"nll_tok_item_mean": mean(items["nll_tok"]), "nll_ans_item_mean": mean(items["nll_ans"])}
    res["m2"] = {"mean_pass_rate": mean(rate), "pass8": mean(pk), "maj8": mean(items["maj"]), "mean_pass_rate_lenient": mean(rate_l), "pass8_lenient": mean(pk_l),
                 "truncated_per_round": trunc, "mean_gen_tokens_sampled": mean(toks), "max_new_sampled": MAX_NEW_SAMPLE}
    ex = items["extractable"]; ne = sum(ex)
    res["m3"] = {"strict_acc": mean(items["strict"]), "extractable_frac": mean(ex), "acc_among_extractable": (sum(c for c, e in zip(items["strict"], ex) if e) / ne if ne else None),
                 "lenient_acc": mean(items["lenient"]), "mean_gen_tokens_greedy": mean(items["gen_tokens"]), "n": N, "n_extractable": ne}
    res["wall_s"] = time.time() - t0
    with gzip.open(out / "items_exp13.json.gz", "wt") as f: json.dump({"ids": [r["id"] for r in rows], **items}, f)
    (out / "metrics.json").write_text(json.dumps(res, indent=1)); (out / "DONE").write_text(time.strftime("%FT%T")); log("done")


if __name__ == "__main__":
    main()
