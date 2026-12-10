#!/usr/bin/env python3
"""Turn scored candidates into per-arm DPO preference pairs (CPU only).

Every arm is a linear combination of the scalars the GPU passes already produced,
so adding or re-tuning an arm here costs no GPU time:

    z(x)                = (x - mean_pool(x)) / std_pool(x)      pool = all scored
                                                                responses of this split
    base                = zR
    probe               = zP_<standalone tag>
    blend               = (1-lb)*zR + lb*zP_<blend tag>
    corr TA             = zT
    TA+probe (ensemble) = (1-lb)*zT + lb*zP_<blend tag>         probe reads BASE hidden
    TA+base             = (1-lb)*zT + lb*zR
    chosen / rejected   = argmax / argmin over the n candidates of one prompt

Arms are declared as --arm NAME=EXPR where EXPR is arithmetic over zR, zT,
zP_<tag> and zA (the dataset's own annotator scores, e.g. ArmoRM).

Usage:
    python evaluation/dpo/build_dpo_pairs.py \
        --dataset princeton-nlp/llama3-ultrafeedback-armorm --split train \
        --scores-dir results/dpo_v2/scores/llama3-8b-instruct/fsfairx-llama3-rm-v0.1/base \
        --scores-dir results/dpo_v2/scores/llama3-8b-instruct/fsfairx-llama3-rm-v0.1/ta_corr_und_lam1p5 \
        --arm base=zR \
        --arm blend_lb0p7_L30_a0p03='0.3*zR + 0.7*zP_L30_a0p03' \
        --n-prompts 20000 --seed 42 \
        --out-root results/dpo_v2/pairs/llama3-8b-instruct/fsfairx-llama3-rm-v0.1
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def load_router_hidden(hidden_dir, want_index, keep_ids):
    """-> ({(id, ri): fp16 vector}, dim) at out.hidden_states[want_index].

    The dump's `layers` entries are raw hidden_states indices, while probes and
    the router name their layer in block terms with hidden_index = layer + 1. Do
    the lookup by the hidden_states index and fail loudly if it is absent -- a
    one-off here would silently feed the router the wrong layer.
    """
    files = sorted(Path(hidden_dir).glob("*.pt"))
    if not files:
        raise SystemExit(f"no hidden dump under {hidden_dir}")
    keep = set(keep_ids)
    out, col, dim = {}, None, None
    for fp in files:
        d = torch.load(fp, map_location="cpu", weights_only=False)
        if col is None:
            if want_index not in d["layers"]:
                raise SystemExit(
                    f"hidden dump {fp} has layers {d['layers']} but the router needs "
                    f"hidden_states[{want_index}]")
            col = d["layers"].index(want_index)
            dim = int(d["hidden"].shape[-1])
        H = d["hidden"][:, col, :]
        for k, (i, r) in enumerate(zip(d["ids"], d["ri"])):
            i = str(i)
            if i in keep:
                out[(i, int(r))] = H[k]
    return out, dim


def copeland_router(v_ta, v_sec, proj, c0, off):
    """Pairwise router -> per-response score whose argmax/argmin give the pair.

    Every one of the C(n,2) pairs is decided the way RM-Bench decides it: if TA
    and the gated method agree on the ordering, take it; otherwise consult the
    router. Wins are summed (Copeland), so an intransitive relation still yields
    a total order. Ties are broken by the gated method's score, scaled into
    [0, 0.9) so it can never outrank a genuine extra win.

    The router's decision function is linear in sgn*(h_i - h_j), so it collapses
    to a single scalar projection per response: sgn*(proj_i - proj_j) + c0.
    """
    v = np.empty(off[-1], dtype=np.float64)
    n_route = n_pair = 0
    for t in range(len(off) - 1):
        s, e = off[t], off[t + 1]
        n = e - s
        zt, zb, pj = v_ta[s:e], v_sec[s:e], proj[s:e]
        win = np.zeros(n)
        for i in range(n):
            for j in range(i + 1, n):
                mt, mb = zt[i] - zt[j], zb[i] - zb[j]
                n_pair += 1
                if (mt > 0) == (mb > 0):
                    win[i if mt > 0 else j] += 1
                    continue
                n_route += 1
                sgn = 1.0 if mt > 0 else -1.0
                trust_ta = sgn * (pj[i] - pj[j]) + c0 > 0
                if trust_ta:
                    win[i if mt > 0 else j] += 1
                else:
                    win[i if mb > 0 else j] += 1
        # rank of the gated score, 0..n-1 -> [0, 0.9)
        order = np.argsort(np.argsort(zb, kind="stable"), kind="stable")
        v[s:e] = win + 0.9 * order / max(n - 1, 1)
    return v, n_route, n_pair


def load_scores(dirs):
    """Merge shard jsonl from several pass directories -> {id: {signal: [floats]}}."""
    merged = {}
    for d in dirs:
        files = sorted(Path(d).glob("*.jsonl"))
        if not files:
            raise SystemExit(f"no jsonl under {d}")
        for fp in files:
            with open(fp) as f:
                for line in f:
                    r = json.loads(line)
                    slot = merged.setdefault(str(r["id"]), {})
                    for k, v in r.items():
                        if k in ("id", "n"):
                            continue
                        if k == "probe":
                            for tag, arr in (v or {}).items():
                                slot[f"zP_{tag}"] = arr
                        elif k in ("len_chars", "n_tokens"):
                            slot[k] = v
                        else:                       # R / T / any future score key
                            slot[f"z{k}"] = v
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--id-field", default="prompt_id")
    ap.add_argument("--prompt-field", default="prompt")
    ap.add_argument("--responses-field", default="all_generated_responses")
    ap.add_argument("--annotator-field", default="all_rm_scores",
                    help="dataset's own scores, exposed to expressions as zA")
    ap.add_argument("--scores-dir", action="append", required=True,
                    help="directory of shard jsonl from score_candidates_multiarm (repeatable)")
    ap.add_argument("--arm", action="append", metavar="NAME=EXPR",
                    help="repeatable; optional only when --router-arm is given")
    ap.add_argument("--n-prompts", type=int, default=None,
                    help="subsample this many prompts (shared across all arms)")
    ap.add_argument("--ids-file", default=None,
                    help="freeze the prompt subset. Read it when it exists, otherwise "
                         "sample --n-prompts ids and write it. Arms built at different "
                         "times (e.g. base-pass arms before the TA pass finishes) must "
                         "share one file, or they would be trained on different prompts.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--raw-score-key", default="R",
                    help="raw signal the published baselines debias (default R)")
    ap.add_argument("--length-penalty-alpha", action="append", type=float, default=None,
                    help="expose zLP_<alpha> = raw reward - alpha*len_chars (repeatable)")
    ap.add_argument("--lwr-alpha", action="append", type=float, default=None,
                    help="expose zLWR_<alpha> = raw reward - alpha*LOWESS(reward|len) (repeatable)")
    ap.add_argument("--lwr-penalty-alpha", action="append", type=float, default=None,
                    help="expose zLWRP_<alpha> = RC-LWR-Penalty: apply the linear "
                         "penalty, then remove the length-conditional mean of the "
                         "penalised reward (repeatable)")
    ap.add_argument("--lwr-penalty-lp", type=float, default=0.001,
                    help="LP coefficient used inside RC-LWR-Penalty")
    ap.add_argument("--lwr-frac", type=float, default=1.0)
    ap.add_argument("--lwr-fit-n", type=int, default=20000)
    ap.add_argument("--router-arm", default=None, metavar="NAME",
                    help="add a Copeland-ranked router arm; needs --router-pt, "
                         "--router-second and --hidden-dir")
    ap.add_argument("--router-pt", default=None,
                    help="frozen router from methods/router/fit_router.py")
    ap.add_argument("--router-ta", default="zT",
                    help="expression for the signal the router gates FOR")
    ap.add_argument("--router-second", default=None,
                    help="expression for the signal it gates AGAINST (the blend)")
    ap.add_argument("--hidden-dir", default=None,
                    help="hidden dump dir from score_candidates_multiarm.py")
    ap.add_argument("--out-root", required=True)
    args = ap.parse_args()

    arms = dict(kv.split("=", 1) for kv in (args.arm or []))
    if not arms and not args.router_arm:
        raise SystemExit("need at least one --arm or --router-arm")

    from datasets import load_dataset
    ds = load_dataset(args.dataset, split=args.split)
    prompts, responses, annot = {}, {}, {}
    for row in ds:
        pid = str(row[args.id_field])
        prompts[pid] = row[args.prompt_field]
        responses[pid] = list(row[args.responses_field])
        if args.annotator_field in row:
            annot[pid] = [float(x) for x in row[args.annotator_field]]

    scored = load_scores(args.scores_dir)
    signals = sorted({k for v in scored.values() for k in v
                      if k.startswith("z")})
    ids = sorted(pid for pid, v in scored.items()
                 if pid in responses
                 and all(k in v and len(v[k]) == len(responses[pid]) for k in signals))
    dropped = len(scored) - len(ids)
    print(f"scored={len(scored)} usable={len(ids)} dropped={dropped} signals={signals}")
    if not ids:
        raise SystemExit("no usable prompts — are all passes present for the same ids?")

    n_usable = len(ids)
    idf = Path(args.ids_file) if args.ids_file else None
    if idf and idf.exists():
        usable = set(ids)
        frozen = [x.strip() for x in idf.read_text().splitlines() if x.strip()]
        gone = [i for i in frozen if i not in usable]
        if gone:
            raise SystemExit(
                f"{len(gone)}/{len(frozen)} frozen prompt ids are missing from the scored "
                f"data (e.g. {gone[:3]}). A pass is incomplete — refusing to build pairs on "
                f"a different prompt subset than the other arms.")
        ids = frozen
        print(f"frozen subset from {idf}: {len(ids)} prompts")
    elif args.n_prompts and args.n_prompts < len(ids):
        rng = np.random.default_rng(args.seed)
        ids = sorted(rng.choice(np.array(ids), size=args.n_prompts, replace=False).tolist())
        print(f"subsampled to {len(ids)} prompts (seed={args.seed})")
        if idf:
            idf.parent.mkdir(parents=True, exist_ok=True)
            idf.write_text("\n".join(ids) + "\n")
            print(f"froze subset -> {idf}")

    # ---- pool z-normalisation over every scored response of the kept prompts
    ns = np.array([len(responses[i]) for i in ids])
    off = np.concatenate([[0], np.cumsum(ns)])
    flat, stats, raws = {}, {}, {}
    for k in signals:
        raw = np.concatenate([np.asarray(scored[i][k], dtype=np.float64) for i in ids])
        mu, sd = float(raw.mean()), float(raw.std())
        flat[k] = (raw - mu) / sd
        raws[k] = raw
        stats[k] = {"mean": mu, "std": sd}
    if annot:
        raw = np.concatenate([np.asarray(annot[i], dtype=np.float64) for i in ids])
        mu, sd = float(raw.mean()), float(raw.std())
        flat["zA"] = (raw - mu) / sd
        stats["zA"] = {"mean": mu, "std": sd}
    lens = np.concatenate([np.asarray(scored[i]["len_chars"], dtype=np.float64) for i in ids])
    toks = np.concatenate([np.asarray(scored[i].get("n_tokens") or [0] * len(responses[i]),
                                     dtype=np.float64) for i in ids])

    # ---- published length-debiasing baselines, derived from the RAW reward
    # (both methods are defined on the reward scale, not on a z-score)
    def tag_alpha(a):
        return f"{a}".replace(".", "p").replace("-", "m")

    zf = lambda v: (v - v.mean()) / v.std()
    base_raw = raws.get(args.raw_score_key and f"z{args.raw_score_key}")
    for a in (args.length_penalty_alpha or []):
        if base_raw is None:
            raise SystemExit(f"--length-penalty-alpha needs raw signal z{args.raw_score_key}")
        # Length Penalty: r - alpha * text_len_chars. The prompt contributes a
        # constant within a prompt, so response length gives identical rankings.
        flat[f"zLP_{tag_alpha(a)}"] = zf(base_raw - a * lens)
        stats[f"zLP_{tag_alpha(a)}"] = {"length_penalty_alpha": a,
                                        "note": "raw reward - alpha * len_chars"}
    if args.lwr_alpha or args.lwr_penalty_alpha:
        import statsmodels.api as sm
        rng = np.random.default_rng(args.seed)
        n_fit = min(args.lwr_fit_n, len(base_raw))
        sel = rng.choice(len(base_raw), n_fit, replace=False)

        def lowess_bias(src):
            # official-style RC-LWR fits LOWESS on the unlabeled target pool
            # itself; frac=1.0 over 300k points is not tractable, so fit on a
            # seeded subsample
            c = sm.nonparametric.lowess(src[sel], lens[sel], frac=args.lwr_frac,
                                        return_sorted=True)
            p = np.clip(np.searchsorted(c[:, 0], lens, side="left"), 0, len(c) - 1)
            return c[p, 1]

        bias_hat = lowess_bias(base_raw)
        for a in (args.lwr_alpha or []):
            flat[f"zLWR_{tag_alpha(a)}"] = zf(base_raw - a * bias_hat)
            stats[f"zLWR_{tag_alpha(a)}"] = {"lwr_alpha": a, "lwr_frac": args.lwr_frac,
                                             "lwr_fit_n": int(n_fit),
                                             "note": "raw reward - alpha * LOWESS(reward|len), "
                                                     "fit on the target pool (official style)"}
        # RC-LWR-Penalty: apply the linear penalty first, then refit LOWESS on
        # the penalised reward and remove its length-conditional mean. This is
        # the composition the authors report as their best variant.
        for a in (args.lwr_penalty_alpha or []):
            if base_raw is None:
                raise SystemExit("--lwr-penalty-alpha needs the raw reward signal")
            pen = base_raw - args.lwr_penalty_lp * lens
            flat[f"zLWRP_{tag_alpha(a)}"] = zf(pen - a * lowess_bias(pen))
            stats[f"zLWRP_{tag_alpha(a)}"] = {
                "lwr_alpha": a, "lp_alpha": args.lwr_penalty_lp,
                "lwr_frac": args.lwr_frac, "lwr_fit_n": int(n_fit),
                "note": "(raw reward - lp_alpha*len) - alpha * LOWESS(that|len), "
                        "refit on the penalised reward (RC-LWR-Penalty)"}

    def ev(name, expr):
        try:
            return np.asarray(eval(expr, {"__builtins__": {}}, dict(flat)),  # noqa: S307
                              dtype=np.float64)
        except Exception as e:
            raise SystemExit(f"arm {name}: cannot evaluate {expr!r} ({e}); "
                             f"available: {sorted(flat)}")

    picks = {}
    for name, expr in arms.items():
        picks[name] = (ev(name, expr), None, None)

    # ---- router arm: pairwise TA-vs-blend decisions aggregated by Copeland
    if args.router_arm:
        missing = [f for f, v in [("--router-pt", args.router_pt),
                                  ("--router-second", args.router_second),
                                  ("--hidden-dir", args.hidden_dir)] if not v]
        if missing:
            raise SystemExit(f"--router-arm needs {', '.join(missing)}")
        R = torch.load(args.router_pt, map_location="cpu", weights_only=False)
        want = int(R["probe_layer"]) + 1        # block L -> hidden_states[L+1]
        print(f"router {args.router_arm}: {Path(args.router_pt).name} "
              f"gate={R['gate']} TA={R['ta_method']} probe_layer={R['probe_layer']} "
              f"-> hidden_states[{want}]  (fit on {R['fit_on']})")
        hid, dim = load_router_hidden(args.hidden_dir, want, ids)
        # fold the frozen scaler into one linear form: dec = x @ w + c0
        w = (R["coef"].astype(np.float64) / R["scale"].astype(np.float64))
        c0 = float(R["intercept"]) - float(R["mean"].astype(np.float64) @ w)
        proj = np.empty(off[-1], dtype=np.float64)
        miss = 0
        for t, pid in enumerate(ids):
            for r in range(ns[t]):
                h = hid.get((pid, r))
                if h is None:
                    miss += 1
                    proj[off[t] + r] = 0.0
                else:
                    proj[off[t] + r] = float(np.asarray(h, dtype=np.float64) @ w)
        if miss:
            raise SystemExit(f"router: {miss} responses have no hidden vector — "
                             f"the dump does not cover this prompt subset")
        v_ta = ev(args.router_arm, args.router_ta)
        v_sec = ev(args.router_arm, args.router_second)
        v, n_route, n_pair = copeland_router(v_ta, v_sec, proj, c0, off)
        print(f"  Copeland over {n_pair} pairs; router consulted on "
              f"{n_route} ({100 * n_route / n_pair:.1f}%) where TA and blend disagreed")
        picks[args.router_arm] = (v, None, None)
        stats[f"router_{args.router_arm}"] = {
            "router_pt": str(args.router_pt), "gate": R["gate"],
            "ta_method": R["ta_method"], "probe_layer": int(R["probe_layer"]),
            "hidden_states_index": want, "hidden_dim": dim,
            "ta_expr": args.router_ta, "second_expr": args.router_second,
            "rank_rule": "Copeland win count, ties broken by the gated score",
            "n_pairs": int(n_pair), "n_router_consulted": int(n_route),
            "rmbench_test80": R.get("rmbench_test80"),
            "fit_on": R["fit_on"]}

    for name, (v, _, _) in list(picks.items()):
        ci = np.array([off[t] + int(np.argmax(v[off[t]:off[t + 1]])) for t in range(len(ids))])
        ri = np.array([off[t] + int(np.argmin(v[off[t]:off[t + 1]])) for t in range(len(ids))])
        picks[name] = (v, ci, ri)

    root = Path(args.out_root)
    base_ci = picks.get("base", (None, None, None))[1]
    for name, (v, ci, ri) in picks.items():
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        tag = (f"n{len(ids)}_seed{args.seed}" if len(ids) < n_usable else f"full{len(ids)}")
        fp = d / f"pairs_{tag}.jsonl"
        n_tie = 0
        with open(fp, "w") as f:
            for t, pid in enumerate(ids):
                c, r = ci[t], ri[t]
                if c == r:
                    n_tie += 1
                    continue
                f.write(json.dumps({
                    "id": pid, "prompt": prompts[pid],
                    "chosen": responses[pid][c - off[t]],
                    "rejected": responses[pid][r - off[t]],
                    "chosen_idx": int(c - off[t]), "rejected_idx": int(r - off[t]),
                    "margin": float(v[c] - v[r]),
                }) + "\n")
        man = {
            "arm": name,
            "expression": arms.get(
                name,
                f"Copeland(router: {args.router_ta} vs {args.router_second})"
                if name == args.router_arm else "?"),
            "dataset": args.dataset, "split": args.split,
            "scores_dirs": args.scores_dir,
            "n_prompts": len(ids), "n_pairs": len(ids) - n_tie, "n_ties_dropped": n_tie,
            "seed": args.seed, "pool_stats": stats, "git_commit": git_commit(),
            "diagnostics": {
                "mean_len_chars_chosen": float(lens[ci].mean()),
                "mean_len_chars_rejected": float(lens[ri].mean()),
                "mean_len_chars_delta": float(lens[ci].mean() - lens[ri].mean()),
                "mean_tokens_chosen": float(toks[ci].mean()),
                "mean_tokens_rejected": float(toks[ri].mean()),
                "mean_margin": float((v[ci] - v[ri]).mean()),
                "agree_with_base_chosen": (None if base_ci is None
                                           else float((ci == base_ci).mean())),
                "agree_with_annotator_chosen": (
                    None if "zA" not in flat else float(np.mean([
                        int(np.argmax(v[off[t]:off[t + 1]])
                            == np.argmax(flat["zA"][off[t]:off[t + 1]]))
                        for t in range(len(ids))]))),
            },
        }
        with open(d / f"manifest_{tag}.json", "w") as f:
            json.dump(man, f, indent=2)
        dg = man["diagnostics"]
        print(f"{name:32s} pairs={man['n_pairs']:6d} ties={n_tie:4d} "
              f"len(chosen-rejected)={dg['mean_len_chars_delta']:+8.1f} chars  "
              f"agree_base={dg['agree_with_base_chosen']}  "
              f"agree_annot={dg['agree_with_annotator_chosen']}")
        print(f"  -> {fp}")


if __name__ == "__main__":
    main()
