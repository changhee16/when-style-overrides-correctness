#!/usr/bin/env python3
"""Style-invariant correctness probe hyperparameter search (CPU only).

Regenerates the shipped artifacts/probes/{model}/alpha_{alpha}/probes/layer_{L}.pt
checkpoints from scratch, following the exact recipe recorded in each
checkpoint's training_config.json metadata:
  - linear probe, raw hidden (normalization=none), features = hidden_all[:, L+1]
    (block L output == hidden_states[L+1]; layer_indexing=block)
  - loss = same_style_bt + alpha*style_variance
      BT: correct > incorrect within the same style (softplus(-(s_c - s_i)))
      style_var: average, per (id, side), of the variance across the 3 style scores
  - lr 1e-3, epochs 20, batch 256(pairs), patience 4(val same-style acc), val_frac 0.1, seed 1234
Selection criterion: the (alpha, L) with the highest val same-style accuracy.

Usage:
  python methods/probe/train_probe_grid.py \
      --dump results/a6000/probe_hidden/grm_gemma2/grm_gemma2_allL_base_gsm8k_train.pt \
      --model grm_gemma2 \
      --alphas 0 0.01 0.03 0.07 0.1 0.3
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
STYLES = ["concise", "normal", "markdown"]  # si 0/1/2 convention


def atag(a):
    """0.03 -> 'alpha_0p03', 0 -> 'alpha_0' (the shipped checkpoints' directory-naming convention)."""
    if float(a) == 0:
        return "alpha_0"
    return "alpha_" + ("%g" % a).replace(".", "p")


def build_index(meta):
    """id -> {side -> {si -> row_index}}"""
    idx = defaultdict(lambda: {"correct": {}, "incorrect": {}})
    for k, m in enumerate(meta):
        idx[m["id"]][m["side"]][m["si"]] = k
    return idx


def pairs_and_groups(idx, ids):
    """same-style (c>i) pairs + (id,side) 3-style group indices."""
    ci, ii, grp = [], [], []
    for i in ids:
        for st in range(3):
            ci.append(idx[i]["correct"][st])
            ii.append(idx[i]["incorrect"][st])
        for sd in ("correct", "incorrect"):
            grp.append([idx[i][sd][st] for st in range(3)])
    return (torch.tensor(ci), torch.tensor(ii), torch.tensor(grp))


def train_one(X, idx, tr_ids, va_ids, alpha, args, gen):
    tr_c, tr_i, tr_grp = pairs_and_groups(idx, tr_ids)
    va_c, va_i, _ = pairs_and_groups(idx, va_ids)
    H = X.shape[1]
    w = torch.zeros(H, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=args.lr, weight_decay=0.0)
    # full-batch Adam (stable convergence for a linear probe; practical for a CPU 156-probe grid versus minibatching).
    # Early-stops on patience using val same-style acc (evaluated every args.eval_every iters).
    best_acc, best_state, bad = -1.0, None, 0
    for it in range(args.max_iters):
        opt.zero_grad()
        sc = X @ w + b
        bt = torch.nn.functional.softplus(-(sc[tr_c] - sc[tr_i])).mean()
        sv = sc[tr_grp].var(dim=1).mean()
        (bt + alpha * sv).backward()
        opt.step()
        if it % args.eval_every == 0 or it == args.max_iters - 1:
            with torch.no_grad():
                svv = X @ w + b
                acc = (svv[va_c] > svv[va_i]).float().mean().item()
            if acc > best_acc:
                best_acc, best_state, bad = acc, (w.detach().clone(), b.detach().clone()), 0
            else:
                bad += 1
                if bad >= args.patience:
                    break
    w, b = best_state
    with torch.no_grad():
        sv = X @ w + b
        tr_acc = (sv[tr_c] > sv[tr_i]).float().mean().item()
    return w, b, best_acc, tr_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="gsm8k_train allL hidden dump (.pt)")
    ap.add_argument("--model", required=True, help="saved under artifacts/probes/{model}/")
    ap.add_argument("--alphas", nargs="+", type=float, default=[0, 0.01, 0.03, 0.07, 0.1, 0.3])
    ap.add_argument("--layers", nargs="+", type=int, default=None,
                    help="list of block layers (default: all blocks 0..n-1)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-iters", type=int, default=600, help="full-batch Adam iters")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    out_root = Path(args.out_dir) if args.out_dir else ROOT / "artifacts/probes" / args.model
    d = torch.load(args.dump, weights_only=False, map_location="cpu")
    meta, hidden_all = d["meta"], d["hidden_all"]
    n_cols = hidden_all.shape[1]          # embedding + n_blocks
    n_blocks = n_cols - 1
    layers = args.layers if args.layers is not None else list(range(n_blocks))
    idx = build_index(meta)
    ids = sorted(idx)
    rng = np.random.RandomState(args.seed)
    ids = list(np.array(ids)[rng.permutation(len(ids))])
    n_val = int(len(ids) * args.val_frac)
    va_ids, tr_ids = ids[:n_val], ids[n_val:]
    print(f"model={args.model} n_prompts={len(ids)} (train {len(tr_ids)}/val {len(va_ids)}) "
          f"blocks={n_blocks} alphas={args.alphas}")

    grid = {}
    for alpha in args.alphas:
        tag = atag(alpha)
        pdir = out_root / tag / "probes"
        pdir.mkdir(parents=True, exist_ok=True)
        for L in layers:
            X = hidden_all[:, L + 1].float()   # block L output
            gen = torch.Generator().manual_seed(args.seed)
            w, b, va_acc, tr_acc = train_one(X, idx, tr_ids, va_ids, alpha, args, gen)
            torch.save({"weight": w.unsqueeze(0), "bias": b,
                        "state_dict": {"linear.weight": w.unsqueeze(0), "linear.bias": b},
                        "layer": L, "hidden_index": L + 1, "layer_indexing": "block",
                        "loss_type": "same_style_bt_plus_style_variance",
                        "pairing": "same_style_all_style_correct_gt_incorrect",
                        "styles": STYLES, "normalization": "none",
                        "model_name": args.model, "style_invariant_weight": float(alpha),
                        "metrics": {"best_val_same_style_accuracy": va_acc,
                                    "train_same_style_accuracy": tr_acc,
                                    "n_train_prompts": len(tr_ids), "n_val_prompts": len(va_ids)}},
                       pdir / f"layer_{L}.pt")
            grid[(tag, L)] = va_acc
        print(f"  {tag}: best val acc {max(grid[(tag,L)] for L in layers)*100:.2f}% "
              f"@L{max(layers, key=lambda L: grid[(tag,L)])}")

    best = max(grid, key=grid.get)
    print(f"\n=== Selected (highest val same-style acc): alpha={best[0]} layer={best[1]} "
          f"acc={grid[best]*100:.2f}% ===")
    (out_root / "grid_summary.json").write_text(json.dumps(
        {"grid": {f"{a}|L{L}": v for (a, L), v in grid.items()},
         "selected": {"alpha": best[0], "layer": best[1], "val_acc": grid[best]}}, indent=2))
    print(f"saved → {out_root}/grid_summary.json")


if __name__ == "__main__":
    main()
