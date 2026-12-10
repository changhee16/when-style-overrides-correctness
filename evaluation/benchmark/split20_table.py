#!/usr/bin/env python3
"""Unified 20/80 select-report table -- every baseline model through one CLI.

A single entry point that replaces rmbench_split_protocol.py (fullhs3-only,
9 methods) and model_split20_core.py (fairx/skywork, 4 methods). The
protocol is identical across models:
  - split: results/analysis/rmbench_split_v1.json (frozen, do not regenerate)
  - selection (val 20%): selection_protocol.select -- the sequential-
    relaxation preservation gate (macro Easy/Normal >= val-base - tol,
    starting from tol=1pp and relaxing by 1pp until a candidate exists, then
    maximizing Hard at that tol; the pres column reports the tol as 'Y' or
    'Y@Npp')
  - reporting (test 80%): domain-macro E/N/H/Avg + per-domain breakdown
  - RB2: untouched full set, canonical rb2_metrics macro
  - supports des/und direction arms, probe blend/only, and the
    vector-plus-base-probe ensemble

Probe source (unified as of 2026-07-23): **uses only the shipped probe artifacts**.
  Every checkpoint under artifacts/probes/{model}/alpha_*/probes/layer_*.pt
  (6 alpha values x every layer) is a candidate, scored against the hidden
  states in results/a6000/probe_hidden/{model}/{model}_ALL_base_{rmbench,rb2}.pt
  (33 layers). Selection runs the val20 sequential-relaxation gate over
  (alpha, layer, lambda_b) **jointly** -- identical to the fixed-pick protocol.
  The old path (cfg["probe_pt"], a locally trained checkpoint fixed at
  alpha=0.3/L29) is only reachable via PROBE_SOURCE="local" and is not the
  default. train_probe() remains in use only for the integrated "retrained"
  variant.

A method row is only included automatically if that model's raw/dump file
actually exists (otherwise it is logged as skipped). When the dump is
multi-layer (hidden_by_layer), as for skywork_qwen, the probe layer is also
selected on the val 20%.

Usage:
  python evaluation/benchmark/split20_table.py --model fullhs3
  python evaluation/benchmark/split20_table.py --model fairx skywork_llama skywork_qwen
  python evaluation/benchmark/split20_table.py --all
-> results/analysis/split20_unified_{model}.json
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.rb2_metrics import per_subset_accuracy_by_group, records_from_flat_scores  # noqa: E402
from common.selection_protocol import (SP, SPLIT_PATH, format_pres, macro_on,  # noqa: E402
                                prompt_cells, select as protocol_select,
                                select_avg, select_sg)

PE = ROOT / "results/projection_eval"
DEB = ROOT / "results/reward_bench2/debias_gsm8k"

# --a6000: remap every source path onto the results/a6000/ tree (A6000-scored only).
# Sources missing from that tree are simply skipped -> the table can never mix in
# 4090-scored results.
A6000_DIR = ROOT / "results/a6000"
A6000 = False
PROBE_HIDDEN = ROOT / "results/a6000/probe_hidden"   # {m}_ALL_base_{rmbench,rb2}.pt
PROBE_SOURCE = "artifact"   # "artifact"=every shipped probe artifact (alpha, layer) combo, "local"=old probe_pt
PROBE_PICK = "fixed"        # "fixed"=fix the probe at the reported pick (search only lambda_b, shared-sheet convention)
                            # "search"=jointly re-search (alpha, layer, lambda_b)
# Reported pick (matches the shared sheet / probe_combined_table.py)
REPORTED_PROBE_ONLY = {"fullhs3": (0.1, 29), "fairx": (0.1, 31),
                     "skywork_llama": (0.3, 30), "skywork_qwen": (0.1, 35)}
REPORTED_BLEND = {"fullhs3": (0.07, 25), "fairx": (0.03, 30),
                "skywork_llama": (0.1, 20), "skywork_qwen": (0.0, 35)}


def akey(ap):
    return f"α{ap[0]:g},L{ap[1]}"


def a6000_path(p):
    p = Path(p)
    try:
        return A6000_DIR / p.relative_to(ROOT / "results")
    except ValueError:
        return p   # outside results/ (e.g. the ROOT/layer_29.pt probe artifact) -- leave unchanged
LBS = [round(x * 0.05, 2) for x in range(1, 20)]        # probe-blend lambda_b sweep
ENS_LBS = LBS          # ensemble lambda_b sweep -- the same 19-point grid as the probe blend (unified 2026-07-13)
STY = {"markdown": 0, "normal": 1, "concise": 2}

_FULLHS3_DEB = "rb2_{vec}_fullhs3_checkpoint"

MODELS = {
    "fullhs3": {
        "pe_stem": "fullhs3_cross_orth_svd",
        "arms_und": {"corr": "Correctness (und)", "cross": "Cross (und)",
                     "style": "Style (und)",
                     "orth_style": "Cross⊥style", "orth_span": "Cross⊥span",
                     "corrO_style": "Correctness⊥style"},
        "des_stem": "fullhs3_desired_cross_orth_svd",
        "arms_des": {"style": "Style (des)", "corr": "Correctness (des)", "cross": "Cross (des)",
                     "orth_style": "Cross⊥style (des)"},
        # des style/cross RB2 only has the pre-head-patch adapter raw -> the '†'-marked source
        "des_rb2_debias": {"style": "style", "cross": "cross", "corr": "correctness"},
        "scan_arms": [
            {"name": "Style (und)",
             "scan": ROOT / "results/single_lora_rmbench/fullhs3_style_und_scan.raw.jsonl",
             "rb2": DEB / (_FULLHS3_DEB.format(vec="style") + ".undesired_freeze.raw.jsonl")},
        ],
        "dump_dir": ROOT / "results/orthstyle_probe_combined",
        "dump_prefix": "fullhs3_orthstyle_lam+0.00",
        "probe_pt": ROOT / "layer_29.pt",
        "ens_arms": {"corr": "[Ensemble] Corr ⊕ base-probe",
                     "orth_style": "[Ensemble] orth_style ⊕ base-probe",
                     "cross": "[Ensemble] Cross ⊕ base-probe"},
        # Integrated: reads the probe from the weight-edited model's own hidden states and
        # blends it with its own score (a single model, unlike the +base-probe ensemble).
        # dump: extract_orthstyle_probe_data.py.
        # transfer=applies the base probe (layer_29) to the edited hidden states,
        # retrained=retrains it on the edited hidden states.
        "integrated": {
            "orth_style": {"tag": "fullhs3_orthstyle", "lams": [2.0, 3.0], "retrained": True},
            "corr": {"tag": "fullhs3_corr", "lams": [0.3, 0.5, 1.0, 1.5], "retrained": False},
            "cross": {"tag": "fullhs3_cross", "lams": [0.3, 0.5, 1.0, 1.5], "retrained": False},
        },
    },
    "fairx": {
        "pe_stem": "fairx_cross_orth_svd",
        "arms_und": {"corr": "Correctness (und)", "cross": "Cross (und)",
                     "style": "Style (und)", "orth_style": "Cross⊥style"},
        # Produced by eval_desired_split20.py (headpatched, val20 sweep + only the pick on test80/RB2)
        "des_stem": "fairx_desired_cross_orth_svd",
        "arms_des": {"style": "Style (des)", "corr": "Correctness (des)", "cross": "Cross (des)",
                     "orth_style": "Cross⊥style (des)"},
        "scan_arms": [
            {"name": "Style (und)",
             "scan": ROOT / "results/single_lora_rmbench/fsfairx_style_und_scan.raw.jsonl",
             "rb2": DEB / "rb2_style_sfairXC_FsfairX-LLaMA3-RM-v0_1.raw.jsonl"},
        ],
        "dump_dir": ROOT / "results/fairx_probe_combined",
        "dump_prefix": "fairx_base",
        "probe_pt": ROOT / "results/fairx_probe_combined/fairx_probe_layer29.pt",
        "ens_arms": {"corr": "[Ensemble] Corr ⊕ base-probe",
                     "cross": "[Ensemble] Cross ⊕ base-probe"},
    },
    "skywork_llama": {
        "pe_stem": "skywork_llama_cross_orth_svd",
        "arms_und": {"corr": "Correctness (und)", "cross": "Cross (und)",
                     "style": "Style (und)", "orth_style": "Cross⊥style"},
        "des_stem": "skywork_llama_desired_cross_orth_svd",
        "arms_des": {"style": "Style (des)", "corr": "Correctness (des)", "cross": "Cross (des)",
                     "orth_style": "Cross⊥style (des)"},
        "scan_arms": [
            {"name": "Style (und)",
             "scan": ROOT / "results/single_lora_rmbench/skywork_llama_style_und_scan.raw.jsonl",
             "rb2": DEB / "rb2_style_Skywork_Skywork-Reward-V2-Llama-3_1-8B.undesired_freeze.raw.jsonl"},
        ],
        "dump_dir": ROOT / "results/skywork_probe_combined",
        "dump_prefix": "skywork_llama_base",
        "probe_pt": ROOT / "results/skywork_probe_combined/skywork_probe_layer29.pt",
        "ens_arms": {"corr": "[Ensemble] Corr ⊕ base-probe",
                     "cross": "[Ensemble] Cross ⊕ base-probe"},
    },
    "skywork_qwen": {
        "pe_stem": "skywork_qwen_cross_orth_svd",   # produced by eval_desired_split20 --model skywork_qwen_und
        "arms_und": {"corr": "Correctness (und)", "cross": "Cross (und)",
                     "style": "Style (und)", "orth_style": "Cross⊥style"},
        "des_stem": "skywork_qwen_desired_cross_orth_svd",
        "arms_des": {"style": "Style (des)", "corr": "Correctness (des)", "cross": "Cross (des)",
                     "orth_style": "Cross⊥style (des)"},
        # No PE unified raw exists, so corr/cross(und) also go through the single_lora scan (lambda 0.5/1/2)
        "scan_arms": [
            {"name": "Style (und)",
             "scan": ROOT / "results/single_lora_rmbench/skywork_qwen_style_und_scan.raw.jsonl",
             "rb2": DEB / "rb2_style_Skywork_Skywork-Reward-V2-Qwen3-8B.undesired_freeze.raw.jsonl"},
            {"name": "Correctness (und)",
             "scan": ROOT / "results/single_lora_rmbench/skywork_qwen_correctness_und_scan.raw.jsonl",
             "rb2": DEB / "rb2_correctness_Skywork_Skywork-Reward-V2-Qwen3-8B.undesired_freeze.raw.jsonl"},
            {"name": "Cross (und)",
             "scan": ROOT / "results/single_lora_rmbench/skywork_qwen_cross_und_scan.raw.jsonl",
             "rb2": DEB / "rb2_cross_Skywork_Skywork-Reward-V2-Qwen3-8B.undesired_freeze.raw.jsonl"},
        ],
        "dump_dir": ROOT / "results/skyqwen_probe_combined",
        "dump_prefix": "skywork_qwen_base",
        "probe_pt": ROOT / "results/skyqwen_probe_combined/skywork_qwen_probe_layer{L}.pt",
        "multi_layer": True,   # dump is hidden_by_layer format -> the layer is also selected on val 20%
        "ens_arms": {},
    },
}


# ──────────── shared protocol helpers (the selection rule's canonical source is selection_protocol) ────────────
def domain_breakdown(cells, ids):
    ids = set(ids)
    agg = defaultdict(lambda: {sp: [0, 0] for sp in SP})
    for i, (dom, w) in cells.items():
        if i in ids:
            for sp in SP:
                agg[dom][sp][0] += w[sp][0]
                agg[dom][sp][1] += w[sp][1]
    out = {}
    for dom, ws in sorted(agg.items()):
        m = {sp: ws[sp][0] / ws[sp][1] for sp in SP}
        m["avg"] = float(np.mean([m[sp] for sp in SP]))
        out[dom] = m
    return out


def z(x):
    return (x - x.mean()) / x.std()


def rb2_canonical(records):
    """Return the canonical macro together with the per-subset breakdown ({'overall','subsets'}); add_row unpacks and stores it."""
    if not records:
        return None
    subs = per_subset_accuracy_by_group(records, lambda r: 0)[0]
    return {"overall": float(np.mean(list(subs.values()))),
            "subsets": {k: float(v) for k, v in subs.items()}}


def all9(scores_by_key, idx):
    wins = 0
    for i in idx:
        wins += all(scores_by_key[idx[i]["correct"][a]] > scores_by_key[idx[i]["incorrect"][b]]
                    for a in range(3) for b in range(3))
    return wins / len(idx)


def train_probe(X, meta, out_path):
    """Same recipe as model_split20_core: same-style BT + 0.3*style-variance."""
    torch.manual_seed(42)
    X = X.float()
    idx = defaultdict(lambda: {"correct": {}, "incorrect": {}})
    for k, m in enumerate(meta):
        idx[m["id"]][m["side"]][STY[m["style"]]] = k
    ids = sorted(idx)
    rng = np.random.RandomState(42)
    rng.shuffle(ids)
    n_val = len(ids) // 10
    val_ids, tr_ids = ids[:n_val], ids[n_val:]

    def pairs(id_list):
        ci, ii = [], []
        for i in id_list:
            for st in range(3):
                ci.append(idx[i]["correct"][st])
                ii.append(idx[i]["incorrect"][st])
        return torch.tensor(ci), torch.tensor(ii)

    tr_c, tr_i = pairs(tr_ids)
    va_c, va_i = pairs(val_ids)
    grp = torch.tensor([[idx[i][sd][st] for st in range(3)]
                        for i in tr_ids for sd in ("correct", "incorrect")])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=1e-3, weight_decay=1e-4)
    best = (0.0, None)
    for it in range(400):
        opt.zero_grad()
        s = Xn @ w + b
        loss = torch.nn.functional.softplus(-(s[tr_c] - s[tr_i])).mean() + 0.3 * s[grp].var(dim=1).mean()
        loss.backward()
        opt.step()
        if it % 20 == 0 or it == 399:
            with torch.no_grad():
                sv = Xn @ w + b
                acc = (sv[va_c] > sv[va_i]).float().mean().item()
            if acc > best[0]:
                best = (acc, (w.detach().clone(), b.detach().clone()))
    w, b = best[1]
    w_flat = (w / sd)
    b_flat = (b - (mu / sd) @ w).reshape(1)
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"weight": w_flat.unsqueeze(0), "bias": b_flat,
                    "loss_type": "same_style_bt_plus_style_variance",
                    "style_invariant_weight": 0.3, "val_same_style_acc": best[0]}, out_path)
    return w_flat, b_flat.item(), best[0]


def artifact_probes(model):
    """artifacts/probes/{model}/alpha_*/probes/layer_*.pt → {"α{a},L{L}": (w, b, hidden_index)}"""
    import glob as _glob
    out = {}
    for f in sorted(_glob.glob(str(ROOT / f"artifacts/probes/{model}/alpha_*/probes/layer_*.pt"))):
        pr = torch.load(f, weights_only=False, map_location="cpu")
        a, L, hi = float(pr["style_invariant_weight"]), int(pr["layer"]), int(pr["hidden_index"])
        out[f"α{a:g},L{L}"] = (pr["weight"].float().squeeze(0), float(pr["bias"]), hi)
    return out


def align_flat(src_meta, dst_meta, values):
    """Reorder values (in src/ALL-dump order) into dst(split20 dump) meta order.

    Key: rmbench=(id, role, ri), rb2=(id, ri) -- chosen automatically by dump kind."""
    if src_meta == dst_meta:                     # same enumeration order (true of all 4 current models)
        return np.asarray(values)
    def key(m):
        return (m["id"], m.get("role"), m.get("subset"), m["ri"])
    idx = {key(m): k for k, m in enumerate(src_meta)}
    if len(idx) != len(src_meta):
        raise ValueError("duplicate meta key -- cannot align when src/dst order differs (regenerate the dump)")
    return np.array([values[idx[key(m)]] for m in dst_meta])


def hidden_of(dump, layer=None):
    if "hidden" in dump:
        return dump["hidden"].float()
    return dump["hidden_by_layer"][layer].float()


# ───────────────────────────────── per-model run ────────────────────────────
def run_model(model, val_ids, test_ids, objective="gate"):
    cfg = MODELS[model]
    print(f"\n===== {model} =====")

    pe_dir = a6000_path(PE) if A6000 else PE
    deb_dir = a6000_path(DEB) if A6000 else DEB

    def pe(name):
        p = pe_dir / name
        return p if p.exists() else None

    def load_cells(path):
        out = defaultdict(dict)
        for l in open(path):
            r = json.loads(l)
            out[r["method"]][r["id"]] = (r["domain"],
                                          prompt_cells(r["score_chosen"], r["score_rejected"]))
        return out

    # ── load arm cells (und/des) ──
    uni, des = {}, {}
    for arm in cfg.get("arms_und", {}):
        p = pe(f"{cfg['pe_stem']}_{arm}_rmbench_rmbench.raw.jsonl")
        if p:
            uni[arm] = load_cells(p)
        else:
            print(f"  [skip] und arm '{arm}' -- no raw file")
    for arm in cfg.get("arms_des", {}):
        p = pe(f"{cfg['des_stem']}_{arm}_rmbench_rmbench.raw.jsonl")
        if p:
            des[arm] = load_cells(p)
        else:
            print(f"  [skip] des arm '{arm}' -- no raw file")

    # ── dump / probe ──
    dump_dir = a6000_path(cfg["dump_dir"]) if A6000 else cfg["dump_dir"]
    prefix = cfg["dump_prefix"]
    drm = torch.load(dump_dir / f"{prefix}_rmbench.pt", weights_only=False)
    drb = torch.load(dump_dir / f"{prefix}_rb2.pt", weights_only=False)
    dg_path = dump_dir / f"{prefix}_gsm8k_test.pt"
    dg = torch.load(dg_path, weights_only=False) if dg_path.exists() else None
    meta = drm["meta"]

    # Base-cells priority: (1) a dedicated base run's raw ({stem}_base_*, eval_base_fullset.py)
    # (2) a PE arm's 'base' tag that covers the full set (val+test) (3) the dump.
    # (A two-stage raw's base only covers val, so it is not suitable as the Base row's source.)
    full_ids = set(val_ids) | set(test_ids)
    base_std = pe(f"{cfg['pe_stem']}_base_rmbench_rmbench.raw.jsonl")
    base_full = load_cells(base_std).get("base") if base_std else None
    if base_full is not None and not (full_ids <= set(base_full)):
        base_full = None
    if base_full is None:
        base_full = next((u["base"] for u in uni.values()
                          if "base" in u and full_ids <= set(u["base"])), None)
    if base_full is not None:
        base_cells = base_full
    else:
        rec = defaultdict(lambda: {"domain": None, "c": {}, "r": {}})
        for k, m in enumerate(meta):
            e = rec[m["id"]]
            e["domain"] = m["domain"]
            e["c" if m["role"] == "chosen" else "r"][m["ri"]] = float(drm["scores"][k])
        base_cells = {i: (e["domain"], prompt_cells([e["c"][k] for k in range(3)],
                                                    [e["r"][k] for k in range(3)]))
                      for i, e in rec.items()}
    bv = macro_on(base_cells, val_ids)

    def select(sweep, base_val=None):
        base_val = base_val or bv
        if objective == "sg":
            pick, sgv = select_sg(sweep, base_val, val_ids)
            return pick, f"SG{sgv*100:+.1f}"
        if objective == "avg":
            pick, avgv = select_avg(sweep, val_ids)
            return pick, f"vAvg{avgv*100:.1f}"
        pick, tol_pp = protocol_select(sweep, base_val, val_ids)
        return pick, format_pres(tol_pp)

    # Probe loading -- by default uses the shipped probe artifacts (every alpha x layer
    # combination, scored against the ALL dump).
    # If PROBE_SOURCE="local", uses the old path (cfg["probe_pt"], training it itself if absent).
    probes = {}   # key -> (w, b) or (w, b, hidden_index)
    zP_rm = zP_rb = None
    art = artifact_probes(model) if PROBE_SOURCE == "artifact" else {}
    all_rm_p = PROBE_HIDDEN / model / f"{model}_ALL_base_rmbench.pt"
    all_rb_p = PROBE_HIDDEN / model / f"{model}_ALL_base_rb2.pt"
    if art and all_rm_p.exists() and all_rb_p.exists():
        a_rm = torch.load(all_rm_p, weights_only=False)
        a_rb = torch.load(all_rb_p, weights_only=False)
        zP_rm, zP_rb = {}, {}
        for k, (w, b, hi) in art.items():
            zP_rm[k] = z(align_flat(a_rm["meta"], meta,
                                    (a_rm["hidden_all"][:, hi].float() @ w + b).numpy()))
            zP_rb[k] = z(align_flat(a_rb["meta"], drb["meta"],
                                    (a_rb["hidden_all"][:, hi].float() @ w + b).numpy()))
            probes[k] = (w, b)
        print(f"  probe: {len(probes)} shipped probe artifacts (alpha x layer), scored against the ALL dump")
    elif cfg.get("multi_layer"):
        dtr = torch.load(dump_dir / f"{prefix}_gsm8k_train.pt", weights_only=False)
        for L in dtr["hook_layers"]:
            pt = Path(str(cfg["probe_pt"]).format(L=L))
            if A6000:
                pt = a6000_path(pt)
            if pt.exists():
                p = torch.load(pt, weights_only=False)
                probes[L] = (p["weight"].float().squeeze(0), p["bias"].float().item())
            else:
                w, b, acc = train_probe(dtr["hidden_by_layer"][L], dtr["meta"], pt)
                print(f"  probe(layer {L}) trained: val same-style acc {acc*100:.2f}%")
                probes[L] = (w, b)
    elif True:
        pt = a6000_path(cfg["probe_pt"]) if A6000 else cfg["probe_pt"]
        if pt.exists():
            p = torch.load(pt, weights_only=False)
            probes[None] = (p["weight"].float().squeeze(0), p["bias"].float().item())
        else:
            dtr = torch.load(dump_dir / f"{prefix}_gsm8k_train.pt", weights_only=False)
            w, b, acc = train_probe(hidden_of(dtr), dtr["meta"], pt)
            print(f"  probe trained: val same-style acc {acc*100:.2f}%")
            probes[None] = (w, b)

    def probe_scores(dump, L):
        if zP_rm is not None:                      # artifact mode
            if dump is drm:
                return zP_rm[L]
            if dump is drb:
                return zP_rb[L]
            return None                            # gsm8k dump: no hidden state for that layer
        w, b = probes[L]
        return z(((hidden_of(dump, L) @ w) + b).numpy())

    def lkey(L):
        """Sweep-label prefix -- artifact keys are already in 'alpha...,L...' format."""
        return "" if L is None else (f"{L}," if isinstance(L, str) else f"L{L},")

    zB0 = z(drm["scores"].numpy())
    zBr = z(drb["scores"].numpy())

    def blend_cells(flatB, flatP, lb):
        rec = defaultdict(lambda: {"domain": None, "c": {}, "r": {}})
        blend = (1 - lb) * flatB + lb * flatP
        for k, m in enumerate(meta):
            e = rec[m["id"]]
            e["domain"] = m["domain"]
            e["c" if m["role"] == "chosen" else "r"][m["ri"]] = blend[k]
        return {i: (e["domain"], prompt_cells([e["c"][k] for k in range(3)],
                                              [e["r"][k] for k in range(3)]))
                for i, e in rec.items()}

    def uni_flat(arm, tag, which, dmeta):
        paths = [p for p in [pe(f"{cfg['pe_stem']}_{arm}_{which}_{which}.raw.jsonl")] if p]
        if which == "rb2":
            paths += rb2_ext_paths(cfg["pe_stem"])
        # RB2 ids collide across subsets (Factuality/Precise IF share '0'-'39') -> key on
        # (id, subset). rmbench ids are unique. (Fixed 2026-07-23 -- same convention as
        # probe_combined_table.ta_flat_rb2.)
        def rkey(r):
            return (r["id"], r["subset"]) if which == "rb2" else r["id"]
        cm = {}
        for p in paths:
            for l in open(p):
                r = json.loads(l)
                if r["method"] == tag:
                    cm[rkey(r)] = r
            if cm:
                break
        if not cm:
            return None
        flat = np.empty(len(dmeta))
        for k, m in enumerate(dmeta):
            r = cm.get(rkey(m))
            if r is None:   # two-stage raw: any lambda other than the pick only covers val -> cannot blend over the full set
                return None
            flat[k] = ((r["score_chosen"] if m["role"] == "chosen" else r["score_rejected"])[m["ri"]]
                       if which == "rmbench" else r["scores"][m["ri"]])
        return z(flat)

    def rb2_flat(blend):
        return rb2_canonical(records_from_flat_scores(list(blend), drb["meta"]))

    def rb2_ext_paths(stem):
        # Supplementary raw that later fills in missing lambda values (eval_cross_orth_projection --tag {stem}_ext*)
        return sorted(pe_dir.glob(f"{stem}_ext*_rb2.raw.jsonl"))

    def rb2_tag(arm, tag, stem=None):
        stem = stem or cfg["pe_stem"]
        paths = [p for p in [pe(f"{stem}_{arm}_rb2_rb2.raw.jsonl")] if p] + rb2_ext_paths(stem)
        for p in paths:
            recs = [r for l in open(p) for r in [json.loads(l)] if r["method"] == tag]
            if recs:
                return rb2_canonical(recs)
        return None

    def rb2_debias(path, lam):
        p = Path(path)
        p = deb_dir / p.name if A6000 else (p if p.is_absolute() else DEB / p)
        if not p.exists():
            return None
        return rb2_canonical([r for l in open(p) for r in [json.loads(l)]
                              if abs(r["lambda"] - lam) < 1e-9])

    def lam_of(tag):
        return float(tag.split("lam")[1])

    # GSM8K all-9 preparation
    gidx, zBg = None, None
    if dg is not None and dg["meta"] and "style" in dg["meta"][0]:
        gidx = defaultdict(lambda: {"correct": {}, "incorrect": {}})
        for k, m in enumerate(dg["meta"]):
            gidx[m["id"]][m["side"]][STY[m["style"]]] = k
        zBg = z(dg["scores"].numpy())

    rows = []

    def add_row(name, pick, pres, cells, rb2, rb2_note="", all9_v=None, extra=None):
        rb2_subs = None
        if isinstance(rb2, dict):
            rb2_subs = rb2["subsets"]
            rb2 = rb2["overall"]
        rows.append({"method": name, "pick": pick, "pres": pres,
                     "val": macro_on(cells, val_ids), "test": macro_on(cells, test_ids),
                     "all": macro_on(cells, sorted(cells)),
                     "test_domains": domain_breakdown(cells, test_ids),
                     "rb2": rb2, "rb2_subsets": rb2_subs,
                     "rb2_note": rb2_note, "all9": all9_v, **(extra or {})})

    # ── Base ── (prefers a dedicated base run's rb2 raw ({stem}_base_rb2_rb2))
    base_rb2 = (rb2_tag("base", "base")
                or (rb2_tag(next(iter(uni)), "base") if uni else rb2_flat(zBr)))
    add_row("Base RM", "—", "—", base_cells, base_rb2,
            all9_v=all9(zBg, gidx) if gidx is not None else None)

    # ── und arms (lambda>0) -- PE unified raw, or two-stage (val sweep + pick on test) raw ──
    for arm, disp in cfg.get("arms_und", {}).items():
        if arm not in uni:
            continue
        sweep = {t: c for t, c in uni[arm].items() if t != "base" and lam_of(t) > 0}
        # Two-stage raw guard: drop lambdas that don't cover val
        sweep = {t: c for t, c in sweep.items() if all(i in c for i in val_ids)}
        if not sweep:
            print(f"  [skip] und arm '{disp}' -- val sweep incomplete")
            continue
        # A two-stage raw is gated against its own run's base(val) (to reproduce the
        # driver's pick); if the base tag doesn't cover val (the old-style full raw does),
        # fall back to the global base.
        own_base = uni[arm].get("base")
        if own_base is not None and all(i in own_base for i in val_ids):
            pick, pres = select(sweep, base_val=macro_on(own_base, val_ids))
        else:
            pick, pres = select(sweep)
        missing = sum(1 for i in test_ids if i not in sweep[pick])
        if missing:
            print(f"  [warn] und '{disp}': pick {pick} has insufficient test coverage ({missing} missing) -- row omitted")
            continue
        add_row(disp, pick, pres, sweep[pick], rb2_tag(arm, pick))

    # ── scan-based und arms (single_lora und_scan; the lam_math axis is that vector's lambda) ──
    # If a row of the same name already exists from PE/two-stage raw, skip the scan version (it's a fallback)
    for sa in cfg.get("scan_arms", []):
        if any(r["method"] == sa["name"] for r in rows):
            continue
        scan_path = a6000_path(sa["scan"]) if A6000 else Path(sa["scan"])
        if not scan_path.exists():
            print(f"  [skip] scan arm '{sa['name']}' -- no scan file")
            continue
        scan_cells = defaultdict(dict)
        for l in open(scan_path):
            r = json.loads(l)
            if r["lam_verb"] == 0 and r["lam_math"] > 0:
                scan_cells[f"scan_lam+{r['lam_math']:.2f}"][r["id"]] = \
                    (r["domain"], prompt_cells(r["score_chosen"], r["score_rejected"]))
        pick, pres = select(scan_cells)
        add_row(sa["name"], pick, pres, scan_cells[pick],
                rb2_debias(sa["rb2"], lam_of(pick)))

    # ── des arms (λ<0) ──
    for arm, disp in cfg.get("arms_des", {}).items():
        if arm not in des:
            continue
        sweep = {t: c for t, c in des[arm].items() if t != "base" and lam_of(t) < 0}
        # Guard against an in-progress (incomplete) raw: only include λ values that fully cover val 20% in the sweep
        sweep = {t: c for t, c in sweep.items() if all(i in c for i in val_ids)}
        if not sweep:
            print(f"  [skip] des arm '{disp}' -- val sweep incomplete (phase 1 still running?)")
            continue
        # The two-stage pipeline (eval_desired_split20) gated λ selection on its own
        # run's base (val), so if the raw has a base tag, select against that
        # (removes cross-run noise + guarantees the driver's pick is reproduced). Otherwise use the global base.
        own_base = des[arm].get("base")
        if own_base is not None and all(i in own_base for i in val_ids):
            pick, pres = select(sweep, base_val=macro_on(own_base, val_ids))
        else:
            pick, pres = select(sweep)
        missing = sum(1 for i in test_ids if i not in sweep[pick])
        if missing:
            print(f"  [warn] des '{disp}': pick {pick} has insufficient test coverage ({missing} missing) -- "
                  f"phase 2 incomplete? row omitted")
            continue
        lam = lam_of(pick)
        rb2 = rb2_tag(arm, pick, stem=cfg["des_stem"])
        note = ""
        if rb2 is None and cfg.get("des_rb2_debias", {}).get(arm):
            rb2 = rb2_debias(_FULLHS3_DEB.format(vec=cfg["des_rb2_debias"][arm]) + ".desired.raw.jsonl", lam)
            note = "†"   # pre-head-patch adapter raw
        add_row(disp, pick, pres, sweep[pick], rb2, rb2_note=note)

    # ── Probe blend / Probe only ──
    # PROBE_PICK="fixed": fix the probe to the reported pick and only search λb (shared-sheet convention).
    #   blend/ensemble uses the reported blend pick, probe-only uses the reported probe-only pick.
    # PROBE_PICK="search": re-search (α, layer, λb) jointly.
    if zP_rm is not None and PROBE_PICK == "fixed":
        kb, ko = akey(REPORTED_BLEND[model]), akey(REPORTED_PROBE_ONLY[model])
        missing = [k for k in (kb, ko) if k not in probes]
        if missing:
            raise SystemExit(f"missing fixed-pick artifact(s): {missing}")
        layers, only_layers = [kb], [ko]
        print(f"  probe pick=fixed: blend/ensemble {kb}, probe-only {ko}")
    else:
        layers = only_layers = list(probes.keys())
    sweep, sweep_src = {}, {}
    for L in layers:
        zP = probe_scores(drm, L)
        for lb in LBS:
            lab = lkey(L) + f"λb={lb}"
            sweep[lab] = blend_cells(zB0, zP, lb)
            sweep_src[lab] = (L, lb)
    pick, pres = select(sweep)
    Lp, lb_p = sweep_src[pick]
    zPr_p = probe_scores(drb, Lp)
    add_row("Probe blend", pick, pres, sweep[pick],
            rb2_flat((1 - lb_p) * zBr + lb_p * zPr_p),
            all9_v=(all9((1 - lb_p) * zBg + lb_p * probe_scores(dg, Lp), gidx)
                    if gidx is not None and probe_scores(dg, Lp) is not None else None),
            extra={"layer": Lp})
    # probe only: fix λb=1.0 regardless of the blend selection (layer is chosen on val)
    po = {lkey(L) + "λb=1.0":
          blend_cells(zB0, probe_scores(drm, L), 1.0) for L in only_layers}
    po_src = {k: L for k, L in zip(po.keys(), only_layers)}
    pick, pres = select(po)
    Lo = po_src[pick]
    zPr_o = probe_scores(drb, Lo)
    add_row("Probe only (λb=1)", pick, pres, po[pick], rb2_flat(zPr_o),
            all9_v=(all9(probe_scores(dg, Lo), gidx)
                    if gidx is not None and probe_scores(dg, Lo) is not None else None),
            extra={"layer": Lo})

    # ── Ensemble: vector ⊕ base-probe ──
    for arm, disp in cfg.get("ens_arms", {}).items():
        if arm not in uni:
            continue
        sweep, src = {}, {}
        for tag in uni[arm]:
            if tag == "base" or lam_of(tag) <= 0:
                continue
            fB = uni_flat(arm, tag, "rmbench", meta)
            if fB is None:   # two-stage raw: only the pick λ covers the full set -> only that λ is an ensemble candidate
                continue
            for L in layers:
                zP = probe_scores(drm, L)
                for lb in ENS_LBS:
                    lab = f"{tag}," + lkey(L) + f"λb={lb}"
                    sweep[lab] = blend_cells(fB, zP, lb)
                    src[lab] = (tag, L, lb)
        if not sweep:
            continue
        pick, pres = select(sweep)
        tag_e, Le, lb_e = src[pick]
        fBr = uni_flat(arm, tag_e, "rb2", drb["meta"])
        rb2 = rb2_flat((1 - lb_e) * fBr + lb_e * probe_scores(drb, Le)) if fBr is not None else None
        add_row(disp, pick, pres, sweep[pick], rb2)

    # ── Integrated: edited-model's own hidden probe + its own score blend (single model) ──
    def blend_cells_meta(flatB, flatP, lb, dmeta):
        rec = defaultdict(lambda: {"domain": None, "c": {}, "r": {}})
        bl = (1 - lb) * flatB + lb * flatP
        for k, m in enumerate(dmeta):
            e = rec[m["id"]]
            e["domain"] = m["domain"]
            e["c" if m["role"] == "chosen" else "r"][m["ri"]] = bl[k]
        return {i: (e["domain"], prompt_cells([e["c"][k] for k in range(3)],
                                              [e["r"][k] for k in range(3)]))
                for i, e in rec.items()}

    for arm, spec in cfg.get("integrated", {}).items():
        variants = ("transfer",) + (("retrained",) if spec.get("retrained") else ())
        for variant in variants:
            sweep, src = {}, {}
            # transfer candidate: apply the base probe directly to the edited hidden states.
            # In artifact mode, every α candidate at the same layer as the edited dump is put on the gate.
            iL = cfg.get("integrated_layer", 29)
            if zP_rm is not None and PROBE_PICK == "fixed" and variant == "transfer":
                if REPORTED_BLEND[model][1] != iL:
                    print(f"  [skip] integrated '{arm}' (transfer) -- the reported blend probe "
                          f"L{REPORTED_BLEND[model][1]} != edited-dump layer {iL}; "
                          f"probe_combined.json is canonical for this row")
                    continue
                tcands = [(akey(REPORTED_BLEND[model]), probes[akey(REPORTED_BLEND[model])])]
            elif zP_rm is not None:
                tcands = [(k, probes[k]) for k in probes if k.endswith(f",L{iL}")]
            else:
                tcands = [(None, probes[None])]
            for lam in spec["lams"]:
                p_rm = dump_dir / f"{spec['tag']}_lam{lam:+.2f}_rmbench.pt"
                if not p_rm.exists():
                    continue
                de = torch.load(p_rm, weights_only=False)
                zBe = z(de["scores"].numpy())
                if variant == "transfer":
                    cands = tcands
                else:
                    pt = dump_dir / f"{spec['tag']}_lam{lam:+.2f}_probe_retrained.pt"
                    if pt.exists():
                        pp = torch.load(pt, weights_only=False)
                        cands = [(None, (pp["weight"].float().squeeze(0),
                                         pp["bias"].float().item()))]
                    else:
                        dtr = torch.load(dump_dir / f"{spec['tag']}_lam{lam:+.2f}_gsm8k_train.pt",
                                          weights_only=False)
                        w, b, acc = train_probe(hidden_of(dtr), dtr["meta"], pt)
                        print(f"  [Integrated] {arm} λ{lam:+.2f} probe retrained: val acc {acc*100:.2f}%")
                        cands = [(None, (w, b))]
                for pk, (w, b) in cands:
                    zPe = z(((hidden_of(de) @ w) + b).numpy())
                    for lb in LBS:
                        lab = f"lam{lam:+.2f}," + (f"{pk}," if pk else "") + f"λb={lb}"
                        sweep[lab] = blend_cells_meta(zBe, zPe, lb, de["meta"])
                        src[lab] = (lam, w, b)
            if not sweep:
                print(f"  [skip] integrated '{arm}' ({variant}) -- no edited dump")
                continue
            pick, pres = select(sweep)
            lam, w, b = src[pick]
            lb_i = float(pick.split("=")[1])
            rb2 = None
            p_rb = dump_dir / f"{spec['tag']}_lam{lam:+.2f}_rb2.pt"
            if p_rb.exists():
                drbe = torch.load(p_rb, weights_only=False)
                bl = ((1 - lb_i) * z(drbe["scores"].numpy())
                      + lb_i * z(((hidden_of(drbe) @ w) + b).numpy()))
                rb2 = rb2_canonical(records_from_flat_scores(list(bl), drbe["meta"]))
            add_row(f"[Integrated] {arm}+probe ({variant})", pick, pres, sweep[pick], rb2)

    # ── output ──
    bt = rows[0]["test"]
    print(f"  {'method':<28} {'pick':>22} {'pres':>7} | test80: {'Hard':>6} {'Norm':>6} {'Easy':>6} {'Avg':>6} | {'RB2':>7} {'all9':>6}")
    for r in rows:
        t = r["test"]
        rb2s = f"{r['rb2']*100:6.2f}{r['rb2_note'] or ' '}" if r["rb2"] is not None else "    N/A"
        a9 = f"{r['all9']*100:5.1f}" if r.get("all9") is not None else "    —"
        print(f"  {r['method']:<28} {r['pick']:>22} {r['pres']:>7} |         {t['hard']*100:6.2f} "
              f"{t['normal']*100:6.2f} {t['easy']*100:6.2f} {t['avg']*100:6.2f} | {rb2s} {a9}")
    return {"spec": "unified split20 (rmbench_split_v1; select val20 selection_protocol "
                    "progressive-gate+Hard -- pres 'Y@Npp'=relaxation tol; report test80 "
                    "domain-macro + per-domain; RB2 canonical rb2_metrics; '†'=old-adapter RB2 raw)",
            "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", choices=list(MODELS), default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--objective", choices=["gate", "sg", "avg"], default="gate",
                     help="'gate'=sequential relaxation preservation gate (canonical), 'sg'=val SG-max, "
                          "'avg'=val Avg-max (secondary/appendix use; adds a suffix to the output file)")
    ap.add_argument("--probe-pick", choices=["fixed", "search"], default="fixed",
                    help="fixed=fix the probe to the reported pick (search only λb, shared-sheet convention) / "
                         "search=re-search (α, layer, λb) jointly")
    ap.add_argument("--a6000", action="store_true",
                     help="use only the results/a6000/ tree (A6000-scored results) as the source; "
                          "output is also saved under results/a6000/analysis/")
    args = ap.parse_args()
    global A6000, PROBE_PICK
    A6000 = args.a6000
    PROBE_PICK = args.probe_pick
    models = list(MODELS) if args.all else (args.model or ["fullhs3"])

    split = json.loads(SPLIT_PATH.read_text())
    val_ids, test_ids = split["val_ids"], split["test_ids"]
    for model in models:
        out = run_model(model, val_ids, test_ids, objective=args.objective)
        suffix = "" if args.objective == "gate" else f"_{args.objective}"
        out_dir = (A6000_DIR / "analysis") if args.a6000 else (ROOT / "results/analysis")
        path = out_dir / f"split20_unified_{model}{suffix}.json"
        path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print(f"  ✓ saved: {path}")


if __name__ == "__main__":
    main()
