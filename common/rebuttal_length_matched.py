#!/usr/bin/env python3
"""Frozen-operating-point, response-character-matched RM-Bench/RB2 analysis.

CPU only; no selection, training, inference, downloads, or subset normalization.
Run from the repository root: python common/rebuttal_length_matched.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.rb2_metrics import per_subset_accuracy_by_group
from common.selection_protocol import macro_on, prompt_cells

METHODS = ("base", "ta", "base_probe", "ta_probe")
LABELS = ("Base", "Correctness TA", "Base+Probe*", "TA+Probe")
SOURCES = {}


def record_source(path):
    path = Path(path)
    key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    if key not in SOURCES:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        SOURCES[key] = {"sha256": h.hexdigest(), "bytes": path.stat().st_size}
    return path


def read_json(path):
    return json.loads(record_source(path).read_text())


def read_rows(path):
    # JSON strings may contain literal U+2028/U+2029; str.splitlines splits those.
    with record_source(path).open() as f:
        return [json.loads(s) for s in f if s.strip()]


def row_key(row, bench):
    return (row["domain"] if bench == "rmbench" else row["subset"], str(row["id"]))


def index_rows(rows, bench):
    out = {}
    for row in rows:
        key = row_key(row, bench)
        if key in out:
            raise ValueError(f"Duplicate {bench} key {key}")
        out[key] = row
    return out


def score_rows(path, tag, data, bench):
    rows = index_rows([r for r in read_rows(path) if r["method"] == tag], bench)
    if rows.keys() != data.keys():
        raise ValueError(f"Incomplete or extra coverage: {path}, {tag}")
    out = {}
    for key, r in rows.items():
        d = data[key]
        values = r["score_chosen"] + r["score_rejected"] if bench == "rmbench" else r["scores"]
        if bench == "rb2" and r["num_correct"] != len(d["chosen"]):
            raise ValueError(f"Chosen-count mismatch {key}")
        a = np.asarray(values)
        if len(a) != len(d["chosen"]) + len(d["rejected"]) or not np.isfinite(a).all():
            raise ValueError(f"Invalid scores {key}")
        out[key] = a
    return out


def unpack_flat(flat, meta, data, bench):
    out = {k: np.full(len(r["chosen"]) + len(r["rejected"]), np.nan) for k, r in data.items()}
    if len(flat) != len(meta):
        raise ValueError("Flat/meta length mismatch")
    for value, m in zip(flat, meta):
        key = row_key(m, bench)
        nc = len(data[key]["chosen"])
        if bench == "rmbench":
            if m["role"] not in ("chosen", "rejected"):
                raise ValueError("Unknown response role")
            idx = m["ri"] + (nc if m["role"] == "rejected" else 0)
        else:
            if m["n_chosen"] != nc:
                raise ValueError("Metadata chosen-count mismatch")
            idx = m["ri"]
        if np.isfinite(out[key][idx]):
            raise ValueError(f"Duplicate response {key}/{idx}")
        out[key][idx] = value
    if any(not np.isfinite(a).all() for a in out.values()):
        raise ValueError("Missing or nonfinite flat scores")
    return out


def z(x):
    if not np.isfinite(x).all() or x.std() <= 0:
        raise ValueError("Invalid normalization inputs")
    return (x - x.mean()) / x.std()


def model_scores(model, datasets, ensemble):
    """Preserve historical benchmark-level z; audit paper reproduction separately."""
    key = model["id"]
    uni = read_json(ROOT / f"results/a6000/analysis/split20_unified_{key}.json")
    bp = next(r for r in uni["rows"] if r["method"] == "Probe blend")
    lb = float(bp["pick"].split("λb=")[1])
    ens = [r for r in ensemble[model["ensemble_group"]]
           if r["model"] == key and r["arm"] == "corr" and r["ta_pick"] == model["ta_tag"]]
    if len(ens) != 1:
        raise ValueError("Ambiguous frozen ensemble selection")
    ens = ens[0]
    alpha, layer = ens["probe"]["alpha"], ens["probe"]["layer"]
    # Validate that base blend uses the same frozen probe as the ensemble.
    alpha_value = float(alpha.removeprefix("alpha_").replace("p", "."))
    match = re.fullmatch(r"α([\d.]+),L(\d+),λb=([\d.]+)", bp["pick"])
    if not match or float(match[1]) != alpha_value or int(match[2]) != layer:
        raise ValueError("Probe configuration mismatch")
    probe_path = ROOT / f"artifacts/probes/{key}/{alpha}/probes/layer_{layer}.pt"
    p = torch.load(record_source(probe_path), map_location="cpu", weights_only=False)
    w, b = p["weight"].float().squeeze(0), float(p["bias"])
    result, norms, checks = {}, {}, {}
    pe = ROOT / "results/a6000/projection_eval"
    for bench, data in datasets.items():
        suffix = "rmbench_rmbench" if bench == "rmbench" else "rb2_rb2"
        base = score_rows(pe / f"{key}_cross_orth_svd_base_{suffix}.raw.jsonl", "base", data, bench)
        ta = score_rows(pe / f"{model['ta_stem']}_corr_{suffix}.raw.jsonl", model["ta_tag"], data, bench)
        dump_path = ROOT / f"results/a6000/probe_hidden/{key}/{key}_L{layer}_base_{bench}.pt"
        d = torch.load(record_source(dump_path), map_location="cpu", weights_only=False)
        raw_p = (d["hidden"].float() @ w + b).numpy()
        raw_b = d["scores"].numpy()
        raw_t = np.array([ta[row_key(m, bench)][m["ri"] +
                         (len(data[row_key(m, bench)]["chosen"]) if bench == "rmbench" and m["role"] == "rejected" else 0)]
                          for m in d["meta"]])
        zp, zb, zt = z(raw_p), z(raw_b), z(raw_t)
        norms[bench] = {name: {"mean": float(a.mean()), "std_ddof0": float(a.std()), "n": len(a)}
                        for name, a in [("probe", raw_p), ("base_dump", raw_b), ("ta", raw_t)]}
        bp_scores = unpack_flat((1 - lb) * zb + lb * zp, d["meta"], data, bench)
        if bench == "rb2":
            # Published Base+Probe RB2 has explicit response scores: use them.
            saved = index_rows(read_rows(ROOT / f"historical/{key}_rewardbench2_probe_fusion.raw.jsonl"), bench)
            if saved.keys() != data.keys():
                raise ValueError("Incomplete historical RB2 fusion")
            bp_scores = {}
            for k, r in saved.items():
                if r["num_correct"] != len(data[k]["chosen"]):
                    raise ValueError("Historical fusion chosen-count mismatch")
                a = np.asarray(r["global_scores"])
                if len(a) != len(base[k]) or not np.isfinite(a).all():
                    raise ValueError("Invalid historical fusion scores")
                bp_scores[k] = a
        ep = unpack_flat((1 - ens["lb"]) * zt + ens["lb"] * zp, d["meta"], data, bench)
        result[bench] = {"base": base, "ta": ta, "base_probe": bp_scores, "ta_probe": ep}
        checks[bench] = {"base_dump_max_abs_difference": max(float(np.max(np.abs(v - base[k])))
                           for k, v in unpack_flat(raw_b, d["meta"], data, bench).items())}
    return result, {"ta_direction": model["direction"], "ta_tag": model["ta_tag"],
                    "base_probe_pick": bp["pick"], "ta_probe_lambda": ens["lb"],
                    "normalization": "full benchmark before filtering (historical implementation)",
                    "normalization_statistics": norms, "checks": checks}


def make_pairs(data, bench, test_ids=None):
    # Group identical prompt strings, and explicitly link Ties ref/tied records.
    parent = {k: k for k in data}
    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    def union(a, b):
        parent[find(a)] = find(b)
    seen = {}
    for k, r in data.items():
        h = hashlib.sha256(r["prompt"].encode()).hexdigest()
        if h in seen:
            union(k, seen[h])
        seen[h] = k
        if bench == "rb2" and k[0] == "Ties":
            other = ("Ties", ("ref:" if k[1].startswith("tied:") else "tied:") + k[1].split(":")[1])
            if other not in data:
                raise ValueError("Unpaired Ties record")
            union(k, other)
    pairs = []
    for k, r in sorted(data.items()):
        if test_ids is not None and r["id"] not in test_ids:
            continue
        nc = len(r["chosen"])
        for i, chosen in enumerate(r["chosen"]):
            for j, rejected in enumerate(r["rejected"]):
                lc, lr = len(chosen), len(rejected)
                if not min(lc, lr):
                    raise ValueError(f"Empty response {k}")
                pairs.append({"group": k[0], "id": k[1], "cluster": "|".join(find(k)),
                              "chosen_index": i, "rejected_index": nc + j,
                              "chosen_chars": lc, "rejected_chars": lr,
                              "ratio": max(lc, lr) / min(lc, lr), "char_gap": lc - lr,
                              "difficulty": ("hard" if j > i else "easy" if j < i else "normal") if bench == "rmbench" else "na",
                              "styles": f"{i}:{j}" if bench == "rmbench" else "na"})
    return pairs


def pair_margins(pairs, scores):
    return np.array([[scores[m][(p["group"], p["id"])][p["chosen_index"]] -
                      scores[m][(p["group"], p["id"])][p["rejected_index"]]
                      for m in METHODS] for p in pairs])


def summarize(pairs, margins, mask, n_boot, seed):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return {"n_pairs": 0, "n_prompts": 0, "groups": [], "methods": {}}
    chosen = [pairs[i] for i in idx]
    win = (margins[idx] > 0).astype(float)  # strict ties are failures for every method
    groups = sorted({p["group"] for p in chosen})
    clusters = sorted({p["cluster"] for p in chosen})
    ci = {c: i for i, c in enumerate(clusters)}
    gi = {g: i for i, g in enumerate(groups)}
    totals = np.zeros((len(clusters), len(groups)))
    wins = np.zeros((len(clusters), len(groups), len(METHODS)))
    for p, v in zip(chosen, win):
        i, g = ci[p["cluster"]], gi[p["group"]]
        totals[i, g] += 1
        wins[i, g] += v
    macro = (wins.sum(0) / totals.sum(0)[:, None]).mean(0)
    # One shared prompt resample for all methods and domains, preserving cross-domain duplicates.
    boot = []
    rng = np.random.default_rng(seed)
    for start in range(0, n_boot, 200):
        weights = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)),
                                  size=min(200, n_boot - start))
        den = weights @ totals
        valid = (den > 0).all(1)
        num = (weights @ wins.reshape(len(clusters), -1)).reshape(-1, len(groups), len(METHODS))
        boot.append((num[valid] / den[valid, :, None]).mean(1))
    samples = np.concatenate(boot)
    out = {"n_pairs": len(chosen), "n_prompts": len(clusters),
           "n_records": len({(p['group'], p['id']) for p in chosen}), "groups": groups,
           "bootstrap_valid": len(samples), "bootstrap_requested": n_boot,
           "chosen_shorter": sum(p["char_gap"] < 0 for p in chosen),
           "equal_length": sum(p["char_gap"] == 0 for p in chosen),
           "chosen_longer": sum(p["char_gap"] > 0 for p in chosen),
           "abs_char_gap_median": float(np.median([abs(p["char_gap"]) for p in chosen])),
           "abs_char_gap_max": max(abs(p["char_gap"]) for p in chosen),
           "difficulty_counts": dict(Counter(p["difficulty"] for p in chosen)),
           "style_counts": dict(Counter(p["styles"] for p in chosen)), "methods": {}}
    for j, method in enumerate(METHODS):
        delta = samples[:, j] - samples[:, 0]
        out["methods"][method] = {"macro_accuracy": float(macro[j]), "micro_accuracy": float(win[:, j].mean()),
             "delta_pp": float(100 * (macro[j] - macro[0])),
             "delta_ci95_pp": (100 * np.quantile(delta, [.025, .975])).tolist(),
             "accuracy_ci95": np.quantile(samples[:, j], [.025, .975]).tolist(),
             "fixed_pairs": int(((win[:, 0] == 0) & (win[:, j] == 1)).sum()),
             "broken_pairs": int(((win[:, 0] == 1) & (win[:, j] == 0)).sum()),
             "score_ties": int((margins[idx, j] == 0).sum())}
    return out


def full_metrics(scores, data, bench, test_ids):
    if bench == "rmbench":
        cells = {k[1]: (k[0], prompt_cells(v[:3], v[3:])) for k, v in scores.items()}
        return macro_on(cells, sorted(test_ids))
    rows = [{"id": k[1], "subset": k[0], "num_correct": len(data[k]["chosen"]), "scores": v.tolist()}
            for k, v in scores.items()]
    subs = per_subset_accuracy_by_group(rows, lambda _: 0)[0]
    return {"rb2": float(np.mean(list(subs.values())))}


def write_report(out, result):
    lines = ["# Length-matched frozen-intervention evaluation", "",
       "Response length = Python `len(response)` (Unicode characters, including whitespace/Markdown; prompt excluded). "
       "Primary threshold: max(chosen length, rejected length) / min(lengths) <= 1.10. "
       "All difficulty levels are eligible. RM-Bench uses the original 1,061 test prompts; validation IDs are excluded.", "",
       "Accuracy = strict chosen score > rejected score (score ties count as failures). "
       "Main estimate is equal-weight domain/subset macro of retained pair accuracies; micro is also saved. "
       "RM-Bench pooled-difficulty macro is not the equal-difficulty macro once filtering changes cell counts. "
       "RB2 enumerates chosen × rejected pairs, including Ties correctness comparisons, and is NOT the official best-of-4/weighted-Ties score. "
       "Ties correct–correct comparisons are excluded; ref/tied duplicate comparisons remain separate benchmark records, "
       "but share a bootstrap prompt cluster. A five-standard-subset analysis is supplied separately.", "",
       f"Paired prompt-cluster percentile bootstrap: {result['bootstrap']} resamples, seed {result['seed']}. "
       "Identical prompt strings and Ties ref/tied IDs are clustered. All methods use identical masks/resamples. "
       "CIs quantify evaluation-sample uncertainty, not training-seed variance; exploratory comparisons are not multiplicity-adjusted.", "",
       "Frozen TA direction/strength, probe layer/artifact and blend weights come from historical selections. "
       "No tuning on matched pairs. Historical full-benchmark z statistics are retained before filtering; "
       "they are not validation-only calibration. RB2 Base+Probe directly uses archived global_scores. "
       "*RM-Bench Base+Probe is reconstructed from the selected per-layer dump and has known differences from the published table. "
       "See the reproduction audit below; do not describe those rows as exact paper-score reproduction.", ""]
    for bench in ("rmbench", "rb2"):
        lines += [f"## {bench}: ratio <= 1.10, all difficulties", "",
                  "| Model | Pairs / prompts | Base % | TA % (Δ pp; 95% CI) | Base+Probe* % (Δ pp; 95% CI) | TA+Probe % (Δ pp; 95% CI) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for model, obj in result["models"].items():
            s = obj["analyses"][bench]["ratio_1.10/all"]
            cells = []
            for method in METHODS:
                r = s["methods"][method]
                text = f"{100*r['macro_accuracy']:.2f}"
                if method != "base":
                    lo, hi = r["delta_ci95_pp"]
                    text += f" ({r['delta_pp']:+.2f}; [{lo:+.2f}, {hi:+.2f}])"
                cells.append(text)
            lines.append(f"| {obj['label']} | {s['n_pairs']} / {s['n_prompts']} | " + " | ".join(cells) + " |")
        lines += [""]
    lines += ["## Domain/subset breakdown at 1.10", "",
              "| Benchmark | Model | Group | Pairs / prompts | Base % | TA Δ pp | Base+Probe* Δ pp | TA+Probe Δ pp |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for obj in result["models"].values():
        for bench, analyses in obj["analyses"].items():
            for name, s in analyses.items():
                if not name.startswith("ratio_1.10/group:"):
                    continue
                vals = [f"{s['methods']['base']['macro_accuracy']*100:.2f}"] + [f"{s['methods'][m]['delta_pp']:+.2f}" for m in METHODS[1:]]
                lines.append(f"| {bench} | {obj['label']} | {name.split(':')[1]} | {s['n_pairs']} / {s['n_prompts']} | " + " | ".join(vals) + " |")
    lines += ["", "## Threshold and composition sensitivity", "",
              "| Benchmark | Model | Analysis | Pairs / prompts | Base % | TA Δ pp | Base+Probe* Δ pp | TA+Probe Δ pp |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for obj in result["models"].values():
        for bench, analyses in obj["analyses"].items():
            for name, s in analyses.items():
                if "/group:" in name or not s["n_pairs"]:
                    continue
                vals = [f"{s['methods']['base']['macro_accuracy']*100:.2f}"] + [f"{s['methods'][m]['delta_pp']:+.2f}" for m in METHODS[1:]]
                lines.append(f"| {bench} | {obj['label']} | {name} | {s['n_pairs']} / {s['n_prompts']} | " + " | ".join(vals) + " |")
    lines += ["", "## Unfiltered paper-score reproduction audit", "",
              "Differences below are recomputed minus published rounded values (pp). Base/TA/TA+Probe must match within 0.011 pp; "
              "Base+Probe is reported explicitly even when it differs.", "",
              "| Model | Method | Easy Δ | Normal Δ | Hard Δ | Avg Δ | Official RB2 Δ |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for obj in result["models"].values():
        for method, audit in obj["reproduction"].items():
            lines.append(f"| {obj['label']} | {method} | " + " | ".join(f"{audit['difference_pp'][k]:+.4f}" for k in ("easy", "normal", "hard", "avg", "rb2")) + " |")
    lines += ["", "## Interpretation", "",
       "This analysis tests whether gains persist among responses with similar character length. "
       "It does not establish that semantic correctness is isolated: residual character/token length, formatting, content and selection effects remain. "
       "Raw reward margins are exported for audit but are not comparable in scale across interventions. "
       "Report decreases and intervals crossing zero alongside gains. All per-domain intervals, length-sign counts, "
       "difficulty/style composition, fixed/broken counts and normalization statistics are in results.json and summary.csv.", "",
       "Reproduce: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python common/rebuttal_length_matched.py`", ""]
    (out / "RESULTS.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=ROOT / "results/rebuttal_length_matched")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261029)
    args = ap.parse_args()
    if args.bootstrap < 100:
        ap.error("--bootstrap must be at least 100")
    torch.set_num_threads(1)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_json(ROOT / "configs/paper/aaai2027/table1_sources.json")
    split = read_json(ROOT / manifest["split"])
    test_ids, val_ids = set(split["test_ids"]), set(split["val_ids"])
    assert len(test_ids) == 1061 and len(val_ids) == 266 and not test_ids & val_ids
    datasets = {b: index_rows(read_rows(ROOT / f"results/cirm/global_clean_seed0_20260917/{b}.jsonl"), b)
                for b in ("rmbench", "rb2")}
    assert {k[1] for k in datasets["rmbench"]} == test_ids | val_ids
    assert len(datasets["rb2"]) == 1865
    ensemble = read_json(ROOT / "results/a6000/analysis/probe_combined.json")
    with record_source(ROOT / manifest["reference"]).open() as f:
        reference = {(r["model"], r["method"]): r for r in csv.DictReader(f)}
    pairs = {b: make_pairs(d, b, test_ids if b == "rmbench" else None) for b, d in datasets.items()}
    result = {"bootstrap": args.bootstrap, "seed": args.seed, "models": {}, "coverage": {}}
    summary = []
    for bench, ps in pairs.items():
        result["coverage"][bench] = {"unfiltered_pairs": len(ps), "exact_length_pairs": sum(p['ratio'] == 1 for p in ps)}
        with (out / f"{bench}_pair_manifest.jsonl").open("w") as f:
            for p in ps:
                f.write(json.dumps(p) + "\n")
    for model in manifest["models"]:
        key = model["id"]
        print(f"Loading frozen scores: {key}", flush=True)
        scores, config = model_scores(model, datasets, ensemble)
        obj = {"label": model["label"], "configuration": config, "reproduction": {}, "analyses": {}}
        for method in METHODS:
            full = {**full_metrics(scores["rmbench"][method], datasets["rmbench"], "rmbench", test_ids),
                    **full_metrics(scores["rb2"][method], datasets["rb2"], "rb2", test_ids)}
            diff = {k: 100*v - float(reference[key, method][k]) for k, v in full.items()}
            if method != "base_probe" and max(abs(v) for v in diff.values()) > .011:
                raise ValueError(f"Paper reproduction failed {key}/{method}: {diff}")
            obj["reproduction"][method] = {"recomputed": full, "difference_pp": diff}
        for bench, ps in pairs.items():
            margins = pair_margins(ps, scores[bench])
            with (out / f"{key}_{bench}_pair_scores.csv").open("w") as f:
                writer = csv.writer(f)
                writer.writerow(["pair_index", *[m + "_margin" for m in METHODS]])
                writer.writerows((i, *row) for i, row in enumerate(margins))
            ratio = np.array([p["ratio"] for p in ps])
            masks = {"unfiltered/all": np.ones(len(ps), dtype=bool)}
            for threshold in (1.05, 1.10, 1.20):
                masks[f"ratio_{threshold:.2f}/all"] = ratio <= threshold
            matched = ratio <= 1.10
            for group in sorted({p["group"] for p in ps}):
                masks[f"ratio_1.10/group:{group}"] = matched & np.array([p["group"] == group for p in ps])
            if bench == "rmbench":
                for difficulty in ("easy", "normal", "hard"):
                    masks[f"ratio_1.10/{difficulty}"] = matched & np.array([p["difficulty"] == difficulty for p in ps])
                masks["ratio_1.10/non_math"] = matched & np.array([p["group"] != "math" for p in ps])
            else:
                masks["ratio_1.10/standard5"] = matched & np.array([p["group"] != "Ties" for p in ps])
            for label, sign in (("chosen_shorter", -1), ("equal_length", 0), ("chosen_longer", 1)):
                masks[f"ratio_1.10/{label}"] = matched & np.array([np.sign(p["char_gap"]) == sign for p in ps])
            obj["analyses"][bench] = {}
            for name, mask in masks.items():
                s = summarize(ps, margins, mask, args.bootstrap, args.seed)
                obj["analyses"][bench][name] = s
                for method, values in s["methods"].items():
                    summary.append({"model": key, "benchmark": bench, "analysis": name, "method": method,
                                    "n_pairs": s["n_pairs"], "n_prompts": s["n_prompts"],
                                    "macro_accuracy_pct": 100 * values["macro_accuracy"],
                                    "micro_accuracy_pct": 100 * values["micro_accuracy"], "delta_pp": values["delta_pp"],
                                    "ci95_low_pp": values["delta_ci95_pp"][0], "ci95_high_pp": values["delta_ci95_pp"][1],
                                    "fixed_pairs": values["fixed_pairs"], "broken_pairs": values["broken_pairs"]})
            print(key, bench, obj["analyses"][bench]["ratio_1.10/all"]["n_pairs"],
                  {m: round(v["delta_pp"], 3) for m, v in obj["analyses"][bench]["ratio_1.10/all"]["methods"].items()}, flush=True)
        result["models"][key] = obj
    record_source(Path(__file__))
    for source in ("common/rb2_metrics.py", "common/selection_protocol.py"):
        record_source(ROOT / source)
    result["sources"] = SOURCES
    result["versions"] = {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__}
    (out / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    with (out / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    write_report(out, result)
    print(out / "RESULTS.md", flush=True)


if __name__ == "__main__":
    main()
