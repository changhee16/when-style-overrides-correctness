#!/usr/bin/env python
"""Extracts Figure 1's (edit_shift_profiles) per-model numbers into appendix tables.

The only input is the numbers.json left by plot_edit_shift_profiles.py, so
the figure and the table are automatically drawn from the same source. It
produces two tables.

  A. tab:ta_edit_strength     -- per RM x arm: edit route/lambda/realized edit
                                size S, and its ratio to the base margin.
                                The table Figure 1's caption refers to.
  B. tab:ta_shift_profile_rm  -- per RM x arm: the 6 normalized profile values
                                + separation. Figure 1's mean line, broken
                                out per model.

Usage examples:
  python evaluation/benchmark/make_ta_edit_strength_table.py                    # default path
  python evaluation/benchmark/make_ta_edit_strength_table.py --tables A --format md
  python evaluation/benchmark/make_ta_edit_strength_table.py \
      --numbers results/.../numbers.json --out-dir results/.../tables
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

NAMES = {"fullhs3": "HelpSteer3", "fairx": "FsfairX",
         "skywork_qwen": "Skywork-Qwen", "skywork_llama": "Skywork-Llama"}
ARMS = [("corr", "Correctness"), ("style", "Style"), ("cross", "Cross")]
ROUTE_TAG = {"undesired": r"$-\lambda\tau_{und}$",
             "desired": r"$+\lambda\tau_{des}$"}
ROUTE_TAG_MD = {"undesired": "-λτ_und", "desired": "+λτ_des"}
STYLES = ["conc.", "norm.", "md"]


# ---------------------------------------------------------------- numbers prep --
def separation(p):
    """Correct/incorrect separation width of the normalized profile = min(correct) - max(incorrect).
    Positive means every style has correct above incorrect after the edit."""
    return min(p[:3]) - max(p[3:])


def rows_for(d, models):
    """Flattens, per (model, arm), just the values needed for the table."""
    out = []
    for m in models:
        meta = d["models"][m]
        for arm, lab in ARMS:
            r = d["arms"][f"{m}|{arm}"]
            out.append({
                "model": m, "name": NAMES.get(m, m), "arm": arm, "arm_label": lab,
                "route": r["route"], "lam_signed": r["lam_signed"],
                "S": r["S"], "ratio": r["S_over_base_margin"],
                "base_margin": meta["base_margin"], "n": meta["n_prompts"],
                "profile": r["profile"], "sep": separation(r["profile"]),
            })
    return out


# ------------------------------------------------------------------- LaTeX --
NOTE_A = r"""% Definitions (keep alongside this table wherever it is placed, body or appendix)
%   Center prompt p's 6 response scores within the prompt: \tilde s_{p,i}=s_{p,i}-\frac1 6\sum_j s_{p,j}
%   Shift induced by the edit:   \Delta_{p,i}=\tilde s^{edit}_{p,i}-\tilde s^{base}_{p,i}
%   Realized edit size:     S=\sqrt{\frac{1}{6N}\sum_{p,i}\Delta_{p,i}^2}   (RMS, including the per-prompt shift)
%   base margin:        m_{base}=\frac13\sum_{style}(\tilde s^{base}_{correct,style}-\tilde s^{base}_{incorrect,style}), averaged over prompts
%   S/m_{base} reads the edit size in units of that RM's own correct-incorrect gap."""

CAPTION_A = r"""\caption{\textbf{Realized edit strength per RM and task vector.}
$\lambda$ is the coefficient selected on the RM-Bench validation split, signed by
the edit route: the undesired route subtracts the vector
($\theta_0-\lambda\tau_{und}$) and the desired route adds it
($\theta_0+\lambda\tau_{des}$). $S$ is the realized shift magnitude,
$S=\sqrt{\frac{1}{6N}\sum_{p,i}\Delta_{p,i}^{2}}$, where
$\Delta_{p,i}=\tilde{s}^{\mathrm{edit}}_{p,i}-\tilde{s}^{\mathrm{base}}_{p,i}$ is
the change in the prompt-centered score of response $i$ of prompt $p$ over the
$N=%(n)d$ held-out prompts. $m_{base}$ is that RM's own base correct--incorrect
margin, so $S/m_{base}$ expresses the edit size in units of the gap it is meant
to act on. These are the edits drawn in Figure~\ref{fig:edit_shift_profiles}.}
\label{tab:ta_edit_strength}"""

CAPTION_B = r"""\caption{\textbf{Normalized reward-shift profile per RM.}
Per-model version of Figure~\ref{fig:edit_shift_profiles}, whose curves are the
column-wise mean of these rows. Each entry is
$p_i=\bar{\Delta}_i/u$ with $\bar{\Delta}_i$ the held-out mean of the
prompt-centered shift of response $i$ and $u=\sqrt{\frac16\sum_i\bar{\Delta}_i^2}$
the RMS of that RM's own six values, which puts RMs with different reward scales
and edit strengths on one axis. Because of the prompt centering the six raw
shifts sum to zero, so an edit redistributes reward rather than adding to all
responses. \emph{sep.}\ is
$\min_{style} p_{correct,style}-\max_{style} p_{incorrect,style}$: positive means
every correct response ends up above every incorrect one. Correctness TA is the
only arm with a positive separation, and it is negative only for Skywork-Llama,
whose preservation constraint admits a very small correctness edit
($S/m_{base}=%(llama)s$ in Table~\ref{tab:ta_edit_strength}).}
\label{tab:ta_shift_profile_rm}"""

NOTE_B = r"""% Definitions
%   \bar\Delta_i = held-out-prompt-averaged, prompt-centered shift (raw_profile)
%   u = \sqrt{\frac16\sum_i \bar\Delta_i^2}  (RMS of that RM/arm's own 6 values)
%   p_i = \bar\Delta_i / u                    (the value shown in the table, profile)
%   sep. = \min_{style} p_{correct,style} - \max_{style} p_{incorrect,style}
%   the mean row = average over the 4 RMs = the line drawn in Figure 1"""


def tex_table_a(rows, models):
    L = [r"\begin{table}[t]", r"\centering", r"\small",
         r"\begin{tabular}{llrrr}", r"\toprule",
         r"RM & Edit & $\lambda$ & $S$ & $S/m_{base}$ \\", r"\midrule"]
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        L.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{rs[0]['name']}}} "
                 rf"($m_{{base}}={rs[0]['base_margin']:.2f}$)}} \\")
        for r in rs:
            L.append(f"\\quad {r['arm_label']} & {ROUTE_TAG[r['route']]} & "
                     f"{r['lam_signed']:+.2f} & {r['S']:.2f} & "
                     f"{100 * r['ratio']:.1f}\\% \\\\")
        if m != models[-1]:
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}",
          CAPTION_A % {"n": rows[0]["n"]}, r"\end{table}", "", NOTE_A]
    return "\n".join(L)


def tex_table_b(rows, models):
    llama = next((f"{100 * r['ratio']:.1f}\\%" for r in rows
                  if r["model"] == "skywork_llama" and r["arm"] == "corr"), "n/a")
    L = [r"\begin{table*}[t]", r"\centering", r"\small",
         r"\begin{tabular}{ll rrr rrr r}", r"\toprule",
         r"& & \multicolumn{3}{c}{correct} & \multicolumn{3}{c}{incorrect} & \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"RM & Edit & conc. & norm. & md & conc. & norm. & md & sep. \\",
         r"\midrule"]
    for m in models:
        for k, r in enumerate([x for x in rows if x["model"] == m]):
            head = r["name"] if k == 0 else ""
            vals = " & ".join(f"{v:+.2f}" for v in r["profile"])
            L.append(f"{head} & {r['arm_label']} & {vals} & {r['sep']:+.2f} \\\\")
        L.append(r"\addlinespace")
    L.append(r"\midrule")
    for arm, lab in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        mu = [sum(r["profile"][i] for r in rs) / len(rs) for i in range(6)]
        vals = " & ".join(f"{v:+.2f}" for v in mu)
        L.append(f"\\textit{{mean}} & {lab} & {vals} & {separation(mu):+.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          CAPTION_B % {"llama": llama}, r"\end{table*}", "", NOTE_B]
    return "\n".join(L)


# ---------------------------------------------------------------- markdown --
def md_tables(rows, models):
    L = ["### A. Realized edit strength (tab:ta_edit_strength)", "",
         "| RM | m_base | Edit | route | λ | S | S/m_base |",
         "|---|---:|---|---|---:|---:|---:|"]
    for m in models:
        for k, r in enumerate([x for x in rows if x["model"] == m]):
            L.append(f"| {r['name'] if k == 0 else ''} | "
                     f"{r['base_margin']:.2f} | {r['arm_label']} | "
                     f"{ROUTE_TAG_MD[r['route']]} | {r['lam_signed']:+.2f} | "
                     f"{r['S']:.2f} | {100 * r['ratio']:.1f}% |")
    L += ["", "S = sqrt(mean over prompts×6 responses of Δ²), "
          "Δ = prompt-centered (edited − base); "
          "m_base = base correct−incorrect margin of that RM.", "",
          "### B. Normalized shift profile (tab:ta_shift_profile_rm)", "",
          "| RM | Edit | " + " | ".join(f"correct {s}" for s in STYLES) + " | "
          + " | ".join(f"incorrect {s}" for s in STYLES) + " | sep. |",
          "|---|---|" + "---:|" * 7]
    for m in models:
        for k, r in enumerate([x for x in rows if x["model"] == m]):
            vals = " | ".join(f"{v:+.2f}" for v in r["profile"])
            L.append(f"| {r['name'] if k == 0 else ''} | {r['arm_label']} | "
                     f"{vals} | {r['sep']:+.2f} |")
    for arm, lab in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        mu = [sum(r["profile"][i] for r in rs) / len(rs) for i in range(6)]
        vals = " | ".join(f"{v:+.2f}" for v in mu)
        L.append(f"| **mean (Fig. 1)** | {lab} | {vals} | {separation(mu):+.2f} |")
    L += ["", "p_i = mean shift / RMS of that RM's own six mean shifts; "
          "sep. = min(correct) − max(incorrect).", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--numbers", default=str(
        ROOT / "results/a6000/analysis/figs/edit_shift_profiles/numbers.json"),
        help="numbers.json left by plot_edit_shift_profiles.py")
    ap.add_argument("--out-dir", default=None,
                    help="default = same folder as numbers.json")
    ap.add_argument("--out-name", default="ta_edit_strength")
    ap.add_argument("--models", nargs="+",
                    default=["fullhs3", "fairx", "skywork_qwen", "skywork_llama"])
    ap.add_argument("--tables", default="AB", choices=["A", "B", "AB"])
    ap.add_argument("--format", default="both", choices=["tex", "md", "both"])
    args = ap.parse_args()

    src = Path(args.numbers)
    d = json.loads(src.read_text())
    out_dir = Path(args.out_dir) if args.out_dir else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = rows_for(d, args.models)

    head = (f"% Generated by: python evaluation/benchmark/make_ta_edit_strength_table.py "
            f"--numbers {args.numbers}\n% Numbers source: {src}\n"
            f"% agg={d['_spec']['agg']} route={d['_spec']['route']} "
            f"norm={d['_spec']['norm']}\n")
    if args.format in ("tex", "both"):
        parts = ([tex_table_a(rows, args.models)] if "A" in args.tables else []) + \
                ([tex_table_b(rows, args.models)] if "B" in args.tables else [])
        p = out_dir / f"{args.out_name}.tex"
        p.write_text(head + "\n\n".join(parts) + "\n")
        print(f"✓ tex → {p}")
    if args.format in ("md", "both"):
        p = out_dir / f"{args.out_name}.md"
        p.write_text(md_tables(rows, args.models) + "\n")
        print(f"✓ md  → {p}")

    for r in rows:
        print(f"[{r['name']:>13s}] {r['arm_label']:11s} {r['route']:9s} "
              f"λ={r['lam_signed']:+.2f} S={r['S']:.3f} "
              f"S/m={100 * r['ratio']:5.1f}%  sep={r['sep']:+.2f}")


if __name__ == "__main__":
    main()
