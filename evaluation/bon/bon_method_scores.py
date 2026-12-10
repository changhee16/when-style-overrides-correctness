#!/usr/bin/env python3
"""Computes the BoN 5-method (Base RM / Probe only / Base+probe blend /
Correctness TA / TA+probe ensemble) scores -- unified into the single
z-normalization/blend formula shared by bon_5method_table.py and
bon_ultrafeedback_judge_eval.py, to prevent the two from drifting onto
different formulas by accident.
"""
import numpy as np


def z(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / x.std()


def compute_method_scores(ids, scored, scored_blend, scored_corr, corr_tag,
                           lam_blend, lam_ta_ensemble,
                           lens=None, lp_alphas=(), lwr_alphas=(),
                           lwr_frac=1.0, lwr_fit_n=20000, lwr_seed=0):
    """Returns {method_name: {id: np.array[N]}} for all 5 canonical methods.

    scored       : default output of bon_gsm8k_score.py (raw_RB, raw_pT=standalone probe)
    scored_blend : output of bon_gsm8k_score.py --probe <blend-layer probe> (raw_pT=blend probe)
    scored_corr  : output of bon_gsm8k_score_orth_variants.py (scores[corr_tag])
    """
    zR_flat = z([x for i in ids for x in scored[i]["raw_RB"]])
    zP_sa_flat = z([x for i in ids for x in scored[i]["raw_pT"]])
    zP_bl_flat = z([x for i in ids for x in scored_blend[i]["raw_pT"]])
    zTA_flat = z([x for i in ids for x in scored_corr[i]["scores"][corr_tag]])

    def unflatten(flat):
        out, k = {}, 0
        for i in ids:
            n = len(scored[i]["raw_RB"])
            out[i] = flat[k:k + n]
            k += n
        return out

    zR_b = unflatten(zR_flat)
    zP_sa = unflatten(zP_sa_flat)
    zP_bl = unflatten(zP_bl_flat)
    zTA = unflatten(zTA_flat)

    blend, ta_ens = {}, {}
    for i in ids:
        r, p_sa, p_bl, ta = (np.asarray(zR_b[i]), np.asarray(zP_sa[i]),
                             np.asarray(zP_bl[i]), np.asarray(zTA[i]))
        blend[i] = (1 - lam_blend) * r + lam_blend * p_bl
        ta_ens[i] = ta - lam_ta_ensemble * (ta - p_bl)

    out = {
        "base": zR_b,
        "probe": zP_sa,
        "blend": blend,
        "corr": zTA,
        "ta_ensemble": ta_ens,
    }

    # ---- published length-debiasing baselines -------------------------------
    # Both are defined on the RAW reward, not on a z-score, so they subtract from
    # the unnormalised base RM score and only then get z-scored (z is monotone
    # and global, so it cannot change a within-prompt argmax; it is applied only
    # to keep every method on one scale).
    #   Length Penalty : r - alpha * len_chars
    #   RC-LWR         : r - alpha * LOWESS(r | len_chars), official-style fit on
    #                    the unlabeled target pool itself
    if lens is not None and (lp_alphas or lwr_alphas):
        raw_flat = np.asarray([x for i in ids for x in scored[i]["raw_RB"]], dtype=np.float64)
        len_flat = np.asarray([x for i in ids for x in lens[i]], dtype=np.float64)
        if len(raw_flat) != len(len_flat):
            raise ValueError("raw_RB and len_chars lengths differ")

        def tag(a):
            return f"{a}".replace(".", "p").replace("-", "m")

        for a in lp_alphas:
            out[f"lp_a{tag(a)}"] = unflatten(z(raw_flat - a * len_flat))
        if lwr_alphas:
            import statsmodels.api as sm
            rng = np.random.RandomState(lwr_seed)
            k = min(lwr_fit_n, len(raw_flat))
            sel = rng.choice(len(raw_flat), k, replace=False)
            # frac=1.0 over the full pool is not tractable, so fit on a seeded
            # subsample; the curve is smooth in length so this is stable
            curve = sm.nonparametric.lowess(raw_flat[sel], len_flat[sel],
                                            frac=lwr_frac, return_sorted=True)
            pos = np.clip(np.searchsorted(curve[:, 0], len_flat, side="left"),
                          0, len(curve) - 1)
            bias_hat = curve[pos, 1]
            for a in lwr_alphas:
                out[f"lwr_a{tag(a)}"] = unflatten(z(raw_flat - a * bias_hat))
    return out
