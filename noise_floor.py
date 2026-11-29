#!/usr/bin/env python3
"""Noise floor for the construct-level 'responsive' stratum: calls per NTP construct.

Null hypothesis at construct level: the construct behaves like a non-targeting perturbation (NTP).
The number of DE calls (dualFDR < 0.05) in NTPs gives the null distribution of the call count; the
threshold is its (1 - alpha) quantile, rounded up to an integer rule `calls >= tau`.

The published dualFDR matrix does not contain the NTP columns, so dualFDR is rebuilt from the
EmpirDE-corrected Wald z (two-sided normal p; BH down each construct, BH across all conditions per gene;
dualFDR = max of the two). The untested mask is approximated: a readout that is NaN in more than half
of the real constructs is treated as untested for the NTPs as well.

    python noise_floor.py              # NTP counts, thresholds, bootstrap, rule size on real constructs
    python noise_floor.py --validate   # also rebuild dualFDR for the real constructs and compare with the file

Output: results/noise_floor/{ntp_counts.csv, summary.json}. See NOISE_FLOOR.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from eval_protocol import DATA, read_matrix

PRE = DATA / "z_post_publication_normalized_wald_mat_full_matrix.pre_RNAi_WBID.csv.gz"   # 1109 construct-keyed columns
FDR = DATA / "z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz"                      # 1013 real constructs
WALD = DATA / "z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz"
NTP_TAGS = ("SHORT", "VECTORLIKE", "RCBVECTOR")   # Sanger-confirmed non-targeting clones
ALPHAS = (0.10, 0.05, 0.01)
MASK_NAN_FRAC = 0.5


def bh(p):
    """Benjamini-Hochberg down each column; NaN = not tested."""
    out = np.full_like(p, np.nan)
    for j in range(p.shape[1]):
        c = p[:, j]
        k = ~np.isnan(c)
        v = c[k]
        o = np.argsort(v)
        r = v[o] * len(v) / np.arange(1, len(v) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        q = np.empty(len(v))
        q[o] = np.minimum(r, 1.0)
        out[k, j] = q
    return out


def dual_fdr(z, untested):
    p = 2 * stats.norm.sf(np.abs(z))
    p[untested] = np.nan
    return np.fmax(bh(p), bh(p.T).T)          # column-wise and row-wise, worst case


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate", action="store_true", help="compare the rebuilt dualFDR with the file on the real constructs")
    ap.add_argument("--out", type=Path, default=Path("results/noise_floor"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    _, ro_f, F = read_matrix(FDR)                  # (readouts, 1013)
    nan_frac = np.isnan(F).mean(1)
    calls_real = (F < 0.05).sum(0)

    keys, ro_p, Z = read_matrix(PRE)
    assert ro_p == ro_f, "readout order differs"
    is_ntp = np.array([any(t in str(k) for t in NTP_TAGS) for k in keys])
    untested = np.zeros(Z.shape, bool)
    untested[nan_frac > MASK_NAN_FRAC, :] = True
    app = dual_fdr(Z, untested)
    ntp_calls = np.array([int(np.nansum(app[:, j] < 0.05)) for j in np.where(is_ntp)[0]])
    ntp_ids = [str(k) for k in np.array(keys)[is_ntp]]

    srt = np.sort(ntp_calls)
    rng = np.random.default_rng(a.seed)
    table = []
    for al in ALPHAS:
        q = float(np.percentile(ntp_calls, 100 * (1 - al)))
        tau = int(np.floor(q)) + 1                 # integer rule: calls >= tau  (> q)
        table.append({"alpha": al, "quantile": q, "rule_calls_ge": tau,
                      "ntp_over": int((ntp_calls >= tau).sum()), "ntp_frac_over": float((ntp_calls >= tau).mean()),
                      "real_constructs_ge": int((calls_real >= tau).sum())})
    p95 = np.percentile(ntp_calls, 95)
    boot = [np.percentile(rng.choice(ntp_calls, len(ntp_calls)), 95) for _ in range(5000)]
    summary = {
        "n_ntp": int(len(ntp_calls)), "ntp_top10": [int(x) for x in srt[-10:]],
        "ntp_median": float(np.median(ntp_calls)), "thresholds": table,
        "p95_bootstrap_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "n_real_constructs": int(len(calls_real)), "real_ge_10": int((calls_real >= 10).sum()),
        "mask_nan_frac": MASK_NAN_FRAC,
    }

    if a.validate:
        _, ro_w, Zr = read_matrix(WALD)
        assert ro_w == ro_f
        app_r = dual_fdr(Zr, np.isnan(F))
        v = {}
        for thr in (0.05, 0.1):
            x, y = (app_r < thr) & ~np.isnan(F), F < thr
            v[f"fdr<{thr}"] = {"file": int(y.sum()), "rebuilt": int(x.sum()), "jaccard": float((x & y).sum() / (x | y).sum())}
        summary["validation_real_constructs"] = v

    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ntp": ntp_ids, "calls": ntp_calls}).sort_values("calls").to_csv(a.out / "ntp_counts.csv", index=False)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
