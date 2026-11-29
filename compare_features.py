#!/usr/bin/env python3
"""Perturbation-side feature comparison under the project protocol: GO vs ESM vs both.

Run from the repo root:  python compare_features.py
"""
import numpy as np

import eval_protocol as ep
import esm_features


def norm(M):
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)


def summarise(df, min_pos=10):
    d = df[df.npos >= min_pos].groupby(["col", "wbid"]).mean(numeric_only=True).reset_index()
    d = d.groupby("wbid").mean(numeric_only=True)
    out = {}
    for m in ("knn", "ridge"):
        diff = (d[f"ap_{m}"] - d["ap_marginal"]).values
        rng = np.random.default_rng(11)
        bs = np.array([rng.choice(diff, len(diff)).mean() for _ in range(2000)])
        out[m] = (diff.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), (diff > 0).mean())
    return out, len(d), float(d["ap_marginal"].mean())


def main():
    groups, readouts, Y, tested = ep.load_labels("dualfdr", 0.05)
    groups = np.array(groups)
    Xgo = ep.go_features(list(groups))
    Xesm, cov = esm_features.load_esm(list(groups))
    Xboth = np.hstack([norm(Xgo), norm(Xesm[:, :-1]), Xesm[:, -1:]])
    print("GO %s | ESM %s (coverage %.3f) | both %s" % (Xgo.shape, Xesm.shape, cov, Xboth.shape), flush=True)
    for name, X in (("GO", Xgo), ("ESM", Xesm), ("GO+ESM", Xboth)):
        df, _ = ep.run(Y, X, groups, 3, 10, 20261129)
        res, n, marg = summarise(df)
        print("  [%s] marginal AP=%.4f" % (name, marg), flush=True)
        for m, (d, lo, hi, win) in res.items():
            print("    %-5s dAP=%+.4f  95%%CI[%+.4f, %+.4f]  win=%.2f  n_wbids=%d" % (m, d, lo, hi, win, n), flush=True)


if __name__ == "__main__":
    main()