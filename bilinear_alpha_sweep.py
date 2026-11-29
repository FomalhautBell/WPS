#!/usr/bin/env python3
"""Sensitivity of the bilinear (readout-side) model to its ridge lambda.

Uses the same split seed as eval_protocol.py but a single repeat, purely to show
that the null result is not an artefact of the chosen lambda. Run from the repo root:
    python bilinear_alpha_sweep.py
"""
import collections, csv, gzip
import numpy as np, pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

import eval_protocol as ep


def main():
    groups, readouts, Y = ep.load_labels("dualfdr", 0.05)
    groups = np.array(groups)
    X, Xr = ep.go_shared_features(list(groups), readouts)
    norm = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    B = norm(Xr)
    k = X.shape[1]
    print("k=%d | constructs=%d | readouts=%d" % (k, len(groups), len(readouts)))
    for alpha in (1.0, 10.0, 50.0, 200.0):
        Gr_c = cho_factor(B.T @ B + alpha * np.eye(k))
        rows = []
        perm = np.random.default_rng(20261129).permutation(len(groups))
        for tr, te in GroupKFold(10).split(perm, groups=groups[perm]):
            tr, te = perm[tr], perm[te]
            A = norm(X[tr]); mu = Y[tr].mean(0)
            Gp_c = cho_factor(A.T @ A + alpha * np.eye(k))
            M = A.T @ (Y[tr] - mu) @ B
            W = cho_solve(Gp_c, cho_solve(Gr_c, M.T).T)
            S = norm(X[te]) @ W @ B.T + mu
            S[X[te].sum(1) == 0] = mu
            for a, i in enumerate(te):
                if Y[i].sum() >= ep.MIN_POS:
                    rows.append((groups[i], average_precision_score(Y[i], mu),
                                 average_precision_score(Y[i], S[a])))
        d = pd.DataFrame(rows, columns=["wb", "marg", "bil"]).groupby("wb").mean()
        diff = (d.bil - d.marg).values
        rng = np.random.default_rng(7)
        bs = np.array([rng.choice(diff, len(diff)).mean() for _ in range(1000)])
        print("alpha=%6.1f  dAP=%+.4f  95%%CI[%+.4f, %+.4f]  win=%.2f  n_wbids=%d" % (
            alpha, diff.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5),
            (diff > 0).mean(), len(diff)))


if __name__ == "__main__":
    main()