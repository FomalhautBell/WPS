"""Paired WBID bootstrap for the kernel comparison (indirect test)."""
import os, sys
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "WPS-repo"))
os.chdir(os.path.join(ROOT, "WPS-repo"))
import numpy as np, pandas as pd, gzip, csv
from sklearn.metrics import average_precision_score
import eval_protocol as ep
from eval_stratum import load, library_folds, TAU

SEED, K_NEI, GAMMA = 20261129, 63, 3.0
PIE = os.path.join(ROOT, "migration", "PIE")


def knn(S, Ytr, marg):
    S = np.maximum(S, 0.0)
    k = min(K_NEI, S.shape[1] - 1)
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    w = np.take_along_axis(S, idx, 1) ** GAMMA
    Wm = np.zeros_like(S)
    np.put_along_axis(Wm, idx, w, 1)
    tot = Wm.sum(1, keepdims=True)
    out = (Wm @ Ytr) / np.maximum(tot, 1e-12)
    out[tot[:, 0] <= 0] = marg
    return out + 1e-6 * marg


def cos(A, B):
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-9)
    B = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-9)
    return B @ A.T


def build(Wpath, groups):
    with gzip.open("data/z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz", "rt") as fh:
        perts = sorted(set(next(csv.reader(fh))[1:]))
    gi = {g: i for i, g in enumerate(perts)}
    W = np.nan_to_num(np.load(Wpath), nan=0.0)
    have = np.array([g in gi for g in groups])
    rows = [gi[g] for g in groups if g in gi]
    C = np.zeros((len(groups), len(groups)), np.float32)
    C[np.ix_(have, have)] = W[np.ix_(rows, rows)]
    return C


def main():
    groups, readouts, Y, lib, X, T = load(TAU)
    Cg = build(os.path.join(PIE, "coexpr_kernel.npy"), groups)
    Cc = build(os.path.join(PIE, "compendium_coexpr.npy"), groups)
    rows = []
    for te in library_folds(lib, 10, SEED):
        tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
        marg = Y[tr].mean(0)
        tx = cos(T[tr], T[te])
        S = {"text": tx, "man": cos(Cg[tr], Cg[te]), "comp": cos(Cc[tr], Cc[te]),
             "text+man": 0.5 * tx + 0.5 * cos(Cg[tr], Cg[te]),
             "text+comp": 0.5 * tx + 0.5 * cos(Cc[tr], Cc[te])}
        for name, Sk in S.items():
            P = knn(Sk, Y[tr], marg)
            for a, i in enumerate(te):
                if Y[i].sum() >= 10:
                    rows.append({"kernel": name, "wbid": groups[i], "col": int(i),
                                 "ap": average_precision_score(Y[i], P[a]),
                                 "marg": average_precision_score(Y[i], marg)})
    d = pd.DataFrame(rows)
    per = d.groupby(["kernel", "wbid"]).ap.mean().unstack(0)
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(per), len(per)) for _ in range(2000)]
    print("n_wbids", len(per))
    for k in per.columns:
        print("  %-10s mean AP %.4f" % (k, per[k].mean()))
    print()
    for a, b in (("text+man", "text"), ("text+comp", "text"), ("man", "text"), ("comp", "text")):
        v = (per[a] - per[b]).to_numpy()
        bs = [np.nanmean(v[ix]) for ix in boots]
        print("  %-10s - %-6s diff=%+.4f [%+.4f, %+.4f]" % (a, b, np.nanmean(v), np.percentile(bs, 2.5), np.percentile(bs, 97.5)))


if __name__ == "__main__":
    main()