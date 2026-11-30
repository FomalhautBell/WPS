"""kNN with a co-expression kernel vs GO and text kernels (library-out folds)."""
import os, sys
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "WPS-repo"))
os.chdir(os.path.join(ROOT, "WPS-repo"))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
import eval_protocol as ep
from eval_stratum import load, library_folds, TAU

SEED = 20261129
K_NEI, GAMMA = 63, 3.0
PIE = os.path.join(ROOT, "migration", "PIE")


def knn(S, Ytr, marg, k=K_NEI, gamma=GAMMA):
    S = np.maximum(S, 0.0)
    k = min(k, S.shape[1] - 1)
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    w = np.take_along_axis(S, idx, 1) ** gamma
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


def main():
    groups, readouts, Y, lib, X, T = load(TAU)
    Wc = np.load(os.path.join(PIE, "compendium_coexpr.npy"))
    Wc = np.nan_to_num(Wc, nan=0.0)
    with __import__("gzip").open("data/z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz", "rt") as fh:
        import csv as _csv
        perts = sorted(set(next(_csv.reader(fh))[1:]))
    gi = {g: i for i, g in enumerate(perts)}
    have = np.array([g in gi for g in groups])
    C = np.zeros((len(groups), len(groups)), np.float32)
    rows = [gi[g] for g in groups if g in gi]
    C[np.ix_(have, have)] = Wc[np.ix_(rows, rows)]
    print("constructs %d | with coexpr row: %d" % (len(groups), have.sum()), flush=True)

    res = {k: [] for k in ("go", "text", "compendium", "text+compendium", "go+compendium")}
    for te in library_folds(lib, 10, SEED):
        tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
        marg = Y[tr].mean(0)
        S = {"go": cos(X[tr], X[te]), "text": cos(T[tr], T[te]),
             "compendium": cos(C[tr], C[te]),
             "text+compendium": 0.5 * cos(T[tr], T[te]) + 0.5 * cos(C[tr], C[te]),
             "go+compendium": 0.5 * cos(X[tr], X[te]) + 0.5 * cos(C[tr], C[te])}
        for k, Sk in S.items():
            P = knn(Sk, Y[tr], marg)
            for a, i in enumerate(te):
                if Y[i].sum() >= 10:
                    res[k].append((groups[i], average_precision_score(Y[i], P[a]), average_precision_score(Y[i], marg)))
    print("%-12s %8s %8s %8s" % ("kernel", "AP", "AP_marg", "delta"), flush=True)
    for k, v in res.items():
        d = pd.DataFrame(v, columns=["wb", "ap", "marg"]).groupby("wb").mean()
        print("%-12s %8.4f %8.4f %+8.4f" % (k, d.ap.mean(), d.marg.mean(), (d.ap - d.marg).mean()), flush=True)


if __name__ == "__main__":
    main()