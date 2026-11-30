"""Co-regulation kernel from WPS itself: correlate perturbed genes as readouts across training constructs."""
import os, sys
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "WPS-repo"))
os.chdir(os.path.join(ROOT, "WPS-repo"))
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
import eval_protocol as ep
from eval_stratum import load, library_folds, TAU

SEED = 20261129
K_NEI, GAMMA = 63, 3.0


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


def corr_kernel(cols, tr):
    """Gene-gene Pearson correlation of readout columns over training constructs."""
    M = Y[:, cols][tr].astype(np.float64)          # constructs x genes
    M = M - M.mean(0)
    sd = M.std(0)
    Z = M / np.maximum(sd, 1e-9)
    K = (Z.T @ Z) / len(tr)
    np.fill_diagonal(K, 1.0)
    return K


Y = None


def main():
    global Y
    groups, readouts, Y_, lib, X, T = load(TAU)
    Y = Y_
    ridx = {g: i for i, g in enumerate(readouts)}
    uniq = sorted(set(groups))
    has = np.array([g in ridx for g in uniq])
    cols = np.array([ridx[g] if g in ridx else 0 for g in uniq])
    gidx = {g: i for i, g in enumerate(uniq)}
    print("unique perturbed genes %d | also readouts %d (%.1f%%)" % (len(uniq), has.sum(), 100*has.mean()), flush=True)

    res = {k: [] for k in ("go", "text", "wpsco", "text+wpsco")}
    for te in library_folds(lib, 10, SEED):
        tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
        marg = Y[tr].mean(0)
        K = corr_kernel(cols, tr)
        K = np.nan_to_num(K, nan=0.0)
        row = np.array([gidx[g] for g in groups])
        Knn = np.zeros((len(groups), len(groups)), np.float32)
        Knn[np.ix_(has[row], has[row])] = K[np.ix_(row[has[row]], row[has[row]])]
        S = {"go": cos(X[tr], X[te]), "text": cos(T[tr], T[te]),
             "wpsco": cos(Knn[tr], Knn[te]),
             "text+wpsco": 0.5 * cos(T[tr], T[te]) + 0.5 * cos(Knn[tr], Knn[te])}
        for k, Sk in S.items():
            P = knn(Sk, Y[tr], marg)
            for a, i in enumerate(te):
                if Y[i].sum() >= 10:
                    res[k].append((groups[i], average_precision_score(Y[i], P[a]), average_precision_score(Y[i], marg)))
    print("%-12s %8s %8s %8s" % ("kernel", "AP", "AP_marg", "delta"), flush=True)
    for k, v in res.items():
        d = pd.DataFrame(v, columns=["wb", "ap", "marg"]).groupby("wb").mean()
        print("%-12s %8.4f %8.4f %+8.4f  (n=%d)" % (k, d.ap.mean(), d.marg.mean(), (d.ap - d.marg).mean(), len(d)), flush=True)


if __name__ == "__main__":
    main()