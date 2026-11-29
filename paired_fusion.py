"""Paired test: does adding SAE features to GO change Ridge/kNN at all?"""
import os, sys
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "WPS-repo"))
os.chdir(os.path.join(ROOT, "WPS-repo"))
import numpy as np
from scipy import stats
import eval_protocol as ep


def norm(M):
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)


def per_wbid(df, model, min_pos=10):
    d = df[df.npos >= min_pos].groupby(["col", "wbid"]).mean(numeric_only=True).reset_index()
    d = d.groupby("wbid").mean(numeric_only=True)
    return d[f"ap_{model}"] - d["ap_marginal"]


def main():
    z = np.load("esm/sae_active.npz", allow_pickle=False)
    prot, res_, feat = z["prot"], z["res"], z["feat"]
    ids = [str(x) for x in z["ids"]]
    N = len(ids)
    order = np.argsort(prot, kind="stable")
    prot, res_, feat = prot[order], res_[order], feat[order]
    bounds = np.searchsorted(prot, np.arange(N + 1))
    counts = np.zeros((N, 16384), np.float32)
    for p in range(N):
        lo, hi = bounds[p], bounds[p + 1]
        if hi > lo:
            r = res_[lo:hi]
            counts[p] = np.bincount(feat[lo:hi], minlength=16384) / (int(r.max()) + 1)
    groups, readouts, Y, tested = ep.load_labels("dualfdr", 0.05)
    groups = np.array(groups)
    pos = {g: i for i, g in enumerate(ids)}
    have = np.array([g in pos for g in groups])
    def make(mat):
        X = np.zeros((len(groups), mat.shape[1]), np.float32)
        X[have] = mat[[pos[g] for g in groups[have]]]
        return X
    Xgo = ep.go_features(list(groups))
    Xsae = make(counts)
    dgo, _ = ep.run(Y, Xgo, groups, 3, 10, 20261129)
    dfus, _ = ep.run(Y, np.hstack([norm(Xgo), norm(Xsae)]), groups, 3, 10, 20261129)
    for model in ("knn", "ridge"):
        a = per_wbid(dgo, model); b = per_wbid(dfus, model)
        idx = a.index.intersection(b.index)
        diff = (b.loc[idx] - a.loc[idx]).values
        n = len(diff); m = diff.mean(); se = diff.std(ddof=1)/np.sqrt(n)
        t = stats.t.ppf(0.975, n-1)
        rng = np.random.default_rng(5)
        bs = np.array([rng.choice(diff, n).mean() for _ in range(4000)])
        print("  %-5s GO+SAE minus GO: d=%+.4f  t95[%+.4f,%+.4f]  boot95[%+.4f,%+.4f]  wins %d/%d" % (
            model, m, m - t*se, m + t*se, np.percentile(bs, 2.5), np.percentile(bs, 97.5), int((diff > 0).sum()), n), flush=True)


if __name__ == "__main__":
    main()