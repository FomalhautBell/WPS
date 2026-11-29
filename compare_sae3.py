"""Does SAE add anything on top of GO?  And do more PCA dims recover the signal?"""
import os, sys
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "WPS-repo"))
os.chdir(os.path.join(ROOT, "WPS-repo"))
import numpy as np
from sklearn.decomposition import PCA
import eval_protocol as ep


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
    return out, len(d)


def run(name, X, groups, Y):
    df, _ = ep.run(Y, X, groups, 3, 10, 20261129)
    res, n = summarise(df)
    for m, (d, lo, hi, win) in res.items():
        print("  %-16s %-5s dAP=%+.4f  95%%CI[%+.4f, %+.4f]  win=%.2f  n=%d" % (name, m, d, lo, hi, win, n), flush=True)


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
        if hi <= lo:
            continue
        r = res_[lo:hi]
        counts[p] = np.bincount(feat[lo:hi], minlength=16384) / (int(r.max()) + 1)
    print("freq matrix ready", flush=True)

    groups, readouts, Y, tested = ep.load_labels("dualfdr", 0.05)
    groups = np.array(groups)
    pos = {g: i for i, g in enumerate(ids)}
    have = np.array([g in pos for g in groups])
    def make(mat):
        X = np.zeros((len(groups), mat.shape[1]), np.float32)
        X[have] = mat[[pos[g] for g in groups[have]]]
        return X
    Xsae = make(counts)
    Xgo = ep.go_features(list(groups))

    zc = (counts - counts.mean(0)) / np.maximum(counts.std(0), 1e-8)
    for d in (64, 256):
        p = PCA(n_components=d, svd_solver="randomized", iterated_power=5, random_state=0)
        emb = p.fit_transform(zc).astype(np.float32)
        print("  PCA-%d explained %.3f" % (d, p.explained_variance_ratio_.sum()), flush=True)
        run("SAE-pca%d" % d, make(emb), groups, Y)

    run("GO+SAE", np.hstack([norm(Xgo), norm(Xsae)]), groups, Y)
    run("GO only", Xgo, groups, Y)


if __name__ == "__main__":
    main()