"""OpenAI text-embedding-3-large of gene descriptions vs GO, under the protocol."""
import os, sys
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "WPS-repo"))
os.chdir(os.path.join(ROOT, "WPS-repo"))
import numpy as np
from sklearn.decomposition import PCA
import eval_protocol as ep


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
        print("  %-18s %-5s dAP=%+.4f  95%%CI[%+.4f, %+.4f]  win=%.2f  n=%d" % (name, m, d, lo, hi, win, n), flush=True)


def main():
    groups, readouts, Y, tested = ep.load_labels("dualfdr", 0.05)
    groups = np.array(groups)
    z = np.load("esm/text_emb.npz", allow_pickle=False)
    ids = [str(x) for x in z["ids"]]
    E = np.asarray(z["emb"], np.float32)
    pos = {g: i for i, g in enumerate(ids)}
    have = np.array([g in pos for g in groups])
    X = np.zeros((len(groups), E.shape[1]), np.float32)
    X[have] = E[[pos[g] for g in groups[have]]]
    print("text features %s | coverage %.3f" % (X.shape, have.mean()), flush=True)
    run("text-3large-3072", X, groups, Y)
    p = PCA(n_components=64, svd_solver="randomized", iterated_power=5, random_state=0)
    Z = (X - X[have].mean(0)) / np.maximum(X[have].std(0), 1e-8)
    Xp = np.zeros((len(groups), 64), np.float32)
    Xp[have] = p.fit_transform(Z[have]).astype(np.float32)
    print("  PCA explained %.3f" % p.explained_variance_ratio_.sum(), flush=True)
    run("text-3large-pca64", Xp, groups, Y)
    Xgo = ep.go_features(list(groups))
    run("GO", Xgo, groups, Y)
    def norm(M):
        return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    run("GO+text", np.hstack([norm(Xgo), norm(X)]), groups, Y)


if __name__ == "__main__":
    main()