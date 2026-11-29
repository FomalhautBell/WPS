"""Perturbation-side comparison: GO vs SAE-covariance vs SAE-mean vs dense-6B."""
import os, sys
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "WPS-repo"))
os.chdir(os.path.join(ROOT, "WPS-repo"))
import numpy as np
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


def main():
    groups, readouts, Y, tested = ep.load_labels("dualfdr", 0.05)
    groups = np.array(groups)
    f = np.load("esm/features6b.npz", allow_pickle=False)
    ids = [str(x) for x in f["ids"]]
    pos = {g: i for i, g in enumerate(ids)}
    missing = [g for g in groups if g not in pos]
    print("constructs %d | missing features %d" % (len(groups), len(missing)), flush=True)
    Xgo = ep.go_features(list(groups))
    sets = {"GO": Xgo}
    for key, name in (("cov_pca", "SAE-cov"), ("freq_pca", "SAE-mean"), ("emb_pca", "dense-6B")):
        M = np.array(f[key], np.float32)
        X = np.zeros((len(groups), M.shape[1]), np.float32)
        have = np.array([g in pos for g in groups])
        X[have] = M[[pos[g] for g in groups[have]]]
        sets[name] = X
    for name, X in sets.items():
        df, _ = ep.run(Y, X, groups, 3, 10, 20261129)
        res, n = summarise(df)
        for m, (d, lo, hi, win) in res.items():
            print("  %-9s %-5s dAP=%+.4f  95%%CI[%+.4f, %+.4f]  win=%.2f  n=%d" % (name, m, d, lo, hi, win, n), flush=True)


if __name__ == "__main__":
    main()