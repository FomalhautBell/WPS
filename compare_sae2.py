"""Extra perturbation-side variants: all-16384 frequencies, and idf-weighted."""
import os, sys
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "WPS-repo"))
os.chdir(os.path.join(ROOT, "WPS-repo"))
import numpy as np
import eval_protocol as ep
from safetensors.torch import load_file  # noqa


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
    z = np.load("esm/sae_active.npz", allow_pickle=False)
    prot, res, feat = z["prot"], z["res"], z["feat"]
    ids = [str(x) for x in z["ids"]]
    N = len(ids)
    order = np.argsort(prot, kind="stable")
    prot, res, feat = prot[order], res[order], feat[order]
    bounds = np.searchsorted(prot, np.arange(N + 1))
    counts = np.zeros((N, 16384), np.float32)
    for p in range(N):
        lo, hi = bounds[p], bounds[p + 1]
        if hi <= lo:
            continue
        r = res[lo:hi]
        T = int(r.max()) + 1
        counts[p] = np.bincount(feat[lo:hi], minlength=16384) / T
    print("built frequency matrix", counts.shape, flush=True)

    groups, readouts, Y, tested = ep.load_labels("dualfdr", 0.05)
    groups = np.array(groups)
    pos = {g: i for i, g in enumerate(ids)}
    have = np.array([g in pos for g in groups])
    def make(mat):
        X = np.zeros((len(groups), mat.shape[1]), np.float32)
        X[have] = mat[[pos[g] for g in groups[have]]]
        return X
    variants = {"SAE-freq-all": make(counts)}
    idf = np.ones(16384, np.float32)
    try:
        sd = load_file("esm/layer_60.safetensors")
        idf = sd["idf"].numpy().astype(np.float32)
        print("idf loaded, range %.2f..%.2f" % (idf.min(), idf.max()), flush=True)
    except Exception as e:
        print("no idf:", e, flush=True)
    variants["SAE-freq-idf"] = make(counts * idf[None, :])
    for name, X in variants.items():
        df, _ = ep.run(Y, X, groups, 3, 10, 20261129)
        res_, n = summarise(df)
        for m, (d, lo, hi, win) in res_.items():
            print("  %-14s %-5s dAP=%+.4f  95%%CI[%+.4f, %+.4f]  win=%.2f  n=%d" % (name, m, d, lo, hi, win, n), flush=True)


if __name__ == "__main__":
    main()