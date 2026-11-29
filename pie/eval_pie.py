"""Evaluate PIE zero-shot predictions with the project protocol (AP vs marginal)."""
import os, sys
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "WPS-repo"))
os.chdir(os.path.join(ROOT, "WPS-repo"))
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
import eval_protocol as ep


def main():
    groups, readouts, Y, tested = ep.load_labels("dualfdr", 0.05)
    groups = np.array(groups)
    z = np.load("../migration/PIE/pred_worm.npz", allow_pickle=False)
    genes = [str(g) for g in z["genes"]]
    perts = [str(p) for p in z["perts"]]
    scores = {"p_de": np.asarray(z["p_de"], np.float32),
              "abs_lfc": np.abs(np.asarray(z["lfc_pred"], np.float32))}
    row = {g: i for i, g in enumerate(genes)}
    col = {p: i for i, p in enumerate(perts)}
    print("predictions: %d perts x %d genes | labels: %d constructs x %d readouts" % (
        len(perts), len(genes), len(groups), len(readouts)))

    common = [g for g in genes if g in set(readouts)]
    gi = [readouts.index(g) for g in common]
    print("shared readouts: %d (%.1f%% of predictions)" % (len(common), 100*len(common)/len(genes)))

    rows = []
    for c, wb in enumerate(groups):
        y = Y[c]
        if y.sum() < 10 or wb not in col:
            continue
        s = scores["p_de"][col[wb]][gi]
        yy = y[gi]
        if yy.sum() < 10:
            continue
        marg = marg_baseline(Y, c)
        for name in scores:
            pass
        rows.append({"col": c, "wb": wb, "x": rows.__len__(),
                     "ap_pie": average_precision_score(yy, s),
                     "ap_pie_lfc": average_precision_score(yy, scores["abs_lfc"][col[wb]][gi]),
                     "ap_marg": average_precision_score(yy, marg[gi])})
    d = pd.DataFrame(rows)
    print("evaluated constructs: %d | WBIDs: %d" % (len(d), d.wb.nunique()))
    per = d.groupby("wb").mean(numeric_only=True)
    for k in ("ap_pie", "ap_pie_lfc"):
        diff = (per[k] - per["ap_marg"]).values
        rng = np.random.default_rng(11)
        bs = np.array([rng.choice(diff, len(diff)).mean() for _ in range(2000)])
        print("  %-10s AP=%.4f  dAP=%+.4f  95%%CI[%+.4f, %+.4f]  win=%.2f" % (
            k, per[k].mean(), diff.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5),
            (diff > 0).mean()))
    print("  marginal   AP=%.4f" % per["ap_marg"].mean())


def marg_baseline(Y, c):
    """Prevalence of each readout among the OTHER constructs (leave-one-out)."""
    n = Y.sum(0).astype(np.float32)
    tot = Y.shape[0]
    return (n - Y[c]) / (tot - 1)


if __name__ == "__main__":
    main()