"""EXPLORATORY: how many readout-side degrees of freedom does the PREDICTABLE part of the response have?

Base score = text-kernel neighbour transfer (gamma 3, all neighbours), the best single model so far.
Per outer fold (repeat 0, 10 folds, training constructs only):
  (a) project the predicted score matrix onto the top-r principal axes of the training responses (r = 5..400);
  (b) blend each readout's score with its prior-knowledge module mean (WormCat L2/L3, WormPath L3), lambda = 0.5 or 1.
dAP is relative to the unprojected base, paired by construct, CI by bootstrap over WBIDs.
This is a CURVE for understanding the structure, not a tuned model: r and lambda are not selected on held-out data.
Usage: python explore_readout_modules.py
"""
import collections
import numpy as np, pandas as pd
from sklearn.utils.extmath import randomized_svd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
import eval_protocol as ep, eval_kernels as ek
from readout_modules import membership_wormcat, membership_wormpath, module_blend

groups, readouts, Y, _ = ep.load_labels("dualfdr", 0.05)
groups, readouts = np.array(groups), np.array(readouts)
Kgo, Kt, _ = ek.build_kernels(groups)


MOD = {"WormCat L2": membership_wormcat(readouts, 2), "WormCat L3": membership_wormcat(readouts, 3),
       "WormPath L3": membership_wormpath(list(readouts), 3)}
for k, M in MOD.items():
    print("%-12s modules %4d | readouts covered %.1f%% | median module size %d" % (k, M.shape[1], 100 * (M.sum(1) > 0).mean(), np.median(M.sum(0))))


RANKS = (5, 10, 20, 50, 100, 200, 400)
perm = np.random.default_rng(ep.__dict__.get("SEED", 20261129)).permutation(len(groups))
rows = []
for fold, (tr, te) in enumerate(GroupKFold(10).split(perm, groups=groups[perm])):
    tr, te = perm[tr], perm[te]
    Ytr = Y[tr].astype(np.float64); mu = Ytr.mean(0)
    S = ek.knn_pred(Kt[np.ix_(te, tr)], Ytr, len(tr), 3.0, 0.0, mu)
    Vt = randomized_svd(Ytr - mu, max(RANKS), random_state=0)[2]
    variants = {"base": S}
    Sc = S - mu
    for r in RANKS:
        variants[f"PCA r={r}"] = mu + (Sc @ Vt[:r].T) @ Vt[:r]
    for name, M in MOD.items():
        for lam in (0.5, 1.0):
            variants[f"{name} lam={lam}"] = module_blend(S, M, lam)
    for a, i in enumerate(te):
        if Y[i].sum() < 10:
            continue
        row = {"fold": fold, "col": int(i), "wbid": groups[i]}
        for k, v in variants.items():
            row[k] = average_precision_score(Y[i], v[a] + 1e-6 * mu)
        rows.append(row)
df = pd.DataFrame(rows)
d = df.groupby("wbid").mean(numeric_only=True)
print("\nbase AP %.4f over %d WBIDs (repeat 0, text-kernel neighbour transfer)" % (d["base"].mean(), len(d)))
print("%-22s %9s   %s" % ("variant", "dAP", "95% CI"))
for k in [c for c in d.columns if c not in ("fold", "col", "base")]:
    m, lo, hi = ep._cluster_boot((d[k] - d["base"]).values, np.arange(len(d)), seed=0)
    print("%-22s %+9.4f   [%+.4f, %+.4f]" % (k, m, lo, hi))
