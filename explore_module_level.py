"""EXPLORATORY: predict WHICH MODULES respond (module-level target), not which genes.

Truth  : for construct p and module m, hypergeometric enrichment of p's called genes inside m
         (module positive if P(X >= c) < 0.01 and c >= 2; a construct needs >= 3 positive modules to be scored).
Score  : 'agg'    = mean over the module's readouts of the predicted gene score (text-kernel neighbour transfer);
         'direct' = neighbour transfer of the module-positive indicator itself.
Baseline: 'zmarg' = training rate of module positivity (the right module-level marginal, blind to the perturbation).
         The gene-mean baseline ('gmarg') is a worse module ranking and made the first version of this check look
         far better than it was: the shuffle control exposed it.
Metric : per-construct AP over modules, averaged per WBID; dAP vs the module marginal, CI by bootstrap over WBIDs.
Modules: WormCat L1/L2/L3 (readout genes), WormPath L2/L3/L4.   repeat 0, 10 outer folds; no tuning.
Usage  : python explore_module_level.py [--shuffle-control]
"""
import numpy as np, pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
import eval_protocol as ep, eval_kernels as ek
from readout_modules import membership_wormcat, membership_wormpath

groups, readouts, Y, _ = ep.load_labels("dualfdr", 0.05)
groups, readouts = np.array(groups), np.array(readouts)
Kgo, Kt, _ = ek.build_kernels(groups)
import sys
SHUFFLE = "--shuffle-control" in sys.argv
if SHUFFLE:                                       # permute which gene each construct's features come from
    pm = np.random.default_rng(20261129).permutation(len(groups)); Kt = Kt[np.ix_(pm, pm)]
MODS = {f"WormCat L{l}": membership_wormcat(readouts, l) for l in (1, 2, 3)}
MODS.update({f"WormPath L{l}": membership_wormpath(list(readouts), l) for l in (2, 3, 4)})
N = Y.shape[1]
MODS = {k: M[:, M.sum(0) >= 5] for k, M in MODS.items()}                      # modules with >= 5 readouts

perm = np.random.default_rng(20261129).permutation(len(groups))
res = {k: [] for k in MODS}
POS = lambda Ycalls, M: (lambda c, size, K: (hypergeom.sf(c - 1, N, size[None, :], K) < 0.01) & (c >= 2))(Ycalls.astype(np.float64) @ M, M.sum(0), Ycalls.sum(1, keepdims=True))
for tr, te in GroupKFold(10).split(perm, groups=groups[perm]):
    tr, te = perm[tr], perm[te]
    Ytr = Y[tr].astype(np.float64); mu = Ytr.mean(0)
    S = ek.knn_pred(Kt[np.ix_(te, tr)], Ytr, len(tr), 3.0, 0.0, mu)
    for name, M in MODS.items():
        size = M.sum(0)
        pred = (S @ M) / size; marg = (mu @ M) / size
        c = Y[te].astype(np.float64) @ M                                       # called genes per module
        K = Y[te].sum(1, keepdims=True)
        pv = hypergeom.sf(c - 1, N, size[None, :], K)
        pos = (pv < 0.01) & (c >= 2)
        Zm = POS(Y[tr], M).astype(np.float64)                                  # training constructs' module-positive indicators
        direct = ek.knn_pred(Kt[np.ix_(te, tr)], Zm, len(tr), 3.0, 0.0, Zm.mean(0))
        for a, i in enumerate(te):
            if pos[a].sum() < 3:
                continue
            res[name].append((groups[i], pos[a].sum(), average_precision_score(pos[a], pred[a] + 1e-9 * marg),
                              average_precision_score(pos[a], marg), pos[a].mean(),
                              average_precision_score(pos[a], direct[a] + 1e-9 * marg),
                              average_precision_score(pos[a], Zm.mean(0) + 1e-9 * marg)))
print("%-12s %5s %5s %7s %7s %8s %8s %7s | %-26s | %-26s | %s" % ("module set", "mods", "WBIDs", "AP agg", "AP dir", "AP gmarg", "AP zmarg", "random", "agg - zmarg", "direct - zmarg", "(gene-mean marg is the wrong baseline)"))
for name, r in res.items():
    d = pd.DataFrame(r, columns=["wbid", "npos", "ap", "apm", "rand", "apd", "apz"]).groupby("wbid").mean()
    a1 = ep._cluster_boot((d.ap - d.apm).values, np.arange(len(d)), seed=0)
    a2 = ep._cluster_boot((d.apd - d.apz).values, np.arange(len(d)), seed=0)
    a3 = ep._cluster_boot((d.ap - d.apz).values, np.arange(len(d)), seed=0)
    print("%-12s %5d %5d %7.4f %7.4f %8.4f %8.4f %7.4f | %+.4f [%+.4f, %+.4f] | %+.4f [%+.4f, %+.4f]" % (name, MODS[name].shape[1], len(d), d.ap.mean(), d.apd.mean(), d.apm.mean(), d.apz.mean(), d.rand.mean(), *a3, *a2))
