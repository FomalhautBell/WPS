"""EXPLORATORY: are DE calls enriched among readouts that STRING links to the perturbed gene?

Pairs (perturbed construct p, readout j); expected calls under row-rate x column-rate independence; enrichment
= observed / expected per distance bin; CI = bootstrap over perturbed WBIDs. The perturbed gene itself is excluded
(a knocked-down gene is never called in these labels).  Usage: python explore_string_enrichment.py
"""
import numpy as np, pandas as pd, scipy.sparse as sp
import eval_protocol as ep

groups, readouts, Y, _ = ep.load_labels("dualfdr", 0.05)
groups, readouts = np.array(groups), np.array(readouts)
E = pd.read_csv("data/string_6239_v12_wbgene_min400.tsv.gz", sep="\t")
genes = sorted(set(E.gene1) | set(E.gene2) | set(groups) | set(readouts))
ix = {g: i for i, g in enumerate(genes)}
n = len(genes)
def adj(thr):
    e = E[E.combined_score >= thr]
    a = sp.coo_matrix((np.ones(len(e)), ([ix[g] for g in e.gene1], [ix[g] for g in e.gene2])), shape=(n, n))
    a = (a + a.T).tocsr(); a.data[:] = 1; return a
A4, A7 = adj(400), adj(700)
pi = np.array([ix[g] for g in groups]); ri = np.array([ix[g] for g in readouts])
d1_4 = A4[pi][:, ri].toarray() > 0                       # direct edge, score >= 400
d1_7 = A7[pi][:, ri].toarray() > 0                       # direct edge, score >= 700
two = ((A4[pi] @ A4)[:, ri].toarray() > 0) & ~d1_4        # two hops via >=400 edges, no direct edge
self_ = groups[:, None] == readouts[None, :]
valid = ~self_
rowr, colr, tot = Y.mean(1, keepdims=True), Y.mean(0, keepdims=True), Y.mean()
Ex = rowr * colr / tot
_, inv = np.unique(groups, return_inverse=True); K = inv.max() + 1
bins = [("direct edge, score >= 700", d1_7 & valid), ("direct edge, 400 <= score < 700", d1_4 & ~d1_7 & valid),
        ("two hops (>=400), no direct edge", two & valid), ("no path within 2 hops", ~d1_4 & ~two & valid)]
rng = np.random.default_rng(0)
print("%-34s %10s %9s %8s  %s" % ("bin", "pairs", "obs rate", "enrich", "95% CI (WBID bootstrap)"))
for name, m in bins:
    o = np.bincount(inv, weights=(Y * m).sum(1), minlength=K); e = np.bincount(inv, weights=(Ex * m).sum(1), minlength=K)
    bs = [(lambda s: o[s].sum() / e[s].sum())(rng.integers(0, K, K)) for _ in range(1000)]
    print("%-34s %10d %9.4f %8.2f  [%.2f, %.2f]" % (name, m.sum(), (Y * m).sum() / m.sum(), o.sum() / e.sum(), *np.percentile(bs, [2.5, 97.5])))
