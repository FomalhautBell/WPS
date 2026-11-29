"""EXPLORATORY: effective degrees of freedom of the response matrix (EmpirDE-normalised Wald z, 1013 x 9491).

1. Parallel analysis: singular values vs a null where every readout column is shuffled across constructs.
2. Bi-cross-validation (Owen & Perry 2009): hold out a row x column block, reconstruct it from the rest with a
   rank-k pseudo-inverse, report the error vs k.
3. Replicate reproducibility: fit the PCs on one construct per WBID, then correlate each PC's score between the two
   constructs of the 37 WBIDs that have a duplicate.
Usage: python explore_response_dof.py
"""
import numpy as np
from sklearn.utils.extmath import randomized_svd
import eval_protocol as ep

groups, readouts, Y, _ = ep.load_labels("dualfdr", 0.05)
groups = np.array(groups)
fraw, fro, _F = ep.read_matrix(ep.LABEL_SOURCES["dualfdr"])
wraw, wro, Zf = ep.read_matrix(ep.DATA / "z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz")
Z = Zf[:, ep.occurrence_align(fraw, wraw)].T            # constructs x readouts
Z = np.clip(Z, -10, 10)                                 # tame the heavy tail (max |z| ~ 113) so a few cells cannot be a component
print("Z", Z.shape, " sd %.3f  frac |z|>=10 clipped %.5f" % (Z.std(), (np.abs(Zf) >= 10).mean()))
rng = np.random.default_rng(0)
Zc = Z - Z.mean(0, keepdims=True)

# 1. parallel analysis
K = 60
s = randomized_svd(Zc, K, random_state=0)[1]
null = []
for _ in range(20):
    Zp = np.column_stack([rng.permutation(Zc[:, j]) for j in range(Zc.shape[1])])
    null.append(randomized_svd(Zp, K, random_state=0)[1])
null = np.array(null); thr = np.percentile(null, 95, axis=0)
pa = int((s > thr).sum()); print("\n[1] parallel analysis: %d / %d components exceed the 95th pct of the shuffled null" % (pa, K))
print("    sigma_k / null95:", np.round(s[:12] / thr[:12], 2).tolist(), "...")
ev = s ** 2 / (Zc ** 2).sum()
print("    variance share of the first 5 / 20 / %d components: %.3f / %.3f / %.3f" % (pa, ev[:5].sum(), ev[:20].sum(), ev[:pa].sum()))

# 2. bi-cross-validation
def bcv(Zc, ks, reps=3):
    err = {k: [] for k in ks}
    n, p = Zc.shape
    for _ in range(reps):
        r = rng.permutation(n) < n // 2; c = rng.permutation(p) < p // 2
        A, B, C, D = Zc[np.ix_(r, c)], Zc[np.ix_(r, ~c)], Zc[np.ix_(~r, c)], Zc[np.ix_(~r, ~c)]
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        for k in ks:
            Ak = (Vt[:k].T / S[:k]) @ U[:, :k].T         # rank-k pseudo-inverse of A
            err[k].append(((D - C @ Ak @ B) ** 2).mean() / (D ** 2).mean())
    return {k: float(np.mean(v)) for k, v in err.items()}
ks = (0, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300)
e = bcv(Zc, [k for k in ks if k > 0]); e[0] = 1.0
best = min(e, key=e.get)
print("\n[2] bi-cross-validation relative error of the held-out block (1.0 = predicting zero):")
print("    " + "  ".join("k=%d: %.4f" % (k, e[k]) for k in sorted(e)))
print("    best rank: k = %d" % best)

# 3. replicate reproducibility
first = {}
for i, g in enumerate(groups):
    first.setdefault(g, []).append(i)
pairs = [(v[0], v[1]) for v in first.values() if len(v) > 1]
train = np.array([v[0] for v in first.values()])
mu = Z[train].mean(0)
U, S, Vt = np.linalg.svd(Z[train] - mu, full_matrices=False)
a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
Sa, Sb = (Z[a] - mu) @ Vt[:40].T, (Z[b] - mu) @ Vt[:40].T
cor = np.array([np.corrcoef(Sa[:, k], Sb[:, k])[0, 1] for k in range(40)])
print("\n[3] replicate correlation of PC scores across the %d duplicated WBIDs (constructs fitted on one per WBID):" % len(pairs))
print("    " + "  ".join("PC%d:%.2f" % (k + 1, cor[k]) for k in range(20)))
print("    PCs with replicate r > 0.3 among the first 40: %d  (indices %s)" % ((cor > 0.3).sum(), (np.where(cor > 0.3)[0] + 1).tolist()))
