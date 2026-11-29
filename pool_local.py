"""Covariance pooling of the delivered SAE activations (local run)."""
import time
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA

SRC = "WPS-repo/esm/sae_active.npz"
EMB = "WPS-repo/esm/emb6b.npy"
DST = "WPS-repo/esm/features6b.npz"
M_TOP, N_COMP, SEED = 256, 64, 0

t0 = time.time()
z = np.load(SRC, allow_pickle=False)
prot, res, feat = z["prot"], z["res"], z["feat"]
ids = z["ids"]
N = len(ids)
print("loaded %d activations over %d proteins (%.0fs)" % (len(feat), N, time.time()-t0), flush=True)

counts = np.bincount(feat, minlength=16384)
top = np.argsort(-counts)[:M_TOP]
remap = -np.ones(16384, np.int64)
remap[top] = np.arange(M_TOP)
M = len(top)
print("top-%d features cover %.1f%% of activations" % (M, 100*counts[top].sum()/counts.sum()), flush=True)

keep = remap[feat] >= 0
prot_k = prot[keep].astype(np.int64)
res_k = res[keep].astype(np.int64)
col_k = remap[feat[keep]]
del prot, res, feat
order = np.lexsort((col_k, res_k, prot_k))
prot_k, res_k, col_k = prot_k[order], res_k[order], col_k[order]
bounds = np.searchsorted(prot_k, np.arange(N + 1))

tri = np.triu_indices(M)
nt = len(tri[0])
cov = np.zeros((N, nt), np.float32)
freq = np.zeros((N, M), np.float32)
for p in range(N):
    lo, hi = bounds[p], bounds[p + 1]
    if hi <= lo:
        continue
    r = res_k[lo:hi]; c = col_k[lo:hi]
    T = int(r.max()) + 1
    B = sparse.csr_matrix((np.ones(len(c), np.float32), (r, c)), shape=(T, M))
    C = (B.T @ B).toarray() / T
    cov[p] = C[tri]
    freq[p] = np.asarray(B.sum(0)).ravel() / T
    if (p + 1) % 2000 == 0:
        print("  pooled %d/%d (%.1f min)" % (p+1, N, (time.time()-t0)/60), flush=True)

cov_z = (cov - cov.mean(0)) / np.maximum(cov.std(0), 1e-8)
pca_cov = PCA(n_components=N_COMP, svd_solver="randomized", iterated_power=5, random_state=SEED)
cov_pca = pca_cov.fit_transform(cov_z).astype(np.float32)
print("covariance PCA explained %.3f" % pca_cov.explained_variance_ratio_.sum(), flush=True)

freq_z = (freq - freq.mean(0)) / np.maximum(freq.std(0), 1e-8)
pca_freq = PCA(n_components=N_COMP, svd_solver="randomized", iterated_power=5, random_state=SEED)
freq_pca = pca_freq.fit_transform(freq_z).astype(np.float32)
print("frequency PCA explained %.3f" % pca_freq.explained_variance_ratio_.sum(), flush=True)

emb = np.load(EMB).astype(np.float32)
emb_z = (emb - emb.mean(0)) / np.maximum(emb.std(0), 1e-8)
pca_emb = PCA(n_components=N_COMP, svd_solver="randomized", iterated_power=5, random_state=SEED)
emb_pca = pca_emb.fit_transform(emb_z).astype(np.float32)
print("dense-6B PCA explained %.3f" % pca_emb.explained_variance_ratio_.sum(), flush=True)

np.savez_compressed(DST, ids=ids, cov_pca=cov_pca, freq_pca=freq_pca, emb_pca=emb_pca,
                    freq=freq.astype(np.float16), top_features=top,
                    explained=np.array([pca_cov.explained_variance_ratio_.sum(),
                                        pca_freq.explained_variance_ratio_.sum(),
                                        pca_emb.explained_variance_ratio_.sum()], np.float32))
print("wrote %s | %.1f min" % (DST, (time.time()-t0)/60), flush=True)