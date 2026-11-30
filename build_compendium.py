"""Rebuild the Walhout-style compendium co-expression matrix from SPELL datasets."""
import glob, os, sys
import numpy as np, pandas as pd, gzip, csv

ROOT = os.path.abspath(".")
PIE = os.path.join(ROOT, "migration", "PIE")
SPELL = os.path.join(PIE, "spell")

with gzip.open(os.path.join(ROOT, "WPS-repo/data/z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz"), "rt") as fh:
    perts = sorted(set(next(csv.reader(fh))[1:]))
idx = {g: i for i, g in enumerate(perts)}
n = len(perts)
S = np.zeros((n, n), np.float64)
C = np.zeros((n, n), np.int32)
used = 0

files = sorted(glob.glob(os.path.join(SPELL, "WB*.csv")))
print("datasets:", len(files), flush=True)
for k, f in enumerate(files):
    try:
        df = pd.read_csv(f, sep="\t", index_col=0, na_values=["\\N"])
        df = df.apply(pd.to_numeric, errors="coerce")
    except Exception:
        continue
    if df.shape[0] < 100 or df.shape[1] < 10:
        continue
    df = df.dropna(how="all")
    keep = [g for g in df.index.astype(str) if g in idx]
    if len(keep) < 50:
        continue
    M = df.loc[keep].to_numpy(dtype=np.float64)
    mu = M.mean(1, keepdims=True)
    sd = M.std(1, keepdims=True)
    ok = sd[:, 0] > 1e-8
    keep = [g for g, o in zip(keep, ok) if o]
    if len(keep) < 50:
        continue
    Z = (M[ok] - mu[ok]) / sd[ok]
    Z = np.nan_to_num(Z)
    pos = np.array([idx[g] for g in keep])
    A = Z @ Z.T / Z.shape[1]
    S[np.ix_(pos, pos)] += A
    C[np.ix_(pos, pos)] += 1
    used += 1
    if (k + 1) % 50 == 0:
        print("  %d/%d | used %d" % (k + 1, len(files), used), flush=True)

K = np.divide(S, np.maximum(C, 1))
np.fill_diagonal(K, 1.0)
print("used datasets:", used, "| pairs with >=3 datasets: %d" % int((C >= 3).sum() / 2), flush=True)
K32 = K.astype(np.float32)
np.save(os.path.join(PIE, "compendium_coexpr.npy"), K32)
np.save(os.path.join(PIE, "compendium_counts.npy"), C)
print("saved", K32.shape, flush=True)