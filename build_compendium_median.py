"""Rebuild the compendium co-expression matrix using the median across datasets (paper rule)."""
import glob, os
import numpy as np, pandas as pd, gzip, csv

ROOT = os.path.abspath(".")
PIE = os.path.join(ROOT, "migration", "PIE")
SPELL = os.path.join(PIE, "spell")

with gzip.open(os.path.join(ROOT, "WPS-repo/data/z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz"), "rt") as fh:
    perts = sorted(set(next(csv.reader(fh))[1:]))
idx = {g: i for i, g in enumerate(perts)}
n = len(perts)

files = sorted(glob.glob(os.path.join(SPELL, "WB*.csv")))
print("datasets:", len(files), flush=True)
mats, used = [], 0
for k, f in enumerate(files):
    try:
        df = pd.read_csv(f, sep="\t", index_col=0, na_values=["\\N"])
        df = df.apply(pd.to_numeric, errors="coerce")
    except Exception:
        continue
    if df.shape[0] < 100 or df.shape[1] < 10:
        continue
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
    Z = np.nan_to_num((M[ok] - mu[ok]) / sd[ok])
    pos = np.array([idx[g] for g in keep])
    A = (Z @ Z.T / Z.shape[1]).astype(np.float32)
    full = np.full((n, n), np.nan, np.float32)
    full[np.ix_(pos, pos)] = A
    mats.append(full.astype(np.float16))
    used += 1
    if (k + 1) % 50 == 0:
        print("  %d/%d | used %d" % (k + 1, len(files), used), flush=True)

arr = np.stack(mats).astype(np.float32)
print("stack:", arr.shape, "| datasets used", used, flush=True)
with np.errstate(all="ignore"):
    K = np.nanmedian(arr, axis=0)
K = np.nan_to_num(K, nan=0.0)
np.fill_diagonal(K, 1.0)
np.save(os.path.join(PIE, "compendium_coexpr_median.npy"), K.astype(np.float32))
print("saved median matrix", K.shape, "| finite pairs", int((K != 0).sum()), flush=True)