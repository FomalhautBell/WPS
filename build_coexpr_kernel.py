"""Merge GeneMANIA C. elegans co-expression networks into a gene-gene kernel."""
import os, sys
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "WPS-repo"))
import numpy as np, pandas as pd, gzip, csv, glob

PIE = os.path.join(ROOT, "migration", "PIE")
with gzip.open(os.path.join(ROOT, "WPS-repo/data/z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz"), "rt") as fh:
    perts = sorted(set(next(csv.reader(fh))[1:]))
idx = {g: i for i, g in enumerate(perts)}
n = len(perts)
W = np.zeros((n, n), np.float32)
files = sorted(glob.glob(os.path.join(PIE, "genemania/Co-expression.*.txt")))
print("files:", len(files), "| genes:", n, flush=True)
pairs = 0
for f in files:
    df = pd.read_csv(f, sep="\t")
    a = df.Gene_A.map(idx); b = df.Gene_B.map(idx)
    keep = a.notna() & b.notna()
    np.add.at(W, (a[keep].astype(int), b[keep].astype(int)), df.Weight[keep].values.astype(np.float32))
    np.add.at(W, (b[keep].astype(int), a[keep].astype(int)), df.Weight[keep].values.astype(np.float32))
    pairs += int(keep.sum())
print("pairs kept:", pairs, "| nonzeros in W:", int((W > 0).sum()), flush=True)
deg = (W > 0).sum(1)
print("genes with >=1 coexpr partner: %d / %d (%.1f%%)" % ((deg > 0).sum(), n, 100 * (deg > 0).mean()), flush=True)
print("degree quantiles:", np.percentile(deg, [50, 75, 90, 99]).astype(int), flush=True)
np.save(os.path.join(PIE, "coexpr_kernel.npy"), W)
print("saved", W.shape, flush=True)