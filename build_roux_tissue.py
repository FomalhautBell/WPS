"""Pseudobulk day-1 adult nuclei per broad tissue, using the paper markers (Table S2)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

P = Path("migration/PIE")
D1 = P / "roux_d1"
S1 = "/Users/fomalhautworuo/Downloads/mmc2.xlsx"
S2 = "/Users/fomalhautworuo/Downloads/mmc3.xlsx"


def read_clusters():
    s1 = pd.read_excel(S1, sheet_name="final cluster annotations")
    cluster = s1["Cluster ID"].astype(str).str.replace("cluster_", "", regex=False)
    tissue_of = {c: str(t) for c, t in zip(cluster, s1["Tissue type (higher degree)"])}
    s2 = pd.ExcelFile(S2)
    sheets = [s for s in s2.sheet_names if s not in ("legends", "ubiquitous genes")]
    out = {}
    for sh in sheets:
        t = pd.read_excel(S2, sheet_name=sh)
        gcol = "marker genes" if "marker genes" in t.columns else t.columns[0]
        lcol = "logfoldchanges" if "logfoldchanges" in t.columns else t.columns[2]
        genes, wts = [], []
        for g, l in zip(t[gcol], t[lcol]):
            try:
                l = float(l)
            except Exception:
                continue
            if np.isfinite(l) and l > 0:
                genes.append(str(g))
                wts.append(min(l, 10.0))
        if genes:
            out[sh] = (tissue_of.get(sh, "nan"), genes, np.array(wts, float))
    return out


def main():
    cl = read_clusters()
    names = sorted(cl)
    print("clusters:", len(names), "| tissues:", len({cl[c][0] for c in names}), flush=True)

    mats, tissues, genes_all = [], [], None
    for gsm in ("GSM6338211", "GSM6338216"):
        mm = list(D1.glob(gsm + "_matrix_*.mtx.gz"))[0]
        ftf = list(D1.glob(gsm + "_features_*.tsv.gz"))[0]
        feat = pd.read_csv(ftf, sep="\t", header=None, names=["id", "name", "type"])
        X = mmread(str(mm)).tocsr().T.tocsr()
        lib = np.asarray(X.sum(1)).ravel()
        Xn = sparse.csr_matrix(sparse.diags(1e4 / np.maximum(lib, 1)) @ X)
        Xn.data = np.log1p(Xn.data)
        mu = np.asarray(Xn.mean(0)).ravel()
        gi = {n: i for i, n in enumerate(feat.name.astype(str))}
        M = np.zeros((X.shape[1], len(names)), np.float32)
        for j, c in enumerate(names):
            _, gs, ws = cl[c]
            idx = [gi[g] for g in gs if g in gi]
            if idx:
                M[idx, j] = 1.0
        scores = (Xn @ sparse.csr_matrix(M)).toarray().astype(np.float32) - (mu @ M)[None, :]
        z = (scores - scores.mean(0)) / np.maximum(scores.std(0), 1e-6)
        assign = [cl[names[b]][0] for b in z.argmax(1)]
        print(gsm, X.shape, "->", pd.Series(assign).value_counts().head(10).to_dict(), flush=True)
        mats.append(X)
        tissues.extend(assign)
        genes_all = [str(g) for g in feat.name]

    X = sparse.vstack(mats).tocsr()
    tissues = np.array(tissues)
    print("combined:", X.shape, "|", pd.Series(tissues).value_counts().to_dict(), flush=True)
    rows = []
    for t in sorted(set(tissues)):
        s = np.asarray(X[tissues == t].sum(0)).ravel()
        cpm = s / max(s.sum(), 1) * 1e6
        rows.append(pd.Series(np.log1p(cpm), index=genes_all, name=t))
    prof = pd.concat(rows, axis=1).round(3)
    prof.index.name = "gene"
    prof.to_csv(P / "roux_day1_tissue_profile.csv")
    print("wrote", prof.shape, flush=True)


if __name__ == "__main__":
    main()