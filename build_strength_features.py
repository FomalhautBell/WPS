#!/usr/bin/env python3
"""Build the a-priori strength features used in STRENGTH_PREDICTION.md.

Outputs (data/):
  alliance_features_970.csv       n_pheno / has_lethal / has_sterile per perturbed gene
  cengen_tissue_profile_970.csv   41-cell-type expression profile (log1p CPM) per perturbed gene
  strength_features_970.csv       everything joined: expr, paralog, string, alliance, tissue columns

Inputs that are NOT rebuilt here (download with the URLs in the docstring):
  migration/PIE/alliance_phenotypes.jsonl   from https://www.alliancegenome.org/api/gene/WB:<id>/phenotypes
  migration/PIE/cengen_bulk.tsv             https://cengen.org/storage/Barrett_et_al_2022_CeNGEN_bulk_RNAseq_data.tsv
"""
import gzip, csv, json, os
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
PIE = Path("../migration/PIE")
LETAL = __import__("re").compile(r"lethal|dead|death|arrest|sterile|inviable|embryonic", __import__("re").I)
STERILE = __import__("re").compile(r"sterile|fertility|brood|gonad|germline|vulva", __import__("re").I)


def perts():
    with gzip.open(DATA / "z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz", "rt") as fh:
        return sorted(set(next(csv.reader(fh))[1:]))


def alliance(genes):
    rows = []
    p = PIE / "alliance_phenotypes.jsonl"
    if not p.exists():
        return pd.DataFrame({"gene": genes})
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        st = [s for s in (r.get("statements") or []) if s]
        rows.append({"gene": r["gene"], "n_pheno": r.get("n", 0) or 0,
                     "has_lethal": int(any(LETAL.search(s) for s in st)),
                     "has_sterile": int(any(STERILE.search(s) for s in st))})
    d = pd.DataFrame(rows).groupby("gene").max().reset_index()
    return d[d.gene.isin(genes)]


def cengen(genes):
    p = PIE / "cengen_bulk.tsv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, sep="\t", index_col=0)
    ct = pd.Series([c.split("r")[0] for c in df.columns], index=df.columns)
    agg = {c: df.to_numpy(dtype=np.float64)[:, (ct == c).to_numpy()].sum(1) for c in ct.unique()}
    A = pd.DataFrame(agg, index=df.index.astype(str))
    cpm = A.to_numpy() / np.maximum(A.to_numpy().sum(0), 1)[None, :] * 1e6
    prof = pd.DataFrame(np.log1p(cpm), index=A.index, columns=A.columns)
    prof.index.name = "gene"
    return prof.loc[[g for g in genes if g in prof.index]]


def main():
    genes = perts()
    al = alliance(genes)
    al.to_csv(DATA / "alliance_features_970.csv", index=False)
    prof = cengen(genes)
    if len(prof):
        prof.round(2).to_csv(DATA / "cengen_tissue_profile_970.csv")
    print("alliance %s | tissue %s" % (al.shape, prof.shape))


if __name__ == "__main__":
    main()