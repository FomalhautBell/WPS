#!/usr/bin/env python3
"""Aggregate the Cao 2017 whole-animal atlas into a gene x cell-type matrix.

NOTE ON STAGE: this atlas is L2 larvae. WPS harvests gravid adults (~63 h post-L1), so the
matrix is NOT stage-matched; see ABSTENTION_AND_POWER.md. Kept for reproducibility of the
larval-atlas experiment and as a template for the adult atlas once it is quantified.

Download (31 MB + 2 MB):
  https://bis.zju.edu.cn/cellatlas/data/caenorhabditis-elegans-cell-atlas/Caenorhabditis_elegans_dge.txt.gz
  https://bis.zju.edu.cn/cellatlas/data/caenorhabditis-elegans-cell-atlas/Caenorhabditis_elegans_annotation.txt

Writes data/cao_tissue_expression.csv (genes x 28 cell types, log1p CPM).
"""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

P = Path("../migration/PIE")
OUT = Path("data")


def main():
    ann = pd.read_csv(P / "cao_annotation.txt", sep="\t")
    with gzip.open(P / "cao_dge.txt.gz", "rt") as fh:
        cells = fh.readline().rstrip("\n").split("\t")[1:]
    ct = ann.set_index("Cell").Celltype
    types = sorted(set(ct.loc[c] for c in cells if c in ct.index))
    cols = {t: [i for i, c in enumerate(cells) if ct.get(c) == t] for t in types}
    print("cells %d | types %d | per-type %d-%d" % (len(cells), len(types),
                                                    min(map(len, cols.values())), max(map(len, cols.values()))))

    acc, genes = None, []
    for k, chunk in enumerate(pd.read_csv(P / "cao_dge.txt.gz", sep="\t", index_col=0, chunksize=400)):
        X = chunk.to_numpy(dtype=np.float32)
        genes.extend(map(str, chunk.index))
        row = np.column_stack([X[:, idx].sum(1) for idx in cols.values()])
        acc = row if acc is None else np.vstack([acc, row])
        if (k + 1) % 10 == 0:
            print("  chunk", k + 1, acc.shape, flush=True)

    cpm = acc / np.maximum(acc.sum(0), 1)[None, :] * 1e6
    prof = pd.DataFrame(np.log1p(cpm), index=genes, columns=types).round(2)
    prof.index.name = "gene"
    prof.to_csv(OUT / "cao_tissue_expression.csv", float_format="%.2f")
    print("wrote", prof.shape)


if __name__ == "__main__":
    main()