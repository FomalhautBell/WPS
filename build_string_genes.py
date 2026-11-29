#!/usr/bin/env python3
"""STRING v12.0 (C. elegans, taxon 6239) -> undirected gene-level edge list keyed by WBGene.

Inputs : 6239.protein.links.v12.0.txt.gz, 6239.protein.aliases.v12.0.txt.gz (https://stringdb-downloads.org/download/...)
Mapping: every STRING protein carries exactly one WBGene alias in v12.0 (0 ambiguous), so isoforms collapse onto genes;
         a gene pair keeps the MAX combined_score over its isoform pairs.
Output : data/string_6239_v12_wbgene_min400.tsv.gz  (gene1, gene2, combined_score >= 400; each pair once)
Usage  : python build_string_genes.py <dir with the two STRING files>
"""
import gzip, sys
import numpy as np, pandas as pd

d = sys.argv[1].rstrip("/") + "/"
wb = {}
for line in gzip.open(d + "6239.protein.aliases.v12.0.txt.gz", "rt"):
    if line[0] != "#":
        p, a, _ = line.rstrip("\n").split("\t")
        if a.startswith("WBGene"):
            wb[p] = a
L = pd.read_csv(d + "6239.protein.links.v12.0.txt.gz", sep=" ")
L = L[L.combined_score >= 400]
L["g1"], L["g2"] = L.protein1.map(wb), L.protein2.map(wb)
L = L.dropna(subset=["g1", "g2"])
L = L[L.g1 != L.g2]
a = np.where(L.g1 < L.g2, L.g1, L.g2)
b = np.where(L.g1 < L.g2, L.g2, L.g1)
E = pd.DataFrame({"gene1": a, "gene2": b, "combined_score": L.combined_score.values})
E = E.groupby(["gene1", "gene2"], as_index=False).combined_score.max()
E.to_csv("data/string_6239_v12_wbgene_min400.tsv.gz", sep="\t", index=False)
print("gene pairs (score>=400):", len(E), " genes:", len(set(E.gene1) | set(E.gene2)))
print(E.combined_score.describe().round(0).to_dict())
