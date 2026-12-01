"""Perturbation x 44-program activity matrix, with construct metadata."""
import numpy as np, pandas as pd

L = pd.read_csv("WPS-repo/data/z_post_publication_log2FoldChange_raw_mat_full_matrix.WBID.csv.gz",
                index_col=0)
L.columns = [c.strip('"') for c in L.columns]
L.index = [str(i).strip('"') for i in L.index]

t1 = pd.read_excel("/tmp/rew/supp_tables.xlsx", sheet_name="Supplementary Table 1")
t1["RNAi_WBID"] = t1.RNAi_WBID.astype(str)
meta_by_wb = t1.drop_duplicates("RNAi_WBID").set_index("RNAi_WBID")

is_wb = np.array([c.startswith("WBGene") for c in L.columns])
print("columns: %d | WBGene-style: %d | other: %d" % (len(L.columns), is_wb.sum(), (~is_wb).sum()), flush=True)

g = pd.read_csv("WPS-repo/data/rewiring_gep_genes.csv")
progs = sorted(g.program.dropna().unique())
have = set(L.index)
act = {}
coverage = {}
for p in progs:
    genes = [x for x in g.loc[g.program == p, "wbgene"] if x in have]
    coverage[p] = len(genes)
    if genes:
        act[p] = L.loc[genes].mean(0)
A = pd.DataFrame(act)
A.index.name = "construct"
A.to_csv("WPS-repo/data/rewiring_program_activity.csv", float_format="%.4f")

# construct metadata aligned to the matrix columns
rows = []
for c in L.columns:
    if c.startswith("WBGene") and c in meta_by_wb.index:
        r = meta_by_wb.loc[c]
        rows.append({"construct": c, "gene_name": r.RNAi_geneName, "wbgene": c,
                     "is_metabolic": bool(r.isMetabolic), "is_icel": bool(r.isICEL),
                     "is_responsive": bool(r.isResponsive),
                     "n_de": r.N_DE_targetExcluded})
    else:
        rows.append({"construct": c, "gene_name": "", "wbgene": "",
                     "is_metabolic": False, "is_icel": False, "is_responsive": False,
                     "n_de": np.nan})
M = pd.DataFrame(rows)
M.to_csv("WPS-repo/data/rewiring_program_activity_constructs.csv", index=False)

met = M.is_metabolic.to_numpy()
A.loc[met].to_csv("WPS-repo/data/rewiring_program_activity_metabolic.csv", float_format="%.4f")
z = (A - A.mean()) / A.std().replace(0, np.nan)
z.to_csv("WPS-repo/data/rewiring_program_activity_z.csv", float_format="%.4f")

print("activity matrix:", A.shape, "| metabolic construct rows:", int(met.sum()), flush=True)
print("unique metabolic genes:", M.loc[met, "wbgene"].replace("", np.nan).nunique(), flush=True)
print("programs covered:", len(act), "/", len(progs),
      "| genes used per program: min %d median %.0f max %d" % (min(coverage.values()),
      np.median(list(coverage.values())), max(coverage.values())), flush=True)
print("most variable programs:", A.std().sort_values(ascending=False).head(4).round(2).to_dict(), flush=True)