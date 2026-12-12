"""Rebuild mean log2FC exports from tracked data. Run from the repository root."""
import pandas as pd

import eval_protocol as ep
from eval_stratum import PRE, _header


def construct_metadata(column_names):
    """Keep the original activity row names as aliases. Join real identities by position."""
    raw = _header(ep.LFC_PATH)
    keys = _header(PRE)
    if keys != _header(ep.DATA / "z_post_publication_log2FoldChange_raw_mat_full_matrix.csv.gz"):
        raise ValueError("RNAi columns differ between Wald and log2FC")
    if len(set(keys)) != len(raw) or len(keys) != len(raw):
        raise ValueError("missing or duplicate RNAi keys")
    meta = pd.DataFrame({"construct": column_names, "rnai_id": keys, "wbgene": raw})
    meta["wbgene"] = meta.wbgene.where(meta.wbgene.str.startswith("WBGene"))
    ann = pd.read_csv(ep.DATA / "rewiring_annotations.csv", dtype={"is_responsive": "boolean"})
    gene = ann.set_index("wbgene")
    if not gene.index.is_unique:
        raise ValueError("duplicate WBID annotation")
    for field in ("gene_name", "is_metabolic", "is_icel"):
        meta[field] = meta.wbgene.map(gene[field])
    if meta.loc[meta.wbgene.notna(), "is_metabolic"].isna().any():
        raise ValueError("incomplete gene annotations")

    # Supplementary Table 5 identifies individual responsive constructs, including twins.
    table = pd.read_csv(ep.DATA / "rewiring_perturbation_clusters.csv")
    table["rnai_id"] = table.rnai_id.str.replace(" ", "_", regex=False)
    table["is_responsive"] = True
    fields = ["rnai_id", "wbgene", "is_responsive", "n_de"]
    labels = pd.concat([table[fields], ann[fields].dropna(subset=["rnai_id"])], ignore_index=True)
    labels = labels.drop_duplicates().set_index("rnai_id")
    if not labels.index.is_unique:
        raise ValueError("conflicting construct labels")
    if not labels.wbgene.eq(meta.set_index("rnai_id").wbgene.reindex(labels.index)).all():
        raise ValueError("RNAi key and WBID disagree")
    for field in ("is_responsive", "n_de"):
        meta[field] = meta.rnai_id.map(labels[field])
    return meta


def main():
    L = pd.read_csv(ep.LFC_PATH, index_col=0)
    meta = construct_metadata(L.columns)
    genes = pd.read_csv(ep.DATA / "rewiring_gep_genes.csv")
    activity = pd.DataFrame({
        name: L.loc[part.wbgene[part.wbgene.isin(L.index)]].mean(axis=0)
        for name, part in genes.groupby("program")
    })
    activity.index.name = "construct"
    if activity.shape[1] != 44 or activity.isna().all().any():
        raise ValueError("incomplete program membership")
    activity.to_csv(ep.DATA / "rewiring_program_activity.csv", float_format="%.4f")
    meta.to_csv(ep.DATA / "rewiring_program_activity_constructs.csv", index=False)
    metabolic = activity.loc[meta.is_metabolic.eq(True).to_numpy(dtype=bool, na_value=False)]
    metabolic.to_csv(ep.DATA / "rewiring_program_activity_metabolic.csv", float_format="%.4f")
    z = (activity - activity.mean()) / activity.std().replace(0, float("nan"))
    z.to_csv(ep.DATA / "rewiring_program_activity_z.csv", float_format="%.4f")
    print("activity:", activity.shape, "metabolic:", metabolic.shape)


if __name__ == "__main__":
    main()
