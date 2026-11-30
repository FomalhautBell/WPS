#!/usr/bin/env python3
"""Per-construct knockdown fold change and the 427-control baseline expression.

Both come from the raw read counts (metabolicWPS_read_counts_dataset.Rdata), because the
published DE matrix masks each construct's own target cell: the target gene's log2FC there
has median -0.015 and only 5.8% fall below -0.5, i.e. it is not usable as a knockdown measure.

Outputs (run from the repo root):
  data/ctrl_expression_427.csv.gz     gene, mean log1p(CPM) over the 427 empty-vector samples
  data/knockdown_by_construct.csv     WBGene, RNAiID, n_samples, ctrl_cpm, kd_cpm, target_log2fc
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import rdata

RDATA = Path(os.environ.get("WPS_RDATA", "migration/WPS/metabolicWPS_read_counts_dataset.Rdata"))
OUT = Path("data")


def main():
    conv = rdata.conversion.convert(rdata.parser.parse_file(RDATA))
    dc, md = conv["dataCollection"], conv["metaDataTable"]
    ctl_ids = set(md.loc[md["note"].astype(str).str.contains("empty vector|empty-vector", case=False, na=False),
                         "sampleID"].astype(str))

    samples = {}
    ctrl_acc = {}
    for lib, df in dc.items():
        if not hasattr(df, "shape") or df.shape[0] < 1000:
            continue
        X = df.to_numpy(dtype=np.float64)
        cpm = X / np.maximum(X.sum(0), 1.0) * 1e6
        genes = np.array([str(g) for g in df.index])
        for j, s in enumerate(map(str, df.columns)):
            samples[s] = (genes, cpm[:, j])
    for s in ctl_ids & set(samples):
        g, v = samples[s]
        for gi, val in zip(g, v):
            ctrl_acc.setdefault(gi, []).append(val)
    ctrl = {g: float(np.mean(v)) for g, v in ctrl_acc.items()}

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"gene": sorted(ctrl),
                  "ctrl_log1p_cpm": [float(np.log1p(ctrl[g])) for g in sorted(ctrl)]}).to_csv(
        OUT / "ctrl_expression_427.csv.gz", index=False, compression="gzip")

    rows = []
    for wb, sub in md.dropna(subset=["RNAi_WBID"]).groupby("RNAi_WBID"):
        sid = [s for s in sub["sampleID"].astype(str) if s in samples and s not in ctl_ids]
        if not sid or str(wb) not in ctrl or ctrl[str(wb)] <= 0:
            continue
        per_gene = {}
        for s in sid:
            g, v = samples[s]
            for gi, val in zip(g, v):
                per_gene.setdefault(gi, []).append(val)
        kd = per_gene.get(str(wb))
        if kd is None:
            continue
        rows.append({"WBGene": str(wb), "RNAiID": str(sub["RNAiID"].iloc[0]), "n_samples": len(sid),
                     "ctrl_cpm": ctrl[str(wb)], "kd_cpm": float(np.mean(kd)),
                     "target_log2fc": float(np.log2((np.mean(kd) + 1) / (ctrl[str(wb)] + 1)))})
    pd.DataFrame(rows).to_csv(OUT / "knockdown_by_construct.csv", index=False)
    print("wrote %d control genes and %d constructs" % (len(ctrl), len(rows)))


if __name__ == "__main__":
    main()