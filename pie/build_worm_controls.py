#!/usr/bin/env python3
"""Control (empty-vector) pseudobulk mean expression -> ctrl_means.npz."""
import os
from pathlib import Path

import numpy as np
import rdata

RDATA = Path(os.environ.get("WPS_RDATA", "migration/WPS/metabolicWPS_read_counts_dataset.Rdata"))
OUT = Path(os.environ.get("PIE_WORK", "../pie_work")) / "ctrl_means.npz"


def main():
    print("parsing", RDATA, flush=True)
    conv = rdata.conversion.convert(rdata.parser.parse_file(RDATA))
    dc, md = conv["dataCollection"], conv["metaDataTable"]
    ctl = md.loc[md["note"].astype(str).str.contains("empty vector|empty-vector", case=False, na=False), "sampleID"]
    ctl_ids = set(ctl.astype(str))
    print("control samples in metadata:", len(ctl_ids), flush=True)

    acc: dict[str, list[float]] = {}
    used = 0
    for lib, df in dc.items():
        if not hasattr(df, "shape") or df.shape[0] < 1000:
            continue
        cols = [c for c in df.columns if str(c) in ctl_ids]
        if not cols:
            continue
        X = df[cols].to_numpy(dtype=np.float64)
        logs = np.log1p(X / np.maximum(X.sum(0), 1.0) * 1e6).mean(1)   # CPM then log1p, mean over controls
        for gene, value in zip(map(str, df.index), logs):
            acc.setdefault(gene, []).append(value)
        used += len(cols)
        print("  %-8s controls=%d" % (lib, len(cols)), flush=True)

    genes = sorted(acc)
    values = np.array([np.mean(acc[g]) for g in genes], np.float32)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, genes=np.array(genes), values=values)
    print("wrote %s: %d genes from %d control samples" % (OUT, len(genes), used), flush=True)


if __name__ == "__main__":
    main()