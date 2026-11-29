"""Control (empty-vector) pseudobulk mean expression from the WPS read counts."""
import numpy as np, pandas as pd, rdata, json

R = "migration/WPS/metabolicWPS_read_counts_dataset.Rdata"
print("parsing ...", flush=True)
conv = rdata.conversion.convert(rdata.parser.parse_file(R))
dc, md = conv["dataCollection"], conv["metaDataTable"]
ctl_ids = set(md.loc[md["note"].astype(str).str.contains("empty vector|empty-vector", case=False, na=False), "sampleID"].astype(str))
print("control samples in metadata:", len(ctl_ids), flush=True)

acc = {}
n_used = 0
for lib, df in dc.items():
    if not hasattr(df, "shape") or df.shape[0] < 1000:
        continue
    cols = [c for c in map(str, df.columns) if c in ctl_ids]
    if not cols:
        continue
    X = df[[c for c in df.columns if str(c) in ctl_ids]].to_numpy(dtype=np.float64)
    lib_size = X.sum(0)
    cpm = X / np.maximum(lib_size, 1) * 1e6
    logs = np.log1p(cpm).mean(1)
    for g, v in zip(map(str, df.index), logs):
        acc.setdefault(g, []).append(v)
    n_used += len(cols)
    print("  %-8s controls=%d genes=%d" % (lib, len(cols), df.shape[0]), flush=True)

mean = {g: float(np.mean(v)) for g, v in acc.items()}
print("genes with controls:", len(mean), "| library-samples used:", n_used, flush=True)
np.savez_compressed("migration/PIE/ctrl_means.npz", genes=np.array(sorted(mean)),
                    values=np.array([mean[g] for g in sorted(mean)], np.float32))
print("value quantiles:", np.round(np.percentile(list(mean.values()), [0, 50, 100]), 3), flush=True)