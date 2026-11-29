"""Build a worm preprocessed dir (controls-only) for PIE inference."""
import json, hashlib
from pathlib import Path
import numpy as np, pandas as pd, gzip, csv

ROOT = Path("migration/PIE")
OUT = ROOT / "worm_preprocessed"
OUT.mkdir(parents=True, exist_ok=True)

genes = list(pd.read_csv("WPS-repo/data/z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz",
                         usecols=[0], index_col=0).index.astype(str))
print("readout genes:", len(genes))

z = np.load(ROOT / "ctrl_means.npz", allow_pickle=False)
g2v = dict(zip([str(x) for x in z["genes"]], z["values"].astype(np.float32)))
missing = [g for g in genes if g not in g2v]
print("missing ctrl values:", len(missing))
vec = np.array([g2v.get(g, 0.0) for g in genes], np.float32)
ctrl = vec[None, :]

np.save(OUT / "ctrl_means.npy", ctrl)
sha = hashlib.sha256((OUT / "ctrl_means.npy").read_bytes()).hexdigest()
meta = {
    "format_version": 1,
    "dataset": "worm",
    "genes": genes,
    "context_to_id": {"celegans": 0},
    "pert_to_id": {},
    "pert_ensembl": {},
    "pert_kind": "gene",
    "control_label": "x.vector",
    "num_rows": 0,
    "num_genes": len(genes),
    "num_contexts": 1,
    "num_perts": 0,
    "controls_only": True,
    "tool_version": "pie-1.0.1",
    "array_sha256": {"ctrl_means.npy": sha},
}
(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
print("ctrl_means:", ctrl.shape, "range %.2f..%.2f" % (ctrl.min(), ctrl.max()))
print("wrote", OUT)