#!/usr/bin/env python3
"""Build the controls-only worm preprocessed dir PIE expects (meta.json + ctrl_means.npy)."""
import hashlib, json, os
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(os.environ.get("PIE_WORK", "../pie_work"))
OUT = WORK / "worm_preprocessed"
DUALFDR = "data/z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz"


def main():
    genes = list(pd.read_csv(DUALFDR, usecols=[0], index_col=0).index.astype(str))
    z = np.load(WORK / "ctrl_means.npz", allow_pickle=False)
    values = dict(zip([str(g) for g in z["genes"]], z["values"].astype(np.float32)))
    missing = [g for g in genes if g not in values]
    ctrl = np.array([[values.get(g, 0.0) for g in genes]], np.float32)

    OUT.mkdir(parents=True, exist_ok=True)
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
    print("wrote %s: %d genes, %d without ctrl value" % (OUT, len(genes), len(missing)))


if __name__ == "__main__":
    main()