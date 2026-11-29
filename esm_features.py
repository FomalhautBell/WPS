#!/usr/bin/env python3
"""Perturbation-side ESM features: PCA-64 of ESM-C 600M embeddings + presence bit.

Requires esm/worm_esmc600_gene_embeddings.sqlite, which is NOT in the repo
(154 MB); rebuild it with esm/build_worm_esmc600_embeddings.py.
"""
import sqlite3
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

DB = Path("esm/worm_esmc600_gene_embeddings.sqlite")


def load_esm(genes, dim=64, seed=0, db_path=None):
    db = sqlite3.connect(str(db_path or DB))
    rows = db.execute("SELECT wbid, embedding_dim, embedding FROM gene_embeddings").fetchall()
    db.close()
    dims = {int(r[1]) for r in rows}
    if len(dims) != 1:
        raise RuntimeError(f"mixed ESM dimensions: {dims}")
    mapping = {str(r[0]): np.frombuffer(r[2], dtype=np.float32) for r in rows}
    raw = np.zeros((len(genes), dims.pop()), np.float32)
    present = np.array([g in mapping for g in genes])
    for i, g in enumerate(genes):
        if present[i]:
            raw[i] = mapping[g]
    obs = raw[present].astype(np.float64)
    z = (obs - obs.mean(0)) / np.maximum(obs.std(0), 1e-8)
    pca = PCA(n_components=dim, svd_solver="randomized", iterated_power=7, random_state=seed)
    red = pca.fit_transform(z).astype(np.float32)
    red = (red - red.mean(0)) / np.maximum(red.std(0), 1e-6)
    out = np.zeros((len(genes), dim + 1), np.float32)
    out[present, :-1] = red
    out[:, -1] = present.astype(np.float32)
    return out, float(present.mean())
