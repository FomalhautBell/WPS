"""STRING v12.0 (C. elegans) gene graph and random-walk-with-restart diffusion profiles (shared by eval_string.py)."""
from __future__ import annotations
import numpy as np, pandas as pd, scipy.sparse as sp

EDGES = "data/string_6239_v12_wbgene_min400.tsv.gz"


def load_graph(extra_genes=()):
    E = pd.read_csv(EDGES, sep="\t")
    genes = sorted(set(E.gene1) | set(E.gene2) | set(extra_genes))
    ix = {g: i for i, g in enumerate(genes)}
    n = len(genes)
    r, c = [ix[g] for g in E.gene1], [ix[g] for g in E.gene2]
    sc = E.combined_score.values.astype(np.float64)
    Wraw = sp.coo_matrix((sc, (r, c)), shape=(n, n))
    Wraw = (Wraw + Wraw.T).tocsr()                       # symmetric, raw combined_score in [400, 999]
    W = Wraw.copy()
    W.data = W.data / 1000.0
    deg = np.asarray(W.sum(1)).ravel()
    P = sp.diags(np.where(deg > 0, 1.0 / np.maximum(deg, 1e-12), 0.0)) @ W      # row-stochastic (isolated rows = 0)
    return genes, ix, Wraw, P.tocsr()


def diffusion_profiles(P, start_idx, alpha, steps=8):
    """R = (1-alpha) * sum_{t<=steps} alpha^t e_p P^t for each start node (rows), dense float32."""
    n = P.shape[0]
    R0 = np.zeros((len(start_idx), n), np.float32)
    ok = np.asarray(start_idx) >= 0
    R0[np.where(ok)[0], np.asarray(start_idx)[ok]] = 1.0
    cur, acc = R0.copy(), (1 - alpha) * R0
    PT = P.T.tocsr()
    for t in range(1, steps + 1):
        cur = np.asarray((PT @ cur.T).T, dtype=np.float32)       # cur <- cur @ P
        acc += (1 - alpha) * (alpha ** t) * cur
    return acc


def cosine_rows(R, drop_self=None):
    """Cosine of the rows of R. If drop_self (start node index per row) is given, each profile's own entry is zeroed
    first, so the kernel compares neighbourhoods rather than being dominated by a node's own spike."""
    R = R.copy()
    if drop_self is not None:
        d = np.asarray(drop_self)
        ok = d >= 0
        R[np.where(ok)[0], d[ok]] = 0.0
    n = R / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-12)
    return (n @ n.T).astype(np.float64)
