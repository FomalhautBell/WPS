"""Readout-side module membership matrices (prior knowledge) and module operators, shared by the explore_* scripts."""
import numpy as np, pandas as pd
import eval_tree as et


def membership_wormcat(genes, level):
    """(readouts x modules) 0/1 matrix of WormCat nodes at `level` (cumulative path); unannotated genes have no module."""
    paths = et.load_wormcat(list(genes))
    key = ["/".join(p[:level]) if all(x is not None for x in p[:level]) else None for p in paths]
    codes = {k: i for i, k in enumerate(sorted({k for k in key if k}))}
    M = np.zeros((len(genes), len(codes)), np.float32)
    for i, k in enumerate(key):
        if k:
            M[i, codes[k]] = 1
    return M


def membership_wormpath(genes, level):
    pos = {g: i for i, g in enumerate(genes)}
    sh = pd.read_excel("wormpath/GeneSetsAtFourLevels_WBID.xls", sheet_name=None, header=None)[f"LEVEL {level}"]
    M = np.zeros((len(genes), len(sh)), np.float32)
    for j, r in enumerate(sh.itertuples(index=False)):
        for g in str(r[1]).split(";"):
            if g in pos:
                M[pos[g], j] = 1
    return M


def module_blend(S, M, lam):
    """Blend each readout's score with the mean score of its module(s); readouts without a module are unchanged."""
    size = np.maximum(M.sum(0), 1)
    mean = (S @ M) / size
    cnt = M.sum(1)
    back = (mean @ M.T) / np.maximum(cnt, 1)[None, :]
    return np.where(cnt[None, :] > 0, (1 - lam) * S + lam * back, S)
