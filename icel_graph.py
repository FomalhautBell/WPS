"""iCEL1314 -> gene graph and heat-kernel proximities (shared by eval_icel.py)."""
from __future__ import annotations
import json, re, collections
import numpy as np, scipy.sparse as sp
from scipy.linalg import expm

ICEL = "data/iCEL1314.json"


def gene_graph(cut=40):
    """Adjacency (genes x genes, binary) of iCEL genes whose reactions share a non-currency metabolite."""
    m = json.load(open(ICEL))
    genes = [g["id"] for g in m["genes"]]
    gi = {g: i for i, g in enumerate(genes)}
    base = lambda x: re.sub(r"_[a-z]$", "", x)
    deg = collections.Counter()
    for r in m["reactions"]:
        for mid in set(map(base, r["metabolites"])):
            deg[mid] += 1
    currency = {k for k, v in deg.items() if v >= cut}
    mets = sorted({base(x) for r in m["reactions"] for x in r["metabolites"]} - currency)
    mi = {x: i for i, x in enumerate(mets)}
    GR = sp.lil_matrix((len(genes), len(m["reactions"])))
    RM = sp.lil_matrix((len(m["reactions"]), len(mets)))
    for j, r in enumerate(m["reactions"]):
        for g in set(re.findall(r"WBGene\d+", r["gene_reaction_rule"])):
            if g in gi:
                GR[gi[g], j] = 1
        for x in r["metabolites"]:
            if base(x) in mi:
                RM[j, mi[base(x)]] = 1
    GM = GR.tocsr() @ RM.tocsr()
    GM.data[:] = 1
    A = (GM @ GM.T).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    A.data[:] = 1
    return genes, A


def heat_kernel(A, beta):
    """exp(-beta * L_sym) for the (small, dense) gene graph; isolated nodes keep only the identity part."""
    d = np.asarray(A.sum(1)).ravel()
    inv = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    An = sp.diags(inv) @ A @ sp.diags(inv)
    L = np.eye(A.shape[0]) - An.toarray()
    return expm(-beta * L)
