#!/usr/bin/env python3
"""Single evaluation protocol for WPS: delta-AP versus the marginal baseline.

Labels   : hard DE calls, fixed and external (never re-estimated per fold).
             dualfdr (default) : published dualFDR < --fdr-threshold (NaN = not significant)
             portal            : dualFDR < 0.1 and |log2FC| >= log2(1.5), the Walhout-lab
                                 portal's DEG rule; the cos matrix is a strict subset of it
             cos               : non-zero entries of the cosine-similarity input matrix
Units    : one matrix column = one RNAi construct. 37 WBIDs have >1 construct (43 extra
           columns). Conditions are therefore labelled by the RAW header WBID (pandas
           silently renames duplicates to 'X.1', which would hide them from the grouping).
Splits   : repeated K-fold grouped by raw WBID (asserted: no WBID in both train and test).
Baseline : marginal = per-readout positive rate in the training conditions.
Metric   : (AP primary; R-precision secondary) for every held-out construct with
           >= MIN_POS positives, model minus marginal. Repeats are averaged per construct,
           constructs are averaged per WBID, and the 95% CI is a bootstrap over WBIDs.
Fixed    : hyper-parameters are set below and NOT tuned on held-out folds.
Control  : --shuffle-control permutes annotations across conditions; any model that still
           beats marginal there has a leak.
Options  : --tested-only      score only readouts that were actually tested (dualFDR is NaN
                              for ~29% of pairs; by default NaN counts as a negative)
           --exclude-flagged  drop WBIDs whose identity QC is swap/error in the metadata

Output goes to results/eval_v2/eval_protocol_<labels>[_testedonly][_noflagged]/ and an existing
run is never overwritten unless --overwrite is given.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

DATA = Path("data")
RESULTS = Path("results/eval_v2")
LABEL_SOURCES = {
    "dualfdr": DATA / "z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz",
    "portal": DATA / "z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz",
    "cos": DATA / "cosineSimilarity_inputMat_stationery_metabolic.csv.gz",
}
LFC_PATH = DATA / "z_post_publication_log2FoldChange_raw_mat_full_matrix.WBID.csv.gz"
METADATA = DATA / "rdata_metaDataTable_RNAiID_WBID.csv"
GAF = "worm_go/CAEEL-mod.gaf.gz"
OBO = "worm_go/go-basic.obo"
MIN_POS = 10           # eligibility threshold (primary); 5 and 20 reported as sensitivity
K_NEIGHBORS = 31       # fixed
RIDGE_ALPHA = 10.0     # fixed
BILINEAR_ALPHA = 10.0  # fixed; readout-side ridge shares the same lambda
TERM_MIN, TERM_MAX = 2, 150
RESP_MIN = 5           # hurdle: a training construct is "responsive" if it has >= RESP_MIN positives
BASE_MODELS = ("knn", "ridge")
RESP_MODELS = ("marginal_resp", "knn_resp", "ridge_resp")   # trained on responsive constructs only
MODELS = BASE_MODELS + RESP_MODELS + ("bilinear",)
GATE_THRESHOLDS = (1, 10)
LOG2_1P5 = float(np.log2(1.5))


def _open(path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path, newline="")


def read_matrix(path):
    """(raw WBIDs of the columns, readout ids, values[readout, column]); duplicates NOT renamed."""
    with _open(path) as fh:
        raw = next(csv.reader(fh))[1:]
    df = pd.read_csv(path, index_col=0)
    if df.shape[1] != len(raw):
        raise RuntimeError(f"{path}: header/column mismatch")
    return raw, list(df.index.astype(str)), df.to_numpy(dtype=float)


def occurrence_align(target, source):
    """Column indices into `source` matching `target` by WBID, k-th occurrence to k-th occurrence."""
    pos, used = collections.defaultdict(list), collections.Counter()
    for j, c in enumerate(source):
        pos[c].append(j)
    idx = []
    for c in target:
        if used[c] >= len(pos[c]):
            raise ValueError(f"cannot align {c} (occurrence {used[c] + 1})")
        idx.append(pos[c][used[c]])
        used[c] += 1
    return idx


def load_labels(kind="dualfdr", fdr_threshold=0.05):
    """Return (wbids, readouts, Y[construct, readout] in {0,1}, tested[construct, readout] or None)."""
    raw, readouts, V = read_matrix(LABEL_SOURCES[kind])
    V = V.T
    if kind == "cos":
        return raw, readouts, (V != 0).astype(np.uint8), None
    tested = ~np.isnan(V)
    if kind == "dualfdr":
        Y = np.nan_to_num(V, nan=1.0) < fdr_threshold
    else:  # portal
        lraw, lreadouts, L = read_matrix(LFC_PATH)
        if lreadouts != readouts:
            raise ValueError("log2FC and dualFDR readout order differ")
        cols = occurrence_align(raw, lraw)
        Y = (np.nan_to_num(V, nan=1.0) < 0.1) & (np.abs(np.nan_to_num(L[:, cols].T)) >= LOG2_1P5)
    return raw, readouts, Y.astype(np.uint8), tested


def flagged_wbids():
    """WBIDs with a swap/error identity-QC (or invalid RNAi) in any metadata row."""
    m = pd.read_csv(METADATA).dropna(subset=["RNAi_WBID"])
    bad = m.RNAi_identity_QC.isin(["swap", "error"]) | (m.isValidRNAi.astype(str) == "False")
    return set(m.loc[bad, "RNAi_WBID"])


def _go_ann():
    """Gene -> GO term set (with ancestors), parsed once per process."""
    cache = getattr(_go_ann, "_cache", None)
    if cache is not None:
        return cache
    parents, cur = collections.defaultdict(set), None
    for line in open(OBO):
        line = line.strip()
        if line == "[Term]":
            cur = None
        elif line.startswith("id: GO:"):
            cur = line[4:]
        elif line.startswith("is_a: ") and cur:
            parents[cur].add(line[6:].split()[0])
    memo = {}

    def anc(t):
        if t not in memo:
            s = {t}
            for p in parents.get(t, ()):
                s |= anc(p)
            memo[t] = s
        return memo[t]

    ann = collections.defaultdict(set)
    for line in gzip.open(GAF, "rt"):
        if line[0] == "!":
            continue
        f = line.split("\t")
        if "NOT" not in f[3]:
            ann[f[1]] |= anc(f[4])
    _go_ann._cache = ann
    return ann


def _term_space(ann, genes):
    """Sorted GO terms whose occurrence count over `genes` is in [TERM_MIN, TERM_MAX]."""
    counts = collections.Counter(t for g in set(genes) for t in ann.get(g, ()))
    return sorted(t for t, n in counts.items() if TERM_MIN <= n <= TERM_MAX)


def _build(ann, genes, terms):
    pos = {t: i for i, t in enumerate(terms)}
    X = np.zeros((len(genes), len(terms)), np.float32)
    for i, g in enumerate(genes):
        for t in ann.get(g, ()):
            j = pos.get(t)
            if j is not None:
                X[i, j] = 1.0
    return X


def go_features(genes):
    """Perturbation-side GO matrix; terms are defined on the perturbed genes."""
    ann = _go_ann()
    return _build(ann, genes, _term_space(ann, genes))


def go_shared_features(pert_genes, readout_genes):
    """Both sides in one GO space (terms defined on the perturbed genes).

    The bilinear model needs a shared feature space, so the readout matrix reuses
    exactly the perturbation-side term set rather than deriving its own.
    """
    ann = _go_ann()
    terms = _term_space(ann, pert_genes)
    return _build(ann, pert_genes, terms), _build(ann, readout_genes, terms)

def predict(model, Xtr, Ytr, Xte, marg):
    """Scores (n_test x n_readouts). Rows without annotation fall back to marginal."""
    norm = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    A, B = norm(Xtr), norm(Xte)
    has = Xte.sum(1) > 0
    if model == "knn":
        S = B @ A.T
        out = np.tile(marg, (len(Xte), 1))
        for a in np.where(has)[0]:
            idx = np.argsort(-S[a], kind="stable")[:K_NEIGHBORS]
            w = S[a, idx]
            if w.sum() > 0:
                out[a] = (w[:, None] * Ytr[idx]).sum(0) / w.sum()
    elif model == "ridge":
        mu = Ytr.mean(0)   # dual ridge on centred labels; exact, no tuning
        K = A @ A.T + RIDGE_ALPHA * np.eye(len(A))
        coef = np.linalg.solve(K, Ytr - mu)
        out = mu + (B @ A.T) @ coef
        out[~has] = marg
    else:
        raise ValueError(model)
    return out + 1e-6 * marg  # deterministic tie-break by marginal


def r_precision(y, score):
    """Precision among the top-n scored readouts, n = number of true positives.
    The cutoff uses the true count and does not evaluate count prediction."""
    n = int(y.sum())
    return float(y[np.argsort(-score, kind="stable")[:n]].sum() / n)


def gate_scores(Xtr, ytr, Xte):
    """Construct-level 'does this perturbation respond at all' score (dual ridge on the indicator)."""
    norm = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    A, B = norm(Xtr), norm(Xte)
    mu = ytr.mean()
    coef = np.linalg.solve(A @ A.T + RIDGE_ALPHA * np.eye(len(A)), ytr - mu)
    return mu + (B @ A.T) @ coef


def group_folds(groups, folds, seed, indices=None):
    """Shuffle WBIDs, not rows. Returned indices always refer to the full matrix."""
    groups = np.asarray(groups)
    idx = np.arange(len(groups)) if indices is None else np.asarray(indices)
    cv = GroupKFold(folds, shuffle=True, random_state=int(seed) % (2**32))
    for train, test in cv.split(idx, groups=groups[idx]):
        tr, te = idx[train], idx[test]
        if not set(groups[tr]).isdisjoint(groups[te]):
            raise ValueError("WBID overlap")
        yield tr, te


def outer_tasks(groups, repeats, folds, seed):
    tasks = []
    seen = set()
    for r in range(repeats):
        splits = list(group_folds(groups, folds, seed + r))
        partition = frozenset(frozenset(te) for _, te in splits)
        if partition in seen:
            raise ValueError("repeated outer partition: change seed or reduce repeats")
        seen.add(partition)
        for fold, (tr, te) in enumerate(splits):
            tasks.append((r, fold, tr, te, seed))
    return tasks


def fold_manifest(groups, tasks):
    return pd.DataFrame([(r, fold, int(i), groups[i]) for r, fold, _, te, _ in tasks for i in te],
                        columns=["repeat", "fold", "col", "wbid"])


def run(Y, X, groups, repeats, folds, seed, tested=None, Xr=None):
    """X = perturbation-side features; Xr (optional) = readout-side features for bilinear."""
    rows, gate = [], []
    norm = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    if Xr is not None:
        from scipy.linalg import cho_factor
        Br = norm(Xr)
        Gr_c = cho_factor(Br.T @ Br + BILINEAR_ALPHA * np.eye(Br.shape[1]))
    for r, fold, tr, te, _ in outer_tasks(groups, repeats, folds, seed):
        marg = Y[tr].mean(0)
        scores = {m: predict(m, X[tr], Y[tr], X[te], marg) for m in BASE_MODELS}
        if Xr is not None:
            from scipy.linalg import cho_factor, cho_solve
            A = norm(X[tr])
            Gp_c = cho_factor(A.T @ A + BILINEAR_ALPHA * np.eye(A.shape[1]))
            M = A.T @ (Y[tr] - marg) @ Br
            W = cho_solve(Gp_c, cho_solve(Gr_c, M.T).T)
            S_bil = norm(X[te]) @ W @ Br.T + marg
            S_bil[X[te].sum(1) == 0] = marg
            scores["bilinear"] = S_bil
        resp = Y[tr].sum(1) >= RESP_MIN          # training-side hurdle; test labels never used
        marg_r = Y[tr][resp].mean(0)
        scores["marginal_resp"] = np.tile(marg_r, (len(te), 1))
        for m in BASE_MODELS:
            scores[f"{m}_resp"] = predict(m, X[tr][resp], Y[tr][resp], X[te], marg_r)
        for thr in GATE_THRESHOLDS:
            g = gate_scores(X[tr], (Y[tr].sum(1) >= thr).astype(float), X[te])
            gate += [{"repeat": r, "fold": fold, "col": int(i), "wbid": groups[i], "thr": thr,
                      "y": int(Y[i].sum() >= thr), "score": float(v)} for i, v in zip(te, g)]
        for a, i in enumerate(te):
            if Y[i].sum() < 5:
                continue
            sel = tested[i] if tested is not None else slice(None)
            y = Y[i][sel]
            if y.sum() < 1:   # all positives untested-masked cannot happen (untested => 0), guard anyway
                continue
            row = {"repeat": r, "fold": fold, "col": int(i), "wbid": groups[i], "npos": int(y.sum()),
                   "n_scored": int(len(y)), "ap_marginal": average_precision_score(y, marg[sel]),
                   "rp_marginal": r_precision(y, marg[sel])}
            for m in MODELS:
                if m not in scores:   # e.g. bilinear when no readout features were passed
                    continue
                row[f"ap_{m}"] = average_precision_score(y, scores[m][a][sel])
                row[f"rp_{m}"] = r_precision(y, scores[m][a][sel])
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(gate)


def _cluster_boot(values, clusters, n=2000, seed=0):
    """Mean and 95% CI of `values` resampling whole clusters (WBIDs)."""
    rng = np.random.default_rng(seed)
    ids, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(ids))
    cnt = np.bincount(inv, minlength=len(ids))
    bs = np.empty(n)
    for b in range(n):
        s = rng.integers(0, len(ids), len(ids))
        bs[b] = sums[s].sum() / cnt[s].sum()
    return values.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def gate_auc(gate, seed=0):
    g = gate.groupby(["thr", "col", "wbid"]).mean(numeric_only=True).reset_index()   # collapse repeats
    rng, out = np.random.default_rng(seed), {}
    for thr, d in g.groupby("thr"):
        y, sc = d.y.values, d.score.values
        ids, inv = np.unique(d.wbid.values, return_inverse=True)
        members = [np.where(inv == k)[0] for k in range(len(ids))]
        bs = []
        for _ in range(1000):
            i = np.concatenate([members[k] for k in rng.integers(0, len(ids), len(ids))])
            if 0 < y[i].sum() < len(i):
                bs.append(roc_auc_score(y[i], sc[i]))
        out[f"responsive_ge_{thr}"] = {"n_constructs": len(y), "n_wbids": len(ids), "n_responsive": int(y.sum()),
            "auc": float(roc_auc_score(y, sc)), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return out


def summarise(df, min_pos, seed=0):
    d = df[df.npos >= min_pos].groupby(["col", "wbid"]).mean(numeric_only=True).reset_index()  # repeats -> construct
    d = d.groupby("wbid").mean(numeric_only=True)                                               # constructs -> WBID
    clusters = d.index.values
    out = []
    present = [m for m in MODELS if f"ap_{m}" in d.columns]
    for m in ("marginal",) + tuple(present):
        row = {"model": m, "min_pos": min_pos, "n_wbids": len(d)}
        for k in ("ap", "rp"):
            row[k] = d[f"{k}_{m}"].mean()
            if m != "marginal":
                diff = (d[f"{k}_{m}"] - d[f"{k}_marginal"]).values
                mean, lo, hi = _cluster_boot(diff, np.arange(len(diff)), seed=seed)   # one row per WBID
                row.update({f"delta_{k}": mean, f"{k}_ci95_low": lo, f"{k}_ci95_high": hi})
        if m != "marginal":
            row["frac_wbids_improved_ap"] = ((d[f"ap_{m}"] - d["ap_marginal"]) > 0).mean()
        out.append(row)
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--labels", choices=sorted(LABEL_SOURCES), default="dualfdr")
    p.add_argument("--fdr-threshold", type=float, default=0.05, help="FDR cut used when --labels dualfdr")
    p.add_argument("--shuffle-control", action="store_true", help="permute annotations across constructs")
    p.add_argument("--tested-only", action="store_true", help="score only readouts with a non-NaN dualFDR")
    p.add_argument("--exclude-flagged", action="store_true", help="drop WBIDs with swap/error identity QC")
    p.add_argument("--out", type=Path, default=None, help="default: results/eval_v2/eval_protocol_<labels>[...]")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.tested_only and a.labels == "cos":
        p.error("--tested-only needs dualFDR NaNs; the cos matrix has no tested mask")
    suffix = ("" if a.labels != "dualfdr" or a.fdr_threshold == 0.05 else f"_fdr{a.fdr_threshold:g}")
    suffix += ("_testedonly" if a.tested_only else "") + ("_noflagged" if a.exclude_flagged else "")
    out = a.out or (RESULTS / f"eval_protocol_{a.labels}{suffix}")
    tag = "shuffle_control" if a.shuffle_control else "main"
    if (out / f"summary_{tag}.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out}/summary_{tag}.csv exists; pass --overwrite to replace it")

    groups, readouts, Y, tested = load_labels(a.labels, a.fdr_threshold)
    groups = np.array(groups)
    keep = np.ones(len(groups), bool)
    if a.exclude_flagged:
        keep = ~np.isin(groups, list(flagged_wbids()))
    Y, groups = Y[keep], groups[keep]
    tested = tested[keep] if tested is not None else None
    X, Xr = go_shared_features(list(groups), readouts)
    if a.shuffle_control:
        X = X[np.random.default_rng(a.seed).permutation(len(groups))]
    df, gate = run(Y, X, groups, a.repeats, a.folds, a.seed,
                   tested if a.tested_only else None, Xr=Xr)

    out.mkdir(parents=True, exist_ok=True)
    fold_manifest(groups, outer_tasks(groups, a.repeats, a.folds, a.seed)).to_csv(
        out / f"folds_{tag}.csv", index=False)
    df.to_csv(out / f"per_condition_{tag}.csv", index=False)
    ga = gate_auc(gate)
    (out / f"gate_auc_{tag}.json").write_text(json.dumps(ga, indent=2))
    summ = pd.concat([summarise(df, t) for t in (MIN_POS, 5, 20)])
    summ.to_csv(out / f"summary_{tag}.csv", index=False)
    (out / f"config_{tag}.json").write_text(json.dumps({
        "split": "shuffled WBID GroupKFold", "label_kind": a.labels, "label_file": str(LABEL_SOURCES[a.labels]), "fdr_threshold": a.fdr_threshold,
        "tested_only": a.tested_only, "exclude_flagged": a.exclude_flagged, "min_pos_primary": MIN_POS,
        "k": K_NEIGHBORS, "ridge_alpha": RIDGE_ALPHA, "term_size": [TERM_MIN, TERM_MAX],
        "repeats": a.repeats, "folds": a.folds, "seed": a.seed, "n_constructs": int(len(groups)),
        "n_wbids": int(len(set(groups))), "n_readouts": len(readouts), "n_go_terms": int(X.shape[1]),
        "shuffle_control": a.shuffle_control}, indent=2))
    pd.set_option("display.width", 200)
    print("gate AUC:", json.dumps(ga))
    print(summ[summ.min_pos == MIN_POS][["model", "n_wbids", "ap", "delta_ap", "ap_ci95_low", "ap_ci95_high",
                                         "rp", "delta_rp"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
