#!/usr/bin/env python3
"""Is the GO gain on low-call constructs a plate/batch effect?  (follow-up to eval_stratum.py)

Background: in eval_stratum (library-out CV) GO kNN/Ridge gain on constructs with 1..TAU-1 calls (+0.032 / +0.021 over
marginal) but only when low-call constructs are in the training set; the text kernel does not. Library-out keeps
same-PLATE neighbours, so a plate-shared signal could pass through.

Design, declared before running
-------------------------------
Strata   : low = 1 <= calls < TAU (21), high = calls >= TAU (reference). Labels dualFDR < 0.05.
(A) Plate-out : leave-one-plate-out CV (12 plates; training = other plates, minus test WBIDs). GO kNN / GO Ridge / text
                kernel, trained on 'all' or 'hard' (calls >= TAU only), fixed hyper-parameters as in eval_stratum.
                Compared with the library-out numbers already in results/eval_stratum_dualfdr/ (same constructs, paired).
                Reading: if the low-stratum gain falls under plate-out by clearly more than the high-stratum gain does,
                a plate-shared signal is involved.  Caveat: a plate is also a pathway group, so (A) alone cannot say 'batch'.
(B) Annotation-free diagnostics (library-out folds, no features at all):
                plate_mean     : mean label over training constructs on the test construct's own plate (other libraries)
                plate_mean_low : same, over training constructs on that plate with 1 <= calls < TAU
                lib_mean       : mean label over the other WBIDs in the test construct's own library (NOT held out;
                                 this is a direct measure of library-level shared signal)
                Reading: positive delta AP over the matching global marginal in the low stratum = plate/library signal that needs
                no annotation, i.e. batch (or at least non-annotation structure).
(C) Exposure  : share of the 31 GO neighbours of a low-stratum test construct that sit on its plate / are low-call.
Control  : --shuffle-control permutes GO and text features across constructs (A only; B has no features).
Output   : results/eval_plate_dualfdr[_shuffle]/ ; existing runs are not overwritten without --overwrite.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import eval_protocol as ep
from eval_stratum import K, TAU, _norm, library_folds, load, p_knn, p_ridge, p_text, wmean

EXISTING = Path("results/eval_stratum_dualfdr/per_construct.csv")
MODELS = ("knn", "ridge", "text")


def ap(y, s):
    return average_precision_score(y, s)


def plate_out(groups, Y, plate, X, T, n):
    hasT = np.abs(T).sum(1) > 0
    rows = []
    for p in np.unique(plate):
        te = np.where(plate == p)[0]
        tr = np.where((plate != p) & ~np.isin(groups, groups[te]))[0]
        assert not set(plate[tr]) & set(plate[te]) and not set(groups[tr]) & set(groups[te]), "leak"
        hard = tr[n[tr] >= TAU]
        sets = {"all": tr, "hard": hard}
        marg = {v: Y[idx].mean(0) for v, idx in sets.items()}
        sc = {}
        for v, idx in sets.items():
            sc[("knn", v)] = p_knn(X[idx], Y[idx], X[te], None, marg[v])
            sc[("ridge", v)] = p_ridge(X[idx], Y[idx], X[te], None, marg[v])
            t = p_text(T[idx], Y[idx], T[te], None, marg[v])
            t[~hasT[te]] = marg[v]
            sc[("text", v)] = t
        for a, i in enumerate(te):
            if n[i] < 1:
                continue
            row = {"col": int(i), "wbid": groups[i], "plate": p, "n_calls": int(n[i]),
                   "po_marg_all": ap(Y[i], marg["all"]), "po_marg_hard": ap(Y[i], marg["hard"])}
            for (m, v), s in sc.items():
                row[f"po_{m}_{v}"] = ap(Y[i], s[a])
            rows.append(row)
    return pd.DataFrame(rows)


def diagnostics(groups, Y, lib, plate, X, n, folds, seed):
    """Annotation-free plate/library predictors in the library-out folds, plus GO-neighbour exposure."""
    rows = []
    low = (n >= 1) & (n < TAU)
    for te in library_folds(lib, folds, seed):
        tr = np.where(~np.isin(lib, lib[te]) & ~np.isin(groups, groups[te]))[0]
        marg = Y[tr].mean(0)
        sums, cnt, sums_l, cnt_l = {}, {}, {}, {}
        for p in np.unique(plate[te]):
            m = tr[plate[tr] == p]
            sums[p], cnt[p] = Y[m].sum(0), len(m)
            ml = m[(n[m] >= 1) & (n[m] < TAU)]
            sums_l[p], cnt_l[p] = Y[ml].sum(0), len(ml)
        A, B = _norm(X[tr]), _norm(X[te])
        S = B @ A.T
        for a, i in enumerate(te):
            if n[i] < 1:
                continue
            p = plate[i]
            pm = sums[p] / cnt[p] if cnt[p] else marg
            pml = sums_l[p] / cnt_l[p] if cnt_l[p] else marg
            # library mean over the other WBIDs in the same library (not held out) and its own global baseline
            same_lib = np.where((lib == lib[i]) & (groups != groups[i]))[0]
            other = np.where(groups != groups[i])[0]
            lm = Y[same_lib].mean(0) if len(same_lib) else Y[other].mean(0)
            row = {"col": int(i), "wbid": groups[i], "n_calls": int(n[i]),
                   "lo_marg": ap(Y[i], marg), "lo_plate_mean": ap(Y[i], pm), "lo_plate_mean_low": ap(Y[i], pml),
                   "nl_marg": ap(Y[i], Y[other].mean(0)), "nl_lib_mean": ap(Y[i], lm)}
            if X[i].sum() > 0:
                nn = np.argsort(-S[a])[:K]
                row["nn_same_plate"] = float((plate[tr][nn] == p).mean())
                row["nn_low_share"] = float(low[tr][nn].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def boot(d):
    return ep._cluster_boot(np.asarray(d, float), np.arange(len(d)))


def fmt(v):
    mu, lo, hi = boot(v)
    return mu, lo, hi


def summarise(df):
    out = []
    pops = {"low_1_to_%d" % (TAU - 1): (df.n_calls >= 1) & (df.n_calls < TAU), "high_ge_%d" % TAU: df.n_calls >= TAU}
    for pname, mask in pops.items():
        d = df[mask].groupby("wbid").mean(numeric_only=True)
        for v in ("all", "hard"):
            for m in MODELS:
                lo_d = d[f"ap_{m}_{v}"] - d["ap_marg_all"]
                po_d = d[f"po_{m}_{v}"] - d["po_marg_all"]
                r = {"population": pname, "n_wbids": len(d), "model": m, "train": v}
                for tag, x in (("library_out", lo_d), ("plate_out", po_d), ("lib_minus_plate", lo_d - po_d)):
                    mu, a, b = fmt(x.values)
                    r.update({f"d_{tag}": mu, f"lo_{tag}": a, f"hi_{tag}": b})
                out.append(r)
        diag_cols = (("plate_mean", "lo_plate_mean", "lo_marg"), ("plate_mean_low", "lo_plate_mean_low", "lo_marg"),
                     ("lib_mean(not held out)", "nl_lib_mean", "nl_marg")) if "lo_marg" in d else ()
        for name, col, base in diag_cols:
            mu, a, b = fmt((d[col] - d[base]).values)
            out.append({"population": pname, "n_wbids": len(d), "model": name, "train": "-", "d_library_out": mu,
                        "lo_library_out": a, "hi_library_out": b})
        for name, col, base in ():
            pass
        if "nn_same_plate" in d:
            out.append({"population": pname, "n_wbids": len(d), "model": "exposure: GO-kNN neighbours same plate / low-call",
                        "train": "-", "d_library_out": d.nn_same_plate.mean(), "d_plate_out": d.nn_low_share.mean()})
    return pd.DataFrame(out)


def main():
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--folds", type=int, default=10)
    ap_.add_argument("--seed", type=int, default=20261129)
    ap_.add_argument("--shuffle-control", action="store_true")
    ap_.add_argument("--out", type=Path, default=None)
    ap_.add_argument("--overwrite", action="store_true")
    a = ap_.parse_args()
    out = a.out or Path("results/eval_plate_dualfdr" + ("_shuffle" if a.shuffle_control else ""))
    if (out / "summary.csv").exists() and not a.overwrite:
        raise SystemExit(f"{out}/summary.csv exists; pass --overwrite to replace it")
    ref = Path("results/eval_stratum_dualfdr" + ("_shuffle" if a.shuffle_control else "")) / "per_construct.csv"
    if not ref.exists():
        raise SystemExit(f"{ref} missing: run eval_stratum.py first")

    groups, readouts, Y, lib, X, T = load(TAU)
    plate = np.array([l.split("_")[0] for l in lib])
    n = Y.sum(1).astype(int)
    if a.shuffle_control:
        perm = np.random.default_rng(a.seed).permutation(len(groups))
        X, T = X[perm], T[perm]
    po = plate_out(groups, Y, plate, X, T, n)
    lo = pd.read_csv(ref).groupby(["col", "wbid"]).mean(numeric_only=True).reset_index().drop(columns=["repeat"])
    df = po.merge(lo.drop(columns=["n_calls"]), on=["col", "wbid"])
    if not a.shuffle_control:
        diag = diagnostics(groups, Y, lib, plate, X, n, a.folds, a.seed)
        df = df.merge(diag.drop(columns=["n_calls"]), on=["col", "wbid"])
    summ = summarise(df)

    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_construct.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    (out / "config.json").write_text(json.dumps({
        "tau": TAU, "plates": int(len(set(plate))), "libraries": int(len(set(lib))), "k": K, "split_A": "leave-one-plate-out",
        "split_B": f"library-out {a.folds}-fold, seed {a.seed}", "library_out_reference": str(ref),
        "shuffle_control": a.shuffle_control, "n_constructs_ge1": int((n >= 1).sum())}, indent=2))
    pd.set_option("display.width", 250)
    cols = ["population", "n_wbids", "model", "train", "d_library_out", "lo_library_out", "hi_library_out",
            "d_plate_out", "lo_plate_out", "hi_plate_out", "d_lib_minus_plate", "lo_lib_minus_plate", "hi_lib_minus_plate"]
    print(summ[[c for c in cols if c in summ.columns]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
