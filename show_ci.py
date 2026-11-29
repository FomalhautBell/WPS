import pandas as pd
d = pd.read_csv("migration/WPS/results/ci_corrected/all_summary.csv")

def show(exp, metric, top=8):
    s = d[(d.experiment == exp) & (d.metric == metric)].sort_values("mean", ascending=False)
    if s.empty:
        return
    print("== %s | %s (unit=%s) ==" % (exp, metric, s.unit.iloc[0]))
    for _, r in s.head(top).iterrows():
        print("  %-28s %.4f  [%.4f, %.4f]  n=%d" % (
            r["model"], r["mean"], r["ci95_low"], r["ci95_high"], r["n_units"]))
    print()

show("soft_lfdr_four_models_fixed_v1", "soft_ap")
show("soft_lfdr_esm_fusion_fixed_v1", "soft_ap", 10)
show("recall_priority_lfdr_soft_3x10", "soft_ap", 6)
show("modular_lowrank_soft_lfdr_v1", "soft_ap", 6)