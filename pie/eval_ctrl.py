"""Score the Replogle positive control the way the paper does (AUPRC on DE calls)."""
import numpy as np, json
from pathlib import Path
from sklearn.metrics import average_precision_score
import sys
sys.path.insert(0, "/Users/fomalhautworuo/Documents/deepseek-harness/default-workspace/.venv/research/lib/python3.12/site-packages")
from pie.data.preprocessed import PreprocessedDir

W = Path("migration/PIE")
z = np.load(W / "pred_ctrl_replogle.npz", allow_pickle=False)
genes = [str(g) for g in z["genes"]]
rows = z["row_index"]
p_de = z["p_de"]
print("predictions:", p_de.shape, "| rows:", rows[:5])

d = PreprocessedDir.open(W / "replogle_preprocessed")
lab = [g for g in genes if g in set(d.genes)]
gi = [genes.index(g) for g in lab]
floor = [d.genes.index(g) for g in lab]
print("shared genes: %d / %d" % (len(lab), len(genes)))

fdr = np.asarray(d.fdr)
y_all = fdr[rows][:, floor] < 0.05
print("positives per row (median):", int(np.median(y_all.sum(1))), "| base rate %.4f" % y_all.mean())

aps = []
for i in range(len(rows)):
    y = y_all[i]
    if y.sum() == 0 or y.sum() == len(y):
        continue
    aps.append(average_precision_score(y, p_de[i][gi]))
print("AUPRC (p_de): mean %.4f | median %.4f | n=%d" % (np.mean(aps), np.median(aps), len(aps)))

base = []
for i in range(len(rows)):
    y = y_all[i]
    if y.sum() == 0 or y.sum() == len(y):
        continue
    base.append(y.mean())
print("random baseline (prevalence): %.4f" % np.mean(base))