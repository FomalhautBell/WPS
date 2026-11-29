"""Merge human PIE sources with the worm rows PIE will never see on HF."""
import json
from pathlib import Path
import numpy as np

W = Path("migration/PIE")
OUT = W / "merged"


def merge(name, human_npy, human_meta, worm_dir):
    H = np.load(human_npy, mmap_mode="r")
    hk = json.loads(Path(human_meta).read_text())["keys"]
    wk, WE = [], np.zeros((0, H.shape[1]), np.float32)
    wm = Path(worm_dir) / "meta.json"
    if wm.exists():
        wk = json.loads(wm.read_text())["keys"]
        WE = np.load(Path(worm_dir) / "embeddings.npy")
    keys = list(hk) + [k for k in wk if k not in set(hk)]
    n_h = len(hk)
    M = np.zeros((len(keys), H.shape[1]), np.float32)
    M[:n_h] = np.asarray(H, np.float32)
    idx = {k: i for i, k in enumerate(wk)}
    for j, k in enumerate(keys[n_h:]):
        M[n_h + j] = WE[idx[k]]
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "embeddings.npy", M)
    meta = json.loads(Path(human_meta).read_text())
    meta["keys"] = keys
    meta["dim"] = int(M.shape[1])
    meta["dtype"] = "float32"
    (d / "meta.json").write_text(json.dumps(meta))
    print("%-18s human=%d worm=%d total=%d" % (name, n_h, len(keys) - n_h, len(keys)))


merge("gene_text", W / "sources/gene_text/embeddings_human.npy",
      W / "sources/gene_text/meta_human.json", W / "sources/gene_text")
merge("perturbation_text", W / "sources/perturbation_text/embeddings_human.npy",
      W / "sources/perturbation_text/meta_human.json", W / "sources/perturbation_text")
merge("context_text", W / "sources/context_text/embeddings_human.npy",
      W / "sources/context_text/meta_human.json", W / "sources/context_text")