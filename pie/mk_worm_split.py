import json
from pathlib import Path
W = Path("migration/PIE")
src = json.loads((W / "splits/replogle_xdataset/train.json").read_text())
keep = {k: v for k, v in src.items() if k.split(".")[0] in {"jiang", "arc_vcc_25"}}
out = W / "splits/worm_xdataset"
out.mkdir(parents=True, exist_ok=True)
(out / "train.json").write_text(json.dumps(keep))
print("filtered train keys:", len(keep), "| pairs:", sum(len(v) for v in keep.values()))
print("datasets:", sorted({k.split(".")[0] for k in keep}))