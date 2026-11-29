#!/usr/bin/env python3
"""Query table for pie infer: {"dataset.context": [perturbations]}."""
import gzip, csv, json, os
from pathlib import Path

WORK = Path(os.environ.get("PIE_WORK", "../pie_work"))
DUALFDR = "data/z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz"

with gzip.open(DUALFDR, "rt") as fh:
    perts = sorted(set(next(csv.reader(fh))[1:]))

out = WORK / "query.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"worm.celegans": perts}, indent=1))
print("wrote %s: %d perturbations" % (out, len(perts)))