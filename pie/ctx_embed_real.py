import json, os, time
from pathlib import Path
import numpy as np, requests

W = Path("migration/PIE")
TEXT = ("Caenorhabditis elegans whole animal. Bulk RNA-seq of mixed-stage worms; "
        "RNAi by feeding; metabolic perturbation screen.")
key = Path("/tmp/key.txt").read_text().strip()

for attempt in range(5):
    try:
        r = requests.post("https://api.openai.com/v1/embeddings",
                          headers={"Authorization": "Bearer " + key},
                          json={"model": "text-embedding-3-large", "input": [TEXT]}, timeout=60)
        r.raise_for_status()
        v = np.asarray([r.json()["data"][0]["embedding"]], np.float32)
        break
    except Exception as e:
        print("retry", attempt, type(e).__name__, flush=True)
        time.sleep(2 ** attempt)
else:
    raise SystemExit("could not reach OpenAI")

d = W / "sources/context_text"
np.save(d / "embeddings.npy", v)
(d / "meta.json").write_text(json.dumps({"format_version": 1, "name": "context_text",
    "layout": "dense", "index": "context", "keys": ["celegans"], "dim": int(v.shape[1]),
    "dtype": "float32", "provenance": {"model": "text-embedding-3-large", "inputs": {}, "params": {}}}))
print("context embedding written:", v.shape, "norm %.2f" % float(np.linalg.norm(v)))