"""Download the SPELL C. elegans datasets (source of the Walhout 177-dataset compendium)."""
import os, re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

BASE = "http://caltech.wormbase.org/pub/wormbase/spell_download/datasets/"
OUT = Path("migration/PIE/spell")
OUT.mkdir(parents=True, exist_ok=True)

idx = requests.get(BASE, timeout=60).text
files = sorted(set(re.findall(r"href=\"(WB[^\"]+\.csv)\"", idx)))
print("datasets:", len(files), flush=True)


def get(f):
    p = OUT / f
    if p.exists() and p.stat().st_size > 1000:
        return "skip"
    for attempt in range(3):
        try:
            r = requests.get(BASE + f, timeout=60)
            if r.status_code == 200 and len(r.content) > 1000:
                p.write_bytes(r.content)
                return "ok"
        except Exception:
            time.sleep(1 + attempt)
    return "fail"


t0 = time.time()
stats = {"ok": 0, "skip": 0, "fail": 0}
with ThreadPoolExecutor(max_workers=8) as ex:
    for i, st in enumerate(ex.map(get, files), 1):
        stats[st] += 1
        if i % 50 == 0:
            print("  %d/%d  %.0fs" % (i, len(files), time.time() - t0), stats, flush=True)
print("done", stats, "%.1f s" % (time.time() - t0), flush=True)