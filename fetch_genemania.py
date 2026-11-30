"""Download every GeneMANIA C. elegans co-expression network."""
import os, re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

BASE = "http://genemania.org/data/current/Caenorhabditis_elegans/"
OUT = Path("migration/PIE/genemania")
OUT.mkdir(parents=True, exist_ok=True)
idx = requests.get(BASE, timeout=60).text
files = sorted(set(re.findall(r"(Co-expression\.[A-Za-z0-9_.\-]+\.txt)", idx)))
print("networks:", len(files), flush=True)


def get(f):
    p = OUT / f
    if p.exists() and p.stat().st_size > 1000:
        return "skip"
    for a in range(3):
        try:
            r = requests.get(BASE + f, timeout=90)
            if r.status_code == 200 and len(r.content) > 1000:
                p.write_bytes(r.content)
                return "ok"
        except Exception:
            time.sleep(1 + a)
    return "fail"


stats = {"ok": 0, "skip": 0, "fail": 0}
with ThreadPoolExecutor(max_workers=6) as ex:
    for st in ex.map(get, files):
        stats[st] += 1
print(stats, flush=True)
have = sorted(p.name for p in OUT.glob("Co-expression.*.txt"))
print("on disk:", len(have), flush=True)