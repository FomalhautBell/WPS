#!/usr/bin/env python3
"""Build natural-language gene descriptions and embed them with text-embedding-3-large."""
import collections, gzip, json, os, sys, time
from pathlib import Path

import numpy as np
import requests

REPO = Path("WPS-repo")
GENE_INFO = "/tmp/ce.gene_info.gz"
GAF = REPO / "worm_go/CAEEL-mod.gaf.gz"
OBO = REPO / "worm_go/go-basic.obo"
OUT = REPO / "esm/text_emb.npz"


def gene_info():
    info = {}
    with gzip.open(GENE_INFO, "rt") as fh:
        next(fh)
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 15:
                continue
            wb = [x.split(":")[1] for x in f[5].split("|") if x.startswith("WormBase:WBGene")]
            if not wb:
                continue
            info[wb[0]] = {"symbol": f[2], "synonyms": f[4], "desc": f[8], "name": f[11]}
    return info


def go_terms():
    names, parents = {}, {}
    cur = None
    for line in open(OBO):
        line = line.strip()
        if line == "[Term]":
            cur = None
        elif line.startswith("id: GO:"):
            cur = line[4:]
        elif line.startswith("name: ") and cur:
            names[cur] = line[6:]
    ann = collections.defaultdict(set)
    for line in gzip.open(GAF, "rt"):
        if line[0] == "!":
            continue
        f = line.split("\t")
        if "NOT" in f[3]:
            continue
        ann[f[1]].add(f[4])
    return ann, names


def make_text(wb, gi, ann, names):
    d = gi.get(wb, {})
    parts = []
    sym = d.get("symbol") or ""
    name = d.get("name") or d.get("desc") or ""
    head = "%s (%s)" % (sym, wb) if sym else wb
    if name and name != "-":
        head += ": " + name
    parts.append(head)
    if d.get("desc") and d["desc"] not in ("-", name):
        parts.append("Description: " + d["desc"])
    if d.get("synonyms") and d["synonyms"] != "-":
        parts.append("Also known as: " + d["synonyms"].replace("|", ", "))
    terms = sorted({names.get(t, t) for t in ann.get(wb, ())})
    if terms:
        parts.append("GO annotations: " + "; ".join(terms[:40]))
    return ". ".join(parts)


def embed(texts, batch=64):
    key = os.environ["OPENAI_API_KEY"]
    out = []
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        for attempt in range(4):
            try:
                r = requests.post("https://api.openai.com/v1/embeddings",
                                  headers={"Authorization": "Bearer " + key},
                                  json={"model": "text-embedding-3-large", "input": chunk},
                                  timeout=120)
                r.raise_for_status()
                d = r.json()["data"]
                out.extend([x["embedding"] for x in sorted(d, key=lambda z: z["index"])])
                break
            except Exception as e:
                print("  retry %d: %s" % (attempt, type(e).__name__), flush=True)
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError("embedding failed")
        if (i // batch) % 4 == 0:
            print("  embedded %d/%d" % (len(out), len(texts)), flush=True)
    return np.asarray(out, np.float32)


def main():
    gi = gene_info()
    ann, names = go_terms()
    z = np.load(REPO / "esm/sae_active.npz", allow_pickle=False)
    genes = [str(g) for g in z["ids"]]
    texts = [make_text(g, gi, ann, names) for g in genes]
    print("genes %d | mean chars %.0f | with GO %d" % (len(genes), np.mean([len(t) for t in texts]), sum("GO annotations" in t for t in texts)), flush=True)
    print("example:", texts[0][:160], flush=True)
    emb = embed(texts)
    np.savez_compressed(OUT, ids=np.array(genes), emb=emb)
    print("wrote", OUT, emb.shape, flush=True)


if __name__ == "__main__":
    main()