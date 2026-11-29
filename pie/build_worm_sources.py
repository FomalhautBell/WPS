#!/usr/bin/env python3
"""Build the three text knowledge sources PIE needs, from stored OpenAI embeddings.

gene_text         index=gene     keys = the 9491 readout genes of the dataset
perturbation_text index=pert     keys = the 970 perturbed genes
context_text      index=context  keys = ["celegans"]

Embeddings come from esm/text_emb.npz (text_embed_gene_descriptions.py); genes without one
fall back to the mean vector, and the context is re-embedded here because it is a single call.
"""
import gzip, csv, json, os, time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

WORK = Path(os.environ.get("PIE_WORK", "../pie_work"))
EMB = Path("esm/text_emb.npz")
DUALFDR = "data/z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz"
CONTEXT_TEXT = ("Caenorhabditis elegans whole animal. Bulk RNA-seq of mixed-stage worms; "
                "RNAi by feeding; metabolic perturbation screen.")


def embed(texts, tries=4):
    key = os.environ["OPENAI_API_KEY"]
    for attempt in range(tries):
        try:
            r = requests.post("https://api.openai.com/v1/embeddings",
                              headers={"Authorization": "Bearer " + key},
                              json={"model": "text-embedding-3-large", "input": texts}, timeout=120)
            r.raise_for_status()
            return np.asarray([x["embedding"] for x in sorted(r.json()["data"], key=lambda z: z["index"])],
                              np.float32)
        except Exception as exc:
            print("  embed retry %d: %s" % (attempt, type(exc).__name__), flush=True)
            time.sleep(2 ** attempt)
    raise RuntimeError("embedding failed")


def write(name, index, keys, matrix, model):
    d = WORK / "sources" / name
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "embeddings.npy", matrix)
    (d / "meta.json").write_text(json.dumps({
        "format_version": 1, "name": name, "layout": "dense", "index": index,
        "keys": keys, "dim": int(matrix.shape[1]), "dtype": "float32",
        "provenance": {"model": model, "inputs": {}, "params": {}}}))
    print("wrote %-18s %s" % (name, matrix.shape), flush=True)


def main():
    emb = np.load(EMB, allow_pickle=False)
    rows = {str(g): i for i, g in enumerate(emb["ids"])}
    E = np.asarray(emb["emb"], np.float32)
    mean = E.mean(0)
    genes = sorted(set(pd.read_csv(DUALFDR, usecols=[0], index_col=0).index.astype(str)))
    with gzip.open(DUALFDR, "rt") as fh:
        perts = sorted(set(next(csv.reader(fh))[1:]))

    def matrix(keys):
        return np.asarray([E[rows[k]] if k in rows else mean for k in keys], np.float32)

    write("gene_text", "gene", genes, matrix(genes), "text-embedding-3-large")
    write("perturbation_text", "pert", perts, matrix(perts), "text-embedding-3-large")
    write("context_text", "context", ["celegans"], embed([CONTEXT_TEXT]), "text-embedding-3-large")


if __name__ == "__main__":
    main()