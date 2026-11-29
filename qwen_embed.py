"""Embed the perturbation-gene descriptions with the local Qwen3.8-27B (MLX)."""
import os, sys, time
import numpy as np
import mlx.core as mx
from mlx_lm import load

ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "migration", "WPS"))
import build_text_emb as bt

MODEL = "migration/models/qwen3.8-27b-uncensored-mlx-4bit/4-bit"
OUT = "WPS-repo/esm/text_emb_qwen.npz"
MAXLEN = 512
BATCH = 8


def main():
    import csv, gzip
    with gzip.open("WPS-repo/data/z_post_publication_dualFDR_mat_full_matrix.WBID.csv.gz", "rt") as fh:
        raw = next(csv.reader(fh))[1:]
    genes = sorted(set(raw))
    gi = bt.gene_info()
    ann, names = bt.go_terms()
    texts = [bt.make_text(g, gi, ann, names) for g in genes]
    print("genes %d | mean chars %.0f" % (len(genes), np.mean([len(t) for t in texts])), flush=True)

    m, tok = load(MODEL)
    inner = m.language_model.model
    hf = tok._tokenizer
    order = np.argsort([len(t) for t in texts])
    emb = np.zeros((len(texts), 5120), np.float32)
    t0 = time.time()
    done = 0
    for s in range(0, len(order), BATCH):
        idx = order[s:s + BATCH]
        enc = hf([texts[i] for i in idx], return_tensors="np", padding=True,
                 truncation=True, max_length=MAXLEN)
        ids = mx.array(enc["input_ids"])
        mask = np.asarray(enc["attention_mask"], np.float32)
        h = inner(ids).astype(mx.float32)
        mx.eval(h)
        h = np.array(h, np.float32)
        pooled = (h * mask[:, :, None]).sum(1) / np.maximum(mask.sum(1, keepdims=True), 1e-6)
        pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)
        emb[idx] = pooled
        done += len(idx)
        if (s // BATCH) % 20 == 0:
            el = time.time() - t0
            print("  %d/%d | %.1f texts/s | ETA %.1f min" % (done, len(idx), done / el,
                  (len(texts) - done) / max(done / el, 1e-9) / 60), flush=True)
    np.savez_compressed(OUT, ids=np.array(genes), emb=emb)
    print("wrote %s %s | %.1f min" % (OUT, emb.shape, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()