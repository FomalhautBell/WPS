#!/usr/bin/env python3
"""Zero-shot PIE inference on WPS: donors jiang + arc_vcc_25 give the evidence term."""
import dataclasses, json, os, time
from pathlib import Path

import numpy as np
import torch

W = Path("migration/PIE").resolve()
os.environ.setdefault("PIE_CACHE_DIR", str(W / "cache"))
os.environ.setdefault("PIE_DATA_ROOT", str(W))
os.environ.setdefault("PIE_RUNS_ROOT", str(W / "runs"))

from pie.data.evidence import load_or_build_evidence
from pie.data.preprocessed import PreprocessedDir
from pie.data.splits import load_split
from pie.predict import RowSource, load_checkpoint, predict_loaded
from pie.utils import sha256_file

TRAIN = [W / "jiang_preprocessed", W / "arc_vcc25_preprocessed"]
QUERY = W / "worm_preprocessed"
SPLITS = W / "splits/worm_xdataset"   # replogle_xdataset train.json filtered to jiang+arc_vcc_25
MERGED = W / "merged"
DEVICE = os.environ.get("PIE_DEVICE", "cpu")


def main():
    loaded = load_checkpoint(W / "ckpt/best_auprc.ckpt")
    data = loaded.config.data.model_copy(update={
        "preprocessed_dirs": [str(p) for p in TRAIN],
        "dataset_weights": None,
        "split_dir": str(SPLITS),
        "source_dirs": {"context_text": str(MERGED / "context_text"),
                        "perturbation_text": str(MERGED / "perturbation_text")},
        "gene_text_dir": str(MERGED / "gene_text"),
        "aliases_path": None,
    })
    dirs = [PreprocessedDir.open(p) for p in data.preprocessed_dirs]
    train = load_split(SPLITS / "train.json")
    sha = sha256_file(SPLITS / "train.json")
    print("dirs:", [(d.dataset, d.meta.num_rows) for d in dirs], "| train sha", sha[:12], flush=True)
    ev = load_or_build_evidence(dirs, train, sha, data.evidence, data.fdr_threshold,
                                Path(os.environ["PIE_CACHE_DIR"]), set())
    print("evidence key:", ev.key[:12], "| donors:", sorted(ev.contributing_datasets) if hasattr(ev, "contributing_datasets") else "?", flush=True)

    stats = loaded.stats.model_copy(update={
        "datasets": [d.dataset for d in dirs] + [QUERY.name.replace("_preprocessed", "")],
        "evidence_key": ev.key,
        "train_json_sha256": sha,
        "source_dims": {"context_text": 3072, "perturbation_text": 3072},
        "gene_query_dim": 3072,
        "per_dir_percentile": {**{d.dataset: loaded.stats.per_dir_percentile.get(d.dataset) for d in dirs},
                               "worm": None},
    })
    # fp32 path (bf16 autocast on CPU is emulated and slow), plus per-batch logging
    trainer = loaded.config.trainer.model_copy(update={"precision": "32-true"})
    cfg = loaded.config.model_copy(update={"data": data, "trainer": trainer})
    patched = dataclasses.replace(loaded, config=cfg, stats=stats)

    import pie.model.pie as piemodel
    _orig_forward = piemodel.PieModel.forward
    _state = {"n": 0, "t0": time.time()}

    def _logged_forward(self, batch):
        _state["n"] += 1
        out = _orig_forward(self, batch)
        n = _state["n"]
        if n % 10 == 0:
            el = time.time() - _state["t0"]
            print("  batches %d | %.1f s/batch | elapsed %.1f min" % (n, el / n, el / 60), flush=True)
        return out

    piemodel.PieModel.forward = _logged_forward

    # The checkpoint trained with 4 evidence donors; we have 2 (jiang, arc_vcc_25).
    # The provenance encoder expects 3 * n_donor = 12 inputs, so zero-pad the missing slots.
    import pie.model.evidence as evmod
    _orig_encoder = evmod.encoder

    def _padded_encoder(n_in, width):
        inner = _orig_encoder(n_in, width)

        class _Pad(torch.nn.Module):
            def forward(self, x):
                if x.shape[-1] < n_in:
                    x = torch.cat([x, x.new_zeros(*x.shape[:-1], n_in - x.shape[-1])], dim=-1)
                return inner(x)

        return _Pad()

    evmod.encoder = _padded_encoder
    orig = torch.nn.Module.load_state_dict

    def lenient(self, state_dict, strict=True, assign=False):
        out = orig(self, state_dict, strict=False, assign=assign)
        unexpected = [k for k in out.unexpected_keys if not k.startswith("source_projections.")]
        if unexpected:
            print("unexpected non-source keys:", unexpected[:5], flush=True)
        return out

    torch.nn.Module.load_state_dict = lenient
    try:
        preds = predict_loaded(patched, RowSource("query", W / "query.json"),
                               [str(QUERY)], DEVICE, batch_size=8)
    finally:
        torch.nn.Module.load_state_dict = orig

    for block in preds.blocks:
        print("block %s: %d rows x %d genes" % (block.dataset, len(block.contexts), len(block.genes)), flush=True)
        np.savez_compressed(W / f"pred_{block.dataset}.npz",
                            genes=np.array(block.genes), contexts=np.array(block.contexts),
                            perts=np.array(block.perts), p_de=block.p_de,
                            lfc_pred=block.lfc_pred, delta_p_pred=block.delta_p_pred)
        print("wrote", W / f"pred_{block.dataset}.npz", flush=True)


if __name__ == "__main__":
    main()