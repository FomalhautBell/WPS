#!/usr/bin/env python3
"""Positive control: run the same patched harness on Replogle (its intended test set)."""
import dataclasses, json, os, sys, time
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
REPLOGLE = W / "replogle_preprocessed"
SPLITS = W / "splits/worm_xdataset"
MERGED = W / "merged"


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
    sha = sha256_file(SPLITS / "train.json")
    ev = load_or_build_evidence(dirs, load_split(SPLITS / "train.json"), sha,
                                data.evidence, data.fdr_threshold,
                                Path(os.environ["PIE_CACHE_DIR"]), set())
    stats = loaded.stats.model_copy(update={
        "datasets": [d.dataset for d in dirs] + ["replogle"],
        "evidence_key": ev.key, "train_json_sha256": sha,
        "source_dims": {"context_text": 3072, "perturbation_text": 3072},
        "gene_query_dim": 3072,
        "per_dir_percentile": {**{d.dataset: loaded.stats.per_dir_percentile.get(d.dataset) for d in dirs},
                               "replogle": None},
    })
    trainer = loaded.config.trainer.model_copy(update={"precision": "32-true"})
    cfg = loaded.config.model_copy(update={"data": data, "trainer": trainer})
    patched = dataclasses.replace(loaded, config=cfg, stats=stats)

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
        return orig(self, state_dict, strict=False, assign=assign)

    torch.nn.Module.load_state_dict = lenient
    try:
        preds = predict_loaded(patched, RowSource("split", W / "splits/replogle_test.json"),
                               [str(REPLOGLE)], "cpu", batch_size=8)
    finally:
        torch.nn.Module.load_state_dict = orig

    for block in preds.blocks:
        np.savez_compressed(W / f"pred_ctrl_{block.dataset}.npz",
                            genes=np.array(block.genes), contexts=np.array(block.contexts),
                            perts=np.array(block.perts), row_index=block.row_index,
                            p_de=block.p_de, lfc_pred=block.lfc_pred)
        print("wrote", block.dataset, block.p_de.shape, flush=True)


if __name__ == "__main__":
    main()