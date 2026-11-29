#!/usr/bin/env python3
"""Build resumable, gene-level ESM-C 600M embeddings for the WPS genes.

Each target WBGene gets the longest available translated CDS isoform.  Long
proteins are evaluated in non-overlapping chunks, then all residue embeddings
are summed and divided by the full protein length.  This is therefore a true
residue-weighted mean for the selected isoform and never silently drops a tail.
All mutable state lives in SQLite, so an interrupted GPU job resumes safely.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path
from typing import Iterable

import numpy as np


DEFAULT_CDS_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/wormbase/parasite/releases/WBPS19/"
    "species/caenorhabditis_elegans/PRJNA13758/"
    "caenorhabditis_elegans.PRJNA13758.WBPS19.CDS_transcripts.fa.gz"
)
WBID_RE = re.compile(r"WBGene\d+")
VALID_AA = set("ACDEFGHIKLMNPQRSTVWYX")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("prepare", "embed", "kernel-pca", "all"), default="all"
    )
    parser.add_argument(
        "--wps", type=Path, default=Path("data/z_post_publication_normalized_wald_mat_full_matrix.WBID.csv.gz")
    )
    parser.add_argument(
        "--cds-fasta",
        type=Path,
        default=Path("esm/source/caenorhabditis_elegans.PRJNA13758.WBPS19.CDS_transcripts.fa.gz"),
    )
    parser.add_argument("--cds-url", default=DEFAULT_CDS_URL)
    parser.add_argument("--db", type=Path, default=Path("esm/worm_esmc600_gene_embeddings.sqlite"))
    parser.add_argument("--outdir", type=Path, default=Path("esm"))
    parser.add_argument("--model", default="esmc_600m")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--hf-home",
        type=Path,
        default=Path("/root/ESM-C/results/esmc_mask_necessity/hf_home_no_xet"),
    )
    parser.add_argument(
        "--max-residues", type=int, default=1022,
        help="Maximum amino-acid residues per ESM-C forward pass (special tokens excluded).",
    )
    parser.add_argument(
        "--max-batch-tokens", type=int, default=1024,
        help="Conservative padded-token budget for short-protein batches on the 8 GB GPU.",
    )
    parser.add_argument(
        "--limit-proteins", type=int, default=None,
        help="Embed at most this many not-yet-complete proteins (useful for a smoke test).",
    )
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--kpca-gamma", type=float, default=None)
    return parser.parse_args()


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("PRAGMA foreign_keys=ON")
    return db


def init_schema(db: sqlite3.Connection) -> None:
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS genes (
            wbid TEXT PRIMARY KEY,
            in_readout INTEGER NOT NULL,
            in_perturbation INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            selected_transcript TEXT,
            protein_length INTEGER,
            translation_flags TEXT,
            error TEXT
        );
        CREATE TABLE IF NOT EXISTS proteins (
            protein_id TEXT PRIMARY KEY,
            wbid TEXT NOT NULL REFERENCES genes(wbid),
            transcript_id TEXT NOT NULL,
            cds_sequence TEXT NOT NULL,
            protein_sequence TEXT NOT NULL,
            protein_length INTEGER NOT NULL,
            translation_flags TEXT NOT NULL,
            embedded INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS proteins_pending_idx
            ON proteins(embedded, protein_length);
        CREATE TABLE IF NOT EXISTS gene_accumulators (
            wbid TEXT PRIMARY KEY REFERENCES genes(wbid),
            total_residues INTEGER NOT NULL,
            embedding_sum BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS gene_embeddings (
            wbid TEXT PRIMARY KEY REFERENCES genes(wbid),
            model TEXT NOT NULL,
            embedding_dim INTEGER NOT NULL,
            selected_transcript TEXT NOT NULL,
            total_residues INTEGER NOT NULL,
            embedding BLOB NOT NULL
        );
        """
    )
    db.commit()


def put_metadata(db: sqlite3.Connection, **items: object) -> None:
    db.executemany(
        "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
        [(key, json.dumps(value, sort_keys=True)) for key, value in items.items()],
    )
    db.commit()


def get_wps_targets(wps_path: Path) -> dict[str, tuple[int, int]]:
    """Return WBGene -> (has_readout_row, has_perturbation_column)."""
    readout: set[str] = set()
    perturbation: set[str] = set()
    with wps_path.open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        # The first column holds row gene IDs; all remaining raw headers are
        # retained, including duplicated RNAi columns.
        for raw in header[1:]:
            match = WBID_RE.search(raw)
            if match:
                perturbation.add(match.group(0))
        for row in reader:
            if not row:
                continue
            match = WBID_RE.search(row[0])
            if match:
                readout.add(match.group(0))
    targets = readout | perturbation
    if not targets:
        raise RuntimeError(f"No WBGene identifiers found in {wps_path}")
    return {gene: (int(gene in readout), int(gene in perturbation)) for gene in sorted(targets)}


def download_if_needed(url: str, target: Path) -> None:
    if target.exists() and target.stat().st_size > 0:
        print(f"[source] Reusing {target} ({target.stat().st_size / 1e6:.1f} MB)", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".partial")
    if temporary.exists():
        temporary.unlink()
    print(f"[source] Downloading CDS transcript FASTA from {url}", flush=True)
    urllib.request.urlretrieve(url, temporary)
    if temporary.stat().st_size == 0:
        raise RuntimeError("Downloaded an empty CDS FASTA")
    temporary.replace(target)
    print(f"[source] Saved {target} ({target.stat().st_size / 1e6:.1f} MB)", flush=True)


def translate_cds(cds: str) -> tuple[str, str]:
    """Translate a CDS using Biopython and return (protein, audit flags)."""
    from Bio.Seq import Seq

    flags: list[str] = []
    seq = cds.upper().replace("U", "T").replace(" ", "")
    if len(seq) % 3:
        flags.append(f"trimmed_nt={len(seq) % 3}")
        seq = seq[: len(seq) - len(seq) % 3]
    protein = str(Seq(seq).translate(table=1, to_stop=False)) if seq else ""
    if protein.endswith("*"):
        protein = protein[:-1]
        flags.append("terminal_stop_removed")
    if "*" in protein:
        protein = protein.replace("*", "X")
        flags.append("internal_stop_to_X")
    invalid = sorted(set(protein) - VALID_AA)
    if invalid:
        protein = "".join(aa if aa in VALID_AA else "X" for aa in protein)
        flags.append("invalid_aa_to_X=" + "".join(invalid))
    return protein, ";".join(flags) if flags else "clean"


def sequence_digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def prepare_database(args: argparse.Namespace, db: sqlite3.Connection) -> None:
    """Load target genes and retain only the longest translated isoform per gene."""
    download_if_needed(args.cds_url, args.cds_fasta)
    targets = get_wps_targets(args.wps)
    existing = db.execute("SELECT COUNT(*) FROM proteins").fetchone()[0]
    if existing:
        present = db.execute("SELECT COUNT(*) FROM genes").fetchone()[0]
        if present != len(targets):
            raise RuntimeError("Existing database targets do not match WPS; use a new --db path.")
        print(f"[prepare] Existing database retained: {present} targets, {existing} selected proteins.", flush=True)
        return

    db.executemany(
        "INSERT INTO genes(wbid, in_readout, in_perturbation) VALUES (?, ?, ?)",
        [(gene, *flags) for gene, flags in targets.items()],
    )
    db.commit()
    longest: dict[str, tuple[str, str, str, str]] = {}
    inspected = 0
    from Bio import SeqIO

    print(f"[prepare] Scanning CDS transcripts for {len(targets):,} unique WPS genes …", flush=True)
    with gzip.open(args.cds_fasta, "rt") as handle:
        for record in SeqIO.parse(handle, "fasta"):
            inspected += 1
            match = WBID_RE.search(record.description)
            if not match:
                continue
            gene = match.group(0)
            if gene not in targets:
                continue
            protein, flags = translate_cds(str(record.seq))
            if not protein:
                continue
            candidate = (record.id, str(record.seq).upper(), protein, flags)
            old = longest.get(gene)
            # Stable tie break avoids a random choice when coding lengths match.
            if old is None or len(protein) > len(old[2]) or (
                len(protein) == len(old[2]) and record.id < old[0]
            ):
                longest[gene] = candidate
    rows = []
    gene_updates = []
    for gene, (in_readout, in_perturbation) in targets.items():
        selected = longest.get(gene)
        if selected is None:
            gene_updates.append(("missing_cds", "No CDS transcript matched the selected ParaSite release", gene))
            continue
        transcript, cds, protein, flags = selected
        protein_id = f"{gene}|{transcript}"
        rows.append((protein_id, gene, transcript, cds, protein, len(protein), flags))
        gene_updates.append(("ready", transcript, len(protein), flags, gene))
    db.executemany(
        """INSERT INTO proteins(protein_id, wbid, transcript_id, cds_sequence, protein_sequence,
           protein_length, translation_flags) VALUES (?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    db.executemany(
        """UPDATE genes SET status=?, selected_transcript=?, protein_length=?, translation_flags=?, error=NULL
           WHERE wbid=?""",
        [entry for entry in gene_updates if len(entry) == 5],
    )
    db.executemany(
        "UPDATE genes SET status=?, error=? WHERE wbid=?",
        [entry for entry in gene_updates if len(entry) == 3],
    )
    db.commit()
    put_metadata(
        db,
        wps_path=str(args.wps.resolve()),
        n_targets=len(targets),
        n_readout=sum(x[0] for x in targets.values()),
        n_perturbation=sum(x[1] for x in targets.values()),
        cds_url=args.cds_url,
        cds_path=str(args.cds_fasta.resolve()),
        cds_sha256=sequence_digest(args.cds_fasta),
        source_transcripts_scanned=inspected,
        isoform_policy="longest translated CDS protein; lexicographic transcript-ID tie break",
    )
    print(
        f"[prepare] Selected longest isoform for {len(rows):,}/{len(targets):,} genes; "
        f"{len(targets)-len(rows):,} had no matched CDS.",
        flush=True,
    )


def model_device(model) -> object:
    return next(model.parameters()).device


def load_model(args: argparse.Namespace):
    os.environ["HF_HOME"] = str(args.hf_home)
    import torch
    from esm.models.esmc import ESMC

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot see a GPU")
    device = torch.device(args.device)
    print(f"[embed] Loading {args.model} on {device} …", flush=True)
    model = ESMC.from_pretrained(args.model, device=device)
    model.eval()
    return model, torch


def iter_pending(db: sqlite3.Connection, max_residues: int, long: bool) -> list[tuple]:
    comparison = ">" if long else "<="
    return db.execute(
        f"""SELECT protein_id, wbid, transcript_id, protein_sequence, protein_length
            FROM proteins WHERE embedded=0 AND protein_length {comparison} ?
            ORDER BY protein_length DESC, protein_id""",
        (max_residues,),
    ).fetchall()


def safe_forward(model, torch, sequences: list[str]) -> list[np.ndarray]:
    tokens = model._tokenize(sequences).to(model_device(model))
    lengths = [len(seq) for seq in sequences]
    with torch.inference_mode():
        output = model.forward(sequence_tokens=tokens)
    embeddings = output.embeddings.float().cpu().numpy()
    # Token 0 is BOS. Sequence positions 1..L (not EOS/padding) only.
    return [embeddings[idx, 1 : length + 1].sum(axis=0, dtype=np.float64) for idx, length in enumerate(lengths)]


def mark_embedded(db: sqlite3.Connection, record: tuple, embedding_sum: np.ndarray) -> None:
    protein_id, gene, _, _, length = record
    prior = db.execute(
        "SELECT total_residues, embedding_sum FROM gene_accumulators WHERE wbid=?", (gene,)
    ).fetchone()
    if prior is not None:
        raise RuntimeError(f"Duplicate accumulator for {gene}; database integrity check failed")
    db.execute(
        "INSERT INTO gene_accumulators(wbid, total_residues, embedding_sum) VALUES (?, ?, ?)",
        (gene, int(length), sqlite3.Binary(np.asarray(embedding_sum, dtype=np.float64).tobytes())),
    )
    db.execute("UPDATE proteins SET embedded=1 WHERE protein_id=?", (protein_id,))


def batch_records(records: Iterable[tuple], max_batch_tokens: int) -> Iterable[list[tuple]]:
    current: list[tuple] = []
    current_max = 0
    for record in records:
        length = int(record[4])
        proposed_max = max(current_max, length)
        # +2 accommodates BOS/EOS in ESMC tokenization.
        if current and (len(current) + 1) * (proposed_max + 2) > max_batch_tokens:
            yield current
            current, current_max = [], 0
        current.append(record)
        current_max = max(current_max, length)
    if current:
        yield current


def progress(db: sqlite3.Connection) -> str:
    done, total = db.execute("SELECT SUM(embedded), COUNT(*) FROM proteins").fetchone()
    done = int(done or 0)
    return f"{done:,}/{int(total):,} proteins ({100*done/max(1,total):.1f}%)"


def embed(args: argparse.Namespace, db: sqlite3.Connection) -> None:
    pending_short = iter_pending(db, args.max_residues, long=False)
    pending_long = iter_pending(db, args.max_residues, long=True)
    pending = pending_short + pending_long
    if args.limit_proteins is not None:
        pending = pending[: args.limit_proteins]
        # Keep the two groups so long proteins still use chunking below.
        ids = {entry[0] for entry in pending}
        pending_short = [entry for entry in pending_short if entry[0] in ids]
        pending_long = [entry for entry in pending_long if entry[0] in ids]
    if not pending:
        print(f"[embed] Nothing pending ({progress(db)}).", flush=True)
        return
    model, torch = load_model(args)
    started = time.monotonic()
    completed = 0
    inferred_dim: int | None = None
    print(f"[embed] Starting {len(pending):,} queued proteins; database is at {progress(db)}.", flush=True)

    # Protein sequences at or below 1022 residues are packed safely by padded length.
    for batch in batch_records(pending_short, args.max_batch_tokens):
        try:
            sums = safe_forward(model, torch, [row[3] for row in batch])
        except torch.cuda.OutOfMemoryError as error:
            torch.cuda.empty_cache()
            if len(batch) == 1:
                raise RuntimeError(f"GPU OOM on one {batch[0][4]} aa protein") from error
            # The selected default is deliberately conservative, but splitting
            # preserves progress if a different CUDA allocator is in use.
            midpoint = len(batch) // 2
            for half in (batch[:midpoint], batch[midpoint:]):
                sums_half = safe_forward(model, torch, [row[3] for row in half])
                with db:
                    for row, summed in zip(half, sums_half):
                        mark_embedded(db, row, summed)
                        inferred_dim = inferred_dim or len(summed)
                        completed += 1
            continue
        with db:
            for row, summed in zip(batch, sums):
                mark_embedded(db, row, summed)
                inferred_dim = inferred_dim or len(summed)
                completed += 1
        if completed % args.log_every < len(batch):
            elapsed = max(time.monotonic() - started, 1e-6)
            rate = completed / elapsed
            print(f"[embed] +{completed:,}; {progress(db)}; {rate:.3f} proteins/s", flush=True)

    # Long proteins are chunked without overlap; every true residue contributes once.
    for row in pending_long:
        chunks = [row[3][start : start + args.max_residues] for start in range(0, row[4], args.max_residues)]
        summed = None
        for chunk in chunks:
            chunk_sum = safe_forward(model, torch, [chunk])[0]
            summed = chunk_sum if summed is None else summed + chunk_sum
        assert summed is not None
        with db:
            mark_embedded(db, row, summed)
            inferred_dim = inferred_dim or len(summed)
            completed += 1
        if completed % args.log_every == 0 or len(chunks) > 1:
            print(f"[embed] +{completed:,}; {progress(db)}; long={row[4]} aa/{len(chunks)} chunks", flush=True)
    if inferred_dim is not None:
        put_metadata(db, model=args.model, embedding_dim=inferred_dim, pooling="mean over all residues of longest translated isoform")
    print(f"[embed] Pass complete; {progress(db)}.", flush=True)


def finalize_embeddings(args: argparse.Namespace, db: sqlite3.Connection) -> None:
    already = db.execute("SELECT COUNT(*) FROM gene_embeddings").fetchone()[0]
    accumulators = db.execute(
        """SELECT a.wbid, a.total_residues, a.embedding_sum, g.selected_transcript
           FROM gene_accumulators a JOIN genes g USING(wbid)
           ORDER BY a.wbid"""
    ).fetchall()
    if not accumulators:
        return
    dimension = len(np.frombuffer(accumulators[0][2], dtype=np.float64))
    with db:
        for gene, length, blob, transcript in accumulators:
            mean_vector = (np.frombuffer(blob, dtype=np.float64) / int(length)).astype(np.float32)
            db.execute(
                """INSERT OR REPLACE INTO gene_embeddings
                   (wbid, model, embedding_dim, selected_transcript, total_residues, embedding)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (gene, args.model, dimension, transcript, int(length), sqlite3.Binary(mean_vector.tobytes())),
            )
            db.execute("UPDATE genes SET status='complete' WHERE wbid=?", (gene,))
    put_metadata(db, n_gene_embeddings=len(accumulators), embedding_dim=dimension)
    print(f"[finalize] Materialized {len(accumulators):,} gene vectors ({dimension} dimensions; previous={already:,}).", flush=True)


def read_embedding_matrix(db: sqlite3.Connection) -> tuple[list[str], np.ndarray]:
    rows = db.execute("SELECT wbid, embedding_dim, embedding FROM gene_embeddings ORDER BY wbid").fetchall()
    if not rows:
        raise RuntimeError("No finalized embeddings found; complete the embed stage first.")
    dims = {int(row[1]) for row in rows}
    if len(dims) != 1:
        raise RuntimeError(f"Mixed embedding dimensions in DB: {dims}")
    width = dims.pop()
    ids = [row[0] for row in rows]
    matrix = np.vstack([np.frombuffer(row[2], dtype=np.float32, count=width) for row in rows])
    return ids, matrix


def kernel_pca(args: argparse.Namespace, db: sqlite3.Connection) -> None:
    """Calculate RBF Kernel-PCA spectrum from a centered RBF Gram matrix.

    Kernel PCA has no linear PCA-style explained_variance_ratio_.  The standard
    analogue is each nonnegative centered-kernel eigenvalue divided by the sum
    of all nonnegative eigenvalues, which is what is reported here.
    """
    ids, x = read_embedding_matrix(db)
    if x.shape[0] < 2:
        raise RuntimeError("Kernel PCA requires at least two gene vectors")
    # Feature-wise standardization prevents a few ESM-C coordinates from setting
    # all RBF distances.  gamma=1/d is an explicit, reproducible default.
    mean = x.mean(axis=0, dtype=np.float64)
    sd = x.std(axis=0, dtype=np.float64)
    sd[sd < 1e-12] = 1.0
    x = ((x - mean) / sd).astype(np.float32)
    gamma = args.kpca_gamma if args.kpca_gamma is not None else 1.0 / x.shape[1]
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[kpca] Centered RBF kernel: n={x.shape[0]:,}, d={x.shape[1]}, gamma={gamma:.8g}, device={device}.", flush=True)
    xt = torch.from_numpy(x).to(device)
    norms = (xt * xt).sum(dim=1, keepdim=True)
    squared = (norms + norms.T - 2.0 * (xt @ xt.T)).clamp_min_(0)
    kernel = torch.exp_(-gamma * squared)
    del squared, norms, xt
    row_mean = kernel.mean(dim=1, keepdim=True)
    kernel.sub_(row_mean).sub_(row_mean.T).add_(kernel.mean())
    del row_mean
    eigenvalues = torch.linalg.eigvalsh(kernel).flip(0).cpu().numpy()
    positive = np.clip(eigenvalues, 0, None)
    total = float(positive.sum())
    if total <= 0:
        raise RuntimeError("Centered kernel has no positive eigenvalue mass")
    cumulative = np.cumsum(positive) / total
    thresholds = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99)
    summary = {
        "method": "RBF Kernel PCA centered-kernel eigenspectrum",
        "n_genes": int(x.shape[0]),
        "embedding_dim": int(x.shape[1]),
        "feature_standardization": "per-coordinate z score over embedded genes",
        "gamma": float(gamma),
        "positive_kernel_eigenvalues": int((positive > 0).sum()),
        "dimensions": {str(int(q * 100)): int(np.searchsorted(cumulative, q, side="left") + 1) for q in thresholds},
    }
    args.outdir.mkdir(parents=True, exist_ok=True)
    summary_path = args.outdir / "worm_esmc600_kernel_pca_summary.json"
    spectrum_path = args.outdir / "worm_esmc600_kernel_pca_spectrum.csv"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    with spectrum_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["component", "eigenvalue", "positive_eigenvalue_fraction", "cumulative_fraction"])
        for index, value in enumerate(eigenvalues, start=1):
            fraction = max(float(value), 0.0) / total
            writer.writerow([index, f"{value:.10g}", f"{fraction:.10g}", f"{min(1.0, cumulative[index-1]):.10g}"])
    put_metadata(db, kernel_pca=summary)
    print("[kpca] Dimensions: " + ", ".join(f"{q}%={summary['dimensions'][str(q)]}" for q in (70, 75, 80, 85, 90, 95, 98, 99)), flush=True)
    print(f"[kpca] Wrote {summary_path} and {spectrum_path}.", flush=True)


def main() -> None:
    args = parse_args()
    if args.max_residues < 1 or args.max_batch_tokens < 3:
        raise ValueError("--max-residues and --max-batch-tokens must be positive")
    init = connect(args.db)
    init_schema(init)
    if args.stage in ("prepare", "all"):
        prepare_database(args, init)
    if args.stage in ("embed", "all"):
        embed(args, init)
        finalize_embeddings(args, init)
    if args.stage in ("kernel-pca", "all"):
        embedded, total = init.execute("SELECT COUNT(*), (SELECT COUNT(*) FROM proteins) FROM gene_embeddings").fetchone()
        if embedded != total:
            print(f"[kpca] Deferred: only {embedded:,}/{total:,} protein vectors are ready. Re-run --stage all to resume.", flush=True)
        else:
            kernel_pca(args, init)
    init.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted safely; SQLite state is retained for resumption.", file=sys.stderr, flush=True)
        raise
