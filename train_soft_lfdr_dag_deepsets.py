#!/usr/bin/env python3
"""Fixed-config, soft-lfdr-only DAG + DeepSets predictor.

This trainer deliberately has no hyperparameter search and never thresholds Y.
It reuses the fold-local ``Y = 1 - lfdr`` matrices produced by the earlier R
pipeline, constructs a functional-annotation DAG from GO, WormPath and WormCat,
and predicts each readout from its annotation plus a permutation-invariant
summary of that readout's response pattern in the outer-training conditions.

For a training perturbation, every replicate of the same RNAi WBID is removed
from the response-pattern context. Test perturbations are never part of the
context. Evaluation uses generalized soft-label PR/AP and fixed-K retrieval;
there is no test-derived K, hard DE cutoff, oracle threshold or burden filter.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from sklearn.decomposition import TruncatedSVD


@dataclass(frozen=True)
class FixedConfig:
    annotation_rank: int = 96
    annotation_projection: int = 48
    readout_id_dim: int = 24
    hidden_dim: int = 192
    dropout: float = 0.10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    soft_positive_weight: float = 6.0
    listwise_weight: float = 0.10
    go_ancestor_decay: float = 0.85
    hierarchy_ancestor_decay: float = 0.90
    batch_conditions: int = 64
    batch_readouts: int = 2048
    epochs: int = 8
    gradient_clip: float = 5.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sparse-matrix", type=Path, default=Path("data/cosineSimilarity_inputMat_stationery_metabolic.csv.gz"))
    p.add_argument("--gaf", type=Path, default=Path("worm_go/CAEEL-mod.gaf.gz"))
    p.add_argument("--go-obo", type=Path, default=Path("worm_go/go-basic.obo"))
    p.add_argument("--wormpath-xls", type=Path, default=Path("wormpath/GeneSetsAtFourLevels_WBID.xls"))
    p.add_argument("--wormpath-levels", type=Path, default=Path("wormpath/CategoriesAtFourLevels.tsv"))
    p.add_argument("--wormcat-dir", type=Path, default=Path("wormcat"))
    p.add_argument("--legacy-root", type=Path, default=Path("results/recall_priority_lfdr_soft_3x10"))
    p.add_argument("--output-dir", type=Path, default=Path("results/soft_lfdr_dag_deepsets_fixed_v1"))
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--folds", type=int, nargs="*", default=list(range(1, 11)))
    p.add_argument("--epochs", type=int, default=FixedConfig.epochs)
    p.add_argument("--seed", type=int, default=20260902)
    p.add_argument("--device", default="cuda")
    p.add_argument("--rebuild-embedding", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Build inputs/model and run one optimization step.")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stable_seed(seed: int, *parts: object) -> int:
    payload = "|".join(map(str, (seed,) + parts)).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "little")


def load_axes(path: Path) -> tuple[list[str], list[str]]:
    with path.open(newline="") as handle:
        conditions = [str(x) for x in next(csv.reader(handle))[1:]]
    readouts = pd.read_csv(path, usecols=[0]).iloc[:, 0].astype(str).tolist()
    if len(readouts) != len(set(readouts)):
        raise ValueError("响应基因 WBID 必须唯一。")
    return conditions, readouts


def rows_for_groups(conditions: Sequence[str], groups: Iterable[str]) -> np.ndarray:
    wanted = set(map(str, groups))
    return np.asarray([i for i, gene in enumerate(conditions) if gene in wanted], dtype=np.int64)


def parse_obo(path: Path) -> tuple[dict[str, tuple[str, ...]], set[str]]:
    parents: dict[str, list[str]] = defaultdict(list)
    obsolete: set[str] = set()
    current: dict[str, object] | None = None

    def finish(term: dict[str, object] | None) -> None:
        if not term or "id" not in term:
            return
        term_id = str(term["id"])
        if bool(term.get("obsolete", False)):
            obsolete.add(term_id)
        parents[term_id].extend(map(str, term.get("parents", [])))

    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if line == "[Term]":
                finish(current)
                current = {"parents": []}
            elif line.startswith("["):
                finish(current)
                current = None
            elif current is not None:
                if line.startswith("id: "):
                    current["id"] = line[4:].strip()
                elif line.startswith("is_a: "):
                    current["parents"].append(line[6:].split()[0])  # type: ignore[index]
                elif line.startswith("relationship: part_of "):
                    current["parents"].append(line.split()[2])  # type: ignore[index]
                elif line == "is_obsolete: true":
                    current["obsolete"] = True
    finish(current)
    clean = {k: tuple(dict.fromkeys(v)) for k, v in parents.items() if k not in obsolete}
    return clean, obsolete


def ancestor_distances(term: str, parents: dict[str, tuple[str, ...]], obsolete: set[str]) -> dict[str, int]:
    distances: dict[str, int] = {term: 0}
    queue: deque[str] = deque([term])
    while queue:
        child = queue.popleft()
        depth = distances[child]
        for parent in parents.get(child, ()):
            if parent in obsolete or (parent in distances and distances[parent] <= depth + 1):
                continue
            distances[parent] = depth + 1
            queue.append(parent)
    return distances


def add_hierarchy_assignments(
    assignments: dict[str, dict[str, float]], direct: dict[str, set[str]],
    parents: dict[str, set[str]], decay: float,
) -> None:
    memo: dict[str, dict[str, int]] = {}
    for gene, terms in direct.items():
        destination = assignments[gene]
        for term in terms:
            if term not in memo:
                distances = {term: 0}
                queue: deque[str] = deque([term])
                while queue:
                    child = queue.popleft()
                    for parent in parents.get(child, set()):
                        candidate = distances[child] + 1
                        if parent not in distances or candidate < distances[parent]:
                            distances[parent] = candidate
                            queue.append(parent)
                memo[term] = distances
            for ancestor, distance in memo[term].items():
                destination[ancestor] = max(destination.get(ancestor, 0.0), decay**distance)


def build_dag_assignments(args: argparse.Namespace, config: FixedConfig) -> tuple[dict[str, dict[str, float]], dict[str, object]]:
    assignments: dict[str, dict[str, float]] = defaultdict(dict)
    report: dict[str, object] = {}

    go_parents, obsolete = parse_obo(args.go_obo)
    direct_go: dict[str, set[str]] = defaultdict(set)
    opener = gzip.open if args.gaf.suffix == ".gz" else open
    with opener(args.gaf, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line or line.startswith("!"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 5 or "NOT" in fields[3].split("|") or fields[4] in obsolete:
                continue
            direct_go[fields[1]].add(fields[4])
    go_memo: dict[str, dict[str, int]] = {}
    for gene, terms in direct_go.items():
        for term in terms:
            distances = go_memo.setdefault(term, ancestor_distances(term, go_parents, obsolete))
            for ancestor, distance in distances.items():
                token = f"go:{ancestor}"
                assignments[gene][token] = max(assignments[gene].get(token, 0.0), config.go_ancestor_decay**distance)
    report["go"] = {
        "direct_genes": len(direct_go), "direct_terms": len(set().union(*direct_go.values())) if direct_go else 0,
        "obo_terms": len(go_parents), "obsolete_terms": len(obsolete),
        "edges_is_a_or_part_of": int(sum(map(len, go_parents.values()))),
    }

    wp_direct: dict[str, set[str]] = defaultdict(set)
    wp_parents: dict[str, set[str]] = defaultdict(set)
    levels = pd.read_csv(args.wormpath_levels, sep="\t", dtype=str).fillna("")
    for row in levels.itertuples(index=False, name=None):
        tokens = [f"wormpath:L{i + 1}:{str(value).strip()}" for i, value in enumerate(row)]
        for child, parent in zip(tokens[:0:-1], tokens[-2::-1]):
            if child.rsplit(":", 1)[-1] and parent.rsplit(":", 1)[-1]:
                wp_parents[child].add(parent)
    sheets = pd.read_excel(args.wormpath_xls, sheet_name=None, header=None)
    for sheet_name, frame in sheets.items():
        digits = "".join(ch for ch in str(sheet_name) if ch.isdigit())
        level = int(digits or 1)
        for _, row in frame.iloc[:, :2].dropna(how="any").iterrows():
            category, genes = str(row.iloc[0]).strip(), str(row.iloc[1])
            if not category or category.lower().startswith("category"):
                continue
            token = f"wormpath:L{level}:{category}"
            for gene in genes.replace(",", ";").split(";"):
                gene = gene.strip()
                if gene.startswith("WBGene"):
                    wp_direct[gene].add(token)
    add_hierarchy_assignments(assignments, wp_direct, wp_parents, config.hierarchy_ancestor_decay)
    report["wormpath"] = {
        "genes": len(wp_direct), "direct_terms": len(set().union(*wp_direct.values())) if wp_direct else 0,
        "dag_edges": int(sum(map(len, wp_parents.values()))), "sheets": list(sheets),
    }

    wc_direct: dict[str, set[str]] = defaultdict(set)
    wc_parents: dict[str, set[str]] = defaultdict(set)
    wc_files = sorted(args.wormcat_dir.glob("*/rgs_and_categories.csv"))
    for path in wc_files:
        tissue = path.parent.name
        frame = pd.read_csv(path, dtype=str).fillna("")
        for _, row in frame.iterrows():
            gene = str(row.get("Wormbase.ID", "")).strip()
            if not gene.startswith("WBGene"):
                continue
            chain: list[str] = []
            for level in (1, 2, 3):
                value = str(row.get(f"Category.{level}", "")).strip()
                if value:
                    chain.append(f"wormcat:{tissue}:L{level}:{value}")
            if chain:
                wc_direct[gene].add(chain[-1])
                for child, parent in zip(chain[:0:-1], chain[-2::-1]):
                    wc_parents[child].add(parent)
    add_hierarchy_assignments(assignments, wc_direct, wc_parents, config.hierarchy_ancestor_decay)
    report["wormcat"] = {
        "genes": len(wc_direct), "direct_terms": len(set().union(*wc_direct.values())) if wc_direct else 0,
        "dag_edges": int(sum(map(len, wc_parents.values()))), "tissues": [p.parent.name for p in wc_files],
    }
    report["combined"] = {
        "annotated_genes": len(assignments),
        "terms": len({term for values in assignments.values() for term in values}),
        "weighted_gene_term_links": int(sum(map(len, assignments.values()))),
    }
    return assignments, report


def build_or_load_embedding(
    genes: Sequence[str], args: argparse.Namespace, config: FixedConfig,
) -> tuple[np.ndarray, dict[str, object]]:
    cache = args.output_dir / "dag_annotation_embedding.npz"
    report_path = args.output_dir / "dag_annotation_report.json"
    if cache.exists() and report_path.exists() and not args.rebuild_embedding:
        data = np.load(cache, allow_pickle=False)
        cached_genes = data["genes"].astype(str).tolist()
        if cached_genes == list(genes):
            return data["embedding"].astype(np.float32), json.loads(report_path.read_text())

    assignments, report = build_dag_assignments(args, config)
    terms = sorted({term for values in assignments.values() for term in values})
    term_to_col = {term: i for i, term in enumerate(terms)}
    row_index = {gene: i for i, gene in enumerate(genes)}
    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    for gene, mapping in assignments.items():
        if gene not in row_index:
            continue
        for term, weight in mapping.items():
            rows.append(row_index[gene]); cols.append(term_to_col[term]); values.append(weight)
    matrix = sparse.csr_matrix((values, (rows, cols)), shape=(len(genes), len(terms)), dtype=np.float32)
    document_frequency = np.asarray((matrix > 0).sum(axis=0)).ravel()
    ic = np.log((len(genes) + 1.0) / (document_frequency + 1.0)).astype(np.float32)
    matrix = matrix.multiply(ic).tocsr()
    norm = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    matrix = sparse.diags(1.0 / np.maximum(norm, 1e-8)) @ matrix
    rank = min(config.annotation_rank, max(2, min(matrix.shape) - 1))
    svd = TruncatedSVD(n_components=rank, n_iter=7, random_state=args.seed)
    embedding = svd.fit_transform(matrix).astype(np.float32)
    if rank < config.annotation_rank:
        embedding = np.pad(embedding, ((0, 0), (0, config.annotation_rank - rank)))
    scale = embedding.std(axis=0, keepdims=True)
    embedding /= np.maximum(scale, 1e-5)
    report["embedding"] = {
        "genes_on_model_axis": len(genes), "annotated_on_axis": int((norm > 0).sum()),
        "rank": config.annotation_rank, "svd_explained_variance_ratio_sum": float(svd.explained_variance_ratio_.sum()),
        "weighting": "DAG distance decay × information content, gene L2 normalization",
    }
    np.savez_compressed(cache, genes=np.asarray(genes), embedding=embedding)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return embedding, report


def load_soft_cache(path: Path, n_rows: int, n_readouts: int) -> np.memmap:
    expected = n_rows * n_readouts * np.dtype(np.float32).itemsize
    if path.stat().st_size != expected:
        raise ValueError(f"{path} 大小不符：{path.stat().st_size} != {expected}")
    values = np.memmap(path, dtype=np.float32, mode="r", shape=(n_rows, n_readouts))
    sample = np.asarray(values[::max(1, n_rows // 10)])
    if not np.isfinite(sample).all() or sample.min() < 0 or sample.max() > 1:
        raise ValueError(f"{path} 不是 [0,1] 内有限软标签。")
    return values


class ResponseContext:
    """Sufficient statistics for a fixed-phi DeepSets response encoder."""

    def __init__(self, y: torch.Tensor, condition_ann: torch.Tensor, group_inverse: torch.Tensor, n_groups: int) -> None:
        self.n = y.shape[0]
        self.sum_y = y.sum(0)
        self.sum_y2 = y.square().sum(0)
        self.sum_e = condition_ann.sum(0)
        self.pos_num = y.T @ condition_ann
        self.group_sum_y = torch.zeros((n_groups, y.shape[1]), device=y.device, dtype=y.dtype)
        self.group_sum_y2 = torch.zeros_like(self.group_sum_y)
        self.group_sum_y.index_add_(0, group_inverse, y)
        self.group_sum_y2.index_add_(0, group_inverse, y.square())
        self.group_count = torch.bincount(group_inverse, minlength=n_groups).to(y.dtype)

    def features(
        self, readout_idx: torch.Tensor, target_ann: torch.Tensor,
        excluded_group: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = target_ann.shape[0]
        sy = self.sum_y[readout_idx].unsqueeze(0).expand(batch, -1)
        sy2 = self.sum_y2[readout_idx].unsqueeze(0).expand(batch, -1)
        pos_num = self.pos_num[readout_idx].unsqueeze(0).expand(batch, -1, -1)
        sum_e = self.sum_e.unsqueeze(0).expand(batch, -1)
        count = torch.full((batch,), float(self.n), device=target_ann.device, dtype=target_ann.dtype)
        neg_num = sum_e[:, None, :] - pos_num
        if excluded_group is not None:
            gy = self.group_sum_y[excluded_group][:, readout_idx]
            gy2 = self.group_sum_y2[excluded_group][:, readout_idx]
            gc = self.group_count[excluded_group]
            contribution = target_ann[:, None, :]
            pos_num = pos_num - gy[:, :, None] * contribution
            neg_num = neg_num - (gc[:, None] - gy)[:, :, None] * contribution
            sy = sy - gy
            sy2 = sy2 - gy2
            sum_e = sum_e - gc[:, None] * target_ann
            count = count - gc
        mean = sy / count[:, None].clamp_min(1)
        variance = (sy2 / count[:, None].clamp_min(1) - mean.square()).clamp_min(0)
        pos_centroid = pos_num / sy[:, :, None].clamp_min(1e-5)
        neg_centroid = neg_num / (count[:, None] - sy).clamp_min(1e-5)[:, :, None]
        stats = torch.stack((mean, variance.sqrt(), torch.logit(mean.clamp(1e-5, 1 - 1e-5))), dim=-1)
        return pos_centroid, neg_centroid, stats


class DagDeepSetsPredictor(nn.Module):
    def __init__(self, config: FixedConfig, n_readouts: int, marginal: np.ndarray) -> None:
        super().__init__()
        d, p = config.annotation_rank, config.annotation_projection
        self.annotation_projection = nn.Sequential(nn.Linear(d, p), nn.LayerNorm(p), nn.GELU())
        self.readout_id = nn.Embedding(n_readouts, config.readout_id_dim)
        input_dim = p * 8 + config.readout_id_dim + 3
        self.decoder = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim), nn.LayerNorm(config.hidden_dim), nn.GELU(),
            nn.Dropout(config.dropout), nn.Linear(config.hidden_dim, config.hidden_dim // 2), nn.GELU(),
            nn.Linear(config.hidden_dim // 2, 1),
        )
        self.condition_bias = nn.Sequential(nn.Linear(p, 32), nn.GELU(), nn.Linear(32, 1))
        initial = np.log(np.clip(marginal, 1e-5, 1 - 1e-5) / np.clip(1 - marginal, 1e-5, 1))
        self.readout_bias = nn.Parameter(torch.as_tensor(initial, dtype=torch.float32))

    def forward(
        self, target_ann: torch.Tensor, readout_ann: torch.Tensor, readout_idx: torch.Tensor,
        context: ResponseContext, excluded_group: torch.Tensor | None,
    ) -> torch.Tensor:
        pos, neg, stats = context.features(readout_idx, target_ann, excluded_group)
        t = self.annotation_projection(target_ann)[:, None, :]
        r = self.annotation_projection(readout_ann)[None, :, :]
        p = self.annotation_projection(pos)
        n = self.annotation_projection(neg)
        shape = (target_ann.shape[0], readout_idx.shape[0], -1)
        t_full, r_full = t.expand(shape), r.expand(shape)
        rid = self.readout_id(readout_idx)[None, :, :].expand(target_ann.shape[0], -1, -1)
        features = torch.cat((
            t_full, r_full, p, n, t_full * r_full, t_full * p,
            torch.abs(r_full - p), torch.abs(p - n), rid, stats,
        ), dim=-1)
        logits = self.decoder(features).squeeze(-1)
        return logits + self.condition_bias(t.squeeze(1)) + self.readout_bias[readout_idx][None, :]


def generalized_soft_metrics(y: np.ndarray, score: np.ndarray, fixed_k: Sequence[int]) -> tuple[dict[str, float], pd.DataFrame]:
    rows: list[dict[str, float]] = []
    for row in range(y.shape[0]):
        target = y[row].astype(np.float64, copy=False)
        probability = np.clip(score[row].astype(np.float64, copy=False), 1e-7, 1 - 1e-7)
        order = np.argsort(-score[row], kind="stable")
        sorted_y = target[order]
        cumulative = np.cumsum(sorted_y)
        ranks = np.arange(1, len(order) + 1, dtype=np.float64)
        total = float(cumulative[-1])
        record: dict[str, float] = {"row": float(row), "soft_mass": total}
        record["soft_log_loss"] = float(np.mean(-(target * np.log(probability) + (1 - target) * np.log(1 - probability))))
        record["soft_brier"] = float(np.mean((probability - target) ** 2))
        record["soft_ap"] = float(np.sum((cumulative / ranks) * sorted_y) / total) if total > 0 else math.nan
        for k in fixed_k:
            kk = min(k, len(order))
            mass = float(cumulative[kk - 1])
            record[f"soft_precision_at_{k}"] = mass / kk
            record[f"soft_recall_at_{k}"] = mass / total if total > 0 else math.nan
        rows.append(record)
    frame = pd.DataFrame(rows)
    macro = {column: float(frame[column].mean(skipna=True)) for column in frame.columns if column != "row"}
    flat_y = y.astype(np.float64, copy=False).ravel()
    flat_score = score.ravel()
    order = np.argsort(-flat_score, kind="stable")
    sorted_y = flat_y[order]
    cumulative = np.cumsum(sorted_y)
    ranks = np.arange(1, len(order) + 1, dtype=np.float64)
    total = float(cumulative[-1])
    macro["pooled_soft_ap"] = float(np.sum((cumulative / ranks) * sorted_y) / total) if total > 0 else math.nan
    macro["n_conditions_all_included"] = float(y.shape[0])
    macro["n_pairs"] = float(y.size)
    return macro, frame


def pooled_pr_curve(y: np.ndarray, score: np.ndarray, points: int = 401) -> pd.DataFrame:
    flat_y = y.astype(np.float64, copy=False).ravel()
    order = np.argsort(-score.ravel(), kind="stable")
    sorted_y = flat_y[order]
    cumulative = np.cumsum(sorted_y)
    ranks = np.arange(1, len(order) + 1, dtype=np.float64)
    indices = np.unique(np.linspace(0, len(order) - 1, min(points, len(order))).astype(np.int64))
    total = max(float(cumulative[-1]), 1e-12)
    return pd.DataFrame({
        "selected_pairs": ranks[indices].astype(np.int64),
        "soft_recall": cumulative[indices] / total,
        "soft_precision": cumulative[indices] / ranks[indices],
        "score_threshold": score.ravel()[order[indices]],
    })


@torch.no_grad()
def predict(
    model: DagDeepSetsPredictor, target_ann: torch.Tensor, readout_ann: torch.Tensor,
    context: ResponseContext, batch_conditions: int, batch_readouts: int,
) -> np.ndarray:
    model.eval()
    output = np.empty((target_ann.shape[0], readout_ann.shape[0]), dtype=np.float32)
    for bs in range(0, target_ann.shape[0], batch_conditions):
        target = target_ann[bs:bs + batch_conditions]
        for rs in range(0, readout_ann.shape[0], batch_readouts):
            rid = torch.arange(rs, min(rs + batch_readouts, readout_ann.shape[0]), device=target_ann.device)
            with torch.autocast(device_type=target_ann.device.type, dtype=torch.bfloat16, enabled=target_ann.device.type == "cuda"):
                logits = model(target, readout_ann[rid], rid, context, None)
            output[bs:bs + len(target), rs:rs + len(rid)] = torch.sigmoid(logits).float().cpu().numpy()
    return output


def train_fold(
    y_np: np.ndarray, condition_ann: np.ndarray, condition_groups: Sequence[str], readout_ann_np: np.ndarray,
    config: FixedConfig, epochs: int, seed: int, device: torch.device, dry_run: bool,
) -> tuple[DagDeepSetsPredictor, ResponseContext, list[dict[str, float]]]:
    set_seed(seed)
    # memmap is read-only; take one owned copy before transferring it to the GPU.
    y = torch.as_tensor(np.array(y_np, dtype=np.float32, copy=True), device=device)
    condition_ann_t = torch.as_tensor(condition_ann, device=device)
    readout_ann = torch.as_tensor(readout_ann_np, device=device)
    unique_groups = sorted(set(condition_groups))
    group_map = {group: i for i, group in enumerate(unique_groups)}
    group_inverse = torch.as_tensor([group_map[g] for g in condition_groups], device=device, dtype=torch.long)
    context = ResponseContext(y, condition_ann_t, group_inverse, len(unique_groups))
    marginal = y.mean(0).float().cpu().numpy()
    model = DagDeepSetsPredictor(config, y.shape[1], marginal).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    history: list[dict[str, float]] = []
    n_epochs = 1 if dry_run else epochs
    for epoch in range(1, n_epochs + 1):
        model.train()
        rng = np.random.default_rng(stable_seed(seed, epoch))
        condition_order = rng.permutation(y.shape[0])
        readout_order = rng.permutation(y.shape[1])
        total_loss = total_bce = total_rank = pairs = 0.0
        started = time.time()
        for bs in range(0, len(condition_order), config.batch_conditions):
            rows_np = condition_order[bs:bs + config.batch_conditions]
            rows = torch.as_tensor(rows_np, device=device, dtype=torch.long)
            for rs in range(0, len(readout_order), config.batch_readouts):
                rid = torch.as_tensor(readout_order[rs:rs + config.batch_readouts], device=device, dtype=torch.long)
                target = y[rows][:, rid]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(condition_ann_t[rows], readout_ann[rid], rid, context, group_inverse[rows])
                    raw_bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
                    weights = 1.0 + (config.soft_positive_weight - 1.0) * target
                    bce = (raw_bce * weights).mean()
                    mass = target.sum(1)
                    valid = mass > 1e-6
                    if valid.any():
                        distribution = target[valid] / mass[valid, None]
                        rank_loss = -(distribution * F.log_softmax(logits[valid], dim=1)).sum(1).mean()
                        rank_loss = rank_loss / math.log(max(2, target.shape[1]))
                    else:
                        rank_loss = logits.sum() * 0
                    loss = bce + config.listwise_weight * rank_loss
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
                optimizer.step()
                count = float(target.numel())
                total_loss += float(loss.detach()) * count
                total_bce += float(bce.detach()) * count
                total_rank += float(rank_loss.detach()) * count
                pairs += count
                if dry_run:
                    break
            if dry_run:
                break
        history.append({
            "epoch": float(epoch), "loss": total_loss / pairs, "weighted_soft_bce": total_bce / pairs,
            "normalized_listwise_loss": total_rank / pairs, "seconds": time.time() - started,
        })
        print(json.dumps(history[-1], ensure_ascii=False), flush=True)
    return model, context, history


def main() -> None:
    args = parse_args()
    config = FixedConfig(epochs=args.epochs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fixed_config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    conditions, readouts = load_axes(args.sparse_matrix)
    genes = sorted(set(conditions).union(readouts))
    embedding, dag_report = build_or_load_embedding(genes, args, config)
    gene_to_row = {gene: i for i, gene in enumerate(genes)}
    condition_embedding = embedding[[gene_to_row[g] for g in conditions]]
    readout_embedding = embedding[[gene_to_row[g] for g in readouts]]
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    print(json.dumps({"device": str(device), "conditions": len(conditions), "readouts": len(readouts), "dag": dag_report["combined"]}, ensure_ascii=False), flush=True)

    fold_summaries: list[dict[str, float]] = []
    for fold in args.folds:
        fold_dir = args.output_dir / f"repeat_{args.repeat}" / f"fold_{fold}"
        done_path = fold_dir / "metrics.json"
        if args.resume and done_path.exists():
            fold_summaries.append(json.loads(done_path.read_text()))
            continue
        fold_dir.mkdir(parents=True, exist_ok=True)
        split_path = args.legacy_root / "final_merged" / "splits" / f"repeat_{args.repeat}" / f"fold_{fold}.json"
        split = json.loads(split_path.read_text())
        train_rows = rows_for_groups(conditions, split["outer_train_groups"])
        test_rows = rows_for_groups(conditions, split["test_groups"])
        cache_dir = args.legacy_root / f"shard_r{args.repeat}" / "fold_local_soft_targets"
        train_cache = cache_dir / f"r{args.repeat}_f{fold}_outer_train.float32.bin"
        test_cache = cache_dir / f"r{args.repeat}_f{fold}_outer_test.float32.bin"
        y_train = load_soft_cache(train_cache, len(train_rows), len(readouts))
        y_test = load_soft_cache(test_cache, len(test_rows), len(readouts))
        fold_seed = stable_seed(args.seed, args.repeat, fold)
        started = time.time()
        model, context, history = train_fold(
            y_train, condition_embedding[train_rows], [conditions[i] for i in train_rows], readout_embedding,
            config, args.epochs, fold_seed, device, args.dry_run,
        )
        scores = predict(
            model, torch.as_tensor(condition_embedding[test_rows], device=device),
            torch.as_tensor(readout_embedding, device=device), context,
            config.batch_conditions, config.batch_readouts,
        )
        metrics, per_condition = generalized_soft_metrics(np.asarray(y_test), scores, (10, 50, 100, 250, 500))
        marginal_scores = np.broadcast_to(np.asarray(y_train).mean(axis=0, dtype=np.float64).astype(np.float32), scores.shape)
        marginal_metrics, _ = generalized_soft_metrics(np.asarray(y_test), marginal_scores, (10, 50, 100, 250, 500))
        metrics.update({f"marginal_{key}": value for key, value in marginal_metrics.items()})
        metrics.update({"repeat": float(args.repeat), "fold": float(fold), "training_seconds": time.time() - started})
        per_condition.insert(0, "condition_wbid", [conditions[i] for i in test_rows])
        per_condition.insert(1, "global_row", test_rows)
        per_condition.to_csv(fold_dir / "per_condition_soft_metrics.csv", index=False)
        pooled_pr_curve(np.asarray(y_test), scores).to_csv(fold_dir / "pooled_soft_pr_curve.csv", index=False)
        np.savez_compressed(
            fold_dir / "oof_scores.npz", test_rows=test_rows, scores=scores.astype(np.float32),
            marginal_readout_scores=marginal_scores[0].astype(np.float32),
        )
        torch.save({"state_dict": model.state_dict(), "config": asdict(config), "readouts": readouts}, fold_dir / "model.pt")
        (fold_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        done_path.write_text(json.dumps(metrics, indent=2, allow_nan=True) + "\n")
        fold_summaries.append(metrics)
        print(json.dumps({"fold_done": fold, **metrics}, ensure_ascii=False), flush=True)
        del model, context
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if args.dry_run:
            break

    if fold_summaries:
        summary = pd.DataFrame(fold_summaries)
        summary.to_csv(args.output_dir / "fold_summary.csv", index=False)
        aggregate = {column: float(summary[column].mean()) for column in summary.columns if column not in {"repeat", "fold"}}
        (args.output_dir / "aggregate_metrics.json").write_text(json.dumps(aggregate, indent=2, allow_nan=True) + "\n")

    # Build one exact out-of-fold PR result over every completed test partition.
    if not args.dry_run:
        all_rows: list[np.ndarray] = []
        all_y: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        all_marginal: list[np.ndarray] = []
        for fold in args.folds:
            fold_dir = args.output_dir / f"repeat_{args.repeat}" / f"fold_{fold}"
            score_path = fold_dir / "oof_scores.npz"
            if not score_path.exists():
                continue
            saved = np.load(score_path, allow_pickle=False)
            test_rows = saved["test_rows"].astype(np.int64)
            cache = args.legacy_root / f"shard_r{args.repeat}" / "fold_local_soft_targets" / f"r{args.repeat}_f{fold}_outer_test.float32.bin"
            y_test = load_soft_cache(cache, len(test_rows), len(readouts))
            all_rows.append(test_rows)
            all_y.append(np.asarray(y_test))
            all_scores.append(saved["scores"].astype(np.float32))
            all_marginal.append(np.broadcast_to(saved["marginal_readout_scores"], saved["scores"].shape))
        if all_rows:
            oof_rows = np.concatenate(all_rows)
            oof_y = np.concatenate(all_y)
            oof_scores = np.concatenate(all_scores)
            oof_marginal = np.concatenate(all_marginal)
            order = np.argsort(oof_rows)
            oof_rows, oof_y, oof_scores, oof_marginal = (
                value[order] for value in (oof_rows, oof_y, oof_scores, oof_marginal)
            )
            if len(np.unique(oof_rows)) != len(oof_rows):
                raise RuntimeError("OOF 汇总出现重复实验行。")
            exact, exact_per_condition = generalized_soft_metrics(oof_y, oof_scores, (10, 50, 100, 250, 500))
            baseline_exact, _ = generalized_soft_metrics(oof_y, oof_marginal, (10, 50, 100, 250, 500))
            exact.update({f"marginal_{key}": value for key, value in baseline_exact.items()})
            exact["repeat"] = float(args.repeat)
            exact["completed_folds"] = float(len(all_rows))
            exact_per_condition.insert(0, "condition_wbid", [conditions[i] for i in oof_rows])
            exact_per_condition.insert(1, "global_row", oof_rows)
            exact_per_condition.to_csv(args.output_dir / "oof_per_condition_soft_metrics.csv", index=False)
            pooled_pr_curve(oof_y, oof_scores, points=1001).to_csv(args.output_dir / "oof_pooled_soft_pr_curve.csv", index=False)
            np.savez_compressed(args.output_dir / f"oof_scores_repeat_{args.repeat}.npz", rows=oof_rows, scores=oof_scores)
            (args.output_dir / "oof_exact_metrics.json").write_text(json.dumps(exact, indent=2, allow_nan=True) + "\n")


if __name__ == "__main__":
    main()
