"""Run from the repo root with python -m unittest discover -s tests."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import build_program_activity as activity
import eval_kernels as kernels
import eval_magnitude as magnitude
import eval_programs as programs
import eval_protocol as ep
from eval_stratum import _header


class GroupTests(unittest.TestCase):
    def test_outer_and_inner(self):
        groups = np.repeat(np.arange(60), [1, 2, 3] * 20)
        tasks = ep.outer_tasks(groups, 3, 10, 20261129)
        manifest = ep.fold_manifest(groups, tasks)
        self.assertEqual(len(manifest), 3 * len(groups))
        self.assertFalse(manifest.duplicated(["repeat", "col"]).any())
        self.assertEqual(manifest.groupby(["repeat", "wbid"]).fold.nunique().max(), 1)
        partitions = set()
        for _, run in manifest.groupby("repeat"):
            partitions.add(frozenset(frozenset(f.col) for _, f in run.groupby("fold")))
        self.assertEqual(len(partitions), 3)
        for r, fold, tr, te, seed in tasks:
            self.assertFalse(set(groups[tr]) & set(groups[te]))
            for it, iv in ep.group_folds(groups, 5, seed * 7919 + r * 101 + fold, tr):
                self.assertEqual(set(it) | set(iv), set(tr))
                self.assertFalse(set(groups[it]) & set(groups[iv]))

    def test_duplicate_partition_rejected_even_if_fold_ids_change(self):
        with self.assertRaisesRegex(ValueError, "repeated outer partition"):
            ep.outer_tasks(np.arange(4), 2, 4, 0)

    def test_pairing_cannot_drop_rows(self):
        frame = pd.DataFrame(dict(repeat=[0, 0], fold=[0, 1], col=[0, 1], wbid=["a", "b"],
                                  npos=[11, 12], ap_marginal=[0.2, 0.3]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "baseline.csv"
            frame.assign(ap_knn=0.3, ap_ridge=0.4).to_csv(path, index=False)
            self.assertEqual(len(kernels.paired_vs(frame, path)), 2)
            for wrong in (frame.iloc[:1], frame.assign(fold=[1, 0]), frame.assign(wbid=["b", "a"])):
                with self.assertRaises(ValueError):
                    kernels.paired_vs(wrong, path)

    def test_tied_ap_matches_outer_scoring(self):
        rng = np.random.default_rng(9)
        y = np.array([0, 1, 1, 0, 1, 0])
        for s in (np.ones(6), np.array([3, 3, 1, 2, 2, 1]), rng.normal(size=6)):
            self.assertAlmostEqual(kernels.fast_ap(y, s), average_precision_score(y, s))
            self.assertAlmostEqual(kernels.fast_ap(y, s), kernels.fast_ap(y[::-1], s[::-1]))

    def test_repeat_baseline_excludes_the_held_gene(self):
        y = np.array([[1] * 10 + [0] * 10, [1] * 10 + [0] * 10, [0] * 10 + [1] * 10])
        groups = np.array(["a", "a", "b"])
        z = np.random.default_rng(0).normal(size=(20, 3))
        pairs = magnitude.replicate_ceiling(y, z, groups, None)
        np.testing.assert_allclose(pairs.ap_marginal_leave_wbid_out, 0.5)

    def test_tied_neighbors(self):
        pred = kernels.knn_pred(np.ones((1, 3)), np.eye(3), 2, 1, 0, np.ones(3) / 3)
        np.testing.assert_allclose(pred, [[0.5, 0.5, 0.0]])


class ProgramTests(unittest.TestCase):
    def test_duplicate_constructs(self):
        committed = pd.read_csv(ep.DATA / "rewiring_program_activity_constructs.csv")
        meta = activity.construct_metadata(committed.construct)
        self.assertTrue(meta.rnai_id.is_unique)
        self.assertEqual(len(meta), 1109)
        raw = np.array(_header(ep.LFC_PATH))
        valid = meta.wbgene.notna()
        np.testing.assert_array_equal(meta.wbgene[valid], raw[valid])
        self.assertEqual(meta.wbgene.duplicated()[valid].sum(), 43)
        m = meta[meta.is_metabolic.eq(True)]
        self.assertEqual((len(m), m.wbgene.nunique()), (888, 849))
        self.assertEqual(meta.loc[meta.wbgene == "WBGene00009051", "n_de"].tolist(), [450, 608, 43])
        self.assertTrue(meta.loc[valid & meta.n_de.isna(), "is_responsive"].isna().all())
        self.assertEqual(pd.read_csv(ep.DATA / "rewiring_program_activity_metabolic.csv").construct.tolist(),
                         m.construct.tolist())

    def test_constant_features_masked(self):
        F = np.array([[0, 1, 2], [0, 3, 2], [1, 4, 9]])
        train, test = programs.standardize(F, [0, 1], [2])
        np.testing.assert_allclose(train, [[-1], [1]])
        np.testing.assert_allclose(test, [[2]])

    def test_fold_local_program_permutation(self):
        splits = [(None, np.arange(4)), (None, np.arange(4, 8))]
        rng = np.random.default_rng(2)
        truth, pred = rng.normal(size=(2, 8, 3))
        original = programs.program_rho(truth, pred, splits)
        for matrix in (truth, pred):
            matrix[4:] = matrix[4:, ::-1]
        self.assertAlmostEqual(programs.program_rho(truth, pred, splits), original)
        self.assertEqual(programs.program_rho(truth, np.zeros_like(pred), splits), 0.0)

    def test_hash_independent_features_and_folds(self):
        probe = """
import hashlib
import numpy as np
import eval_programs as p
import eval_protocol as ep
from eval_stratum import _header, PRE
g = np.array(_header(ep.LABEL_SOURCES['dualfdr']))
keys = _header(PRE)
lib = np.array(['_'.join(keys[j].split('_')[-2:]) for j in ep.occurrence_align(g, _header(ep.LFC_PATH))])
F, sub, _ = p.icel_features(g)
manifest = p.split_manifest(g, lib, sub)
for kind in ('geneLib', 'plate', 'pathway'):
    for tr, te in p.program_splits(manifest, kind):
        assert not set(g[tr]) & set(g[te])
        assert np.max(np.abs(p.standardize(F, tr, te)[1])) < 1e6
print(hashlib.sha256(F.tobytes() + manifest.to_csv(index=False).encode()).hexdigest())
"""
        hashes = {subprocess.check_output([sys.executable, "-c", probe],
                                          env=dict(os.environ, PYTHONHASHSEED=str(seed)))
                  for seed in (0, 1, 5)}
        self.assertEqual(len(hashes), 1)


if __name__ == "__main__":
    unittest.main()
