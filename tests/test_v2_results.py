"""Integration checks for the committed v2 runs."""
import json
import unittest

import numpy as np
import pandas as pd

import eval_kernels as kernels
import eval_protocol as ep
from eval_stratum import _header


class ResultsTests(unittest.TestCase):
    def test_protocol_and_tree(self):
        root = ep.RESULTS / "eval_protocol_dualfdr"
        groups = np.array(_header(ep.LABEL_SOURCES["dualfdr"]))
        expected = ep.fold_manifest(groups, ep.outer_tasks(groups, 3, 10, 20261129))
        for tag, suffix in [("main", ""), ("shuffle_control", "_shuffle")]:
            pd.testing.assert_frame_equal(expected, pd.read_csv(root / f"folds_{tag}.csv"))
            tree = ep.RESULTS / ("eval_tree_dualfdr" + suffix)
            selected = pd.read_csv(tree / "selected_configs.csv")
            self.assertEqual(selected.groupby(["repeat", "fold"]).ngroups, 30)
            self.assertFalse(selected.duplicated(["repeat", "fold", "model"]).any())
            paired = kernels.paired_vs(pd.read_csv(tree / "per_condition.csv"),
                                       root / f"per_condition_{tag}.csv")
            scored = paired[paired.npos >= 10]
            self.assertEqual(len(scored), 331 * 3)
            self.assertEqual(scored.wbid.nunique(), 314)
            diff = scored.ap_tree_wormpath - scored.ap_text_only
            actual = diff.groupby([scored.wbid, scored.col]).mean().groupby(level=0).mean().mean()
            summary = pd.read_csv(tree / "summary.csv")
            reported = summary[(summary.min_pos == 10) & (summary.model == "tree_wormpath")]
            self.assertAlmostEqual(actual, reported.d_vs_text_only.item())

    def test_program_runs_agree(self):
        root = ep.RESULTS / "eval_programs_dualfdr"
        manifest = pd.read_csv(root / "folds.csv")
        hashes = json.loads((root / "config.json").read_text())["fold_program_sha256"]
        self.assertEqual(len(hashes), 10)
        keys = ["target", "split", "col", "wbid", "n_calls", "metabolic"]
        base = pd.read_csv(root / "per_construct.csv").set_index(keys).sort_index()
        self.assertEqual(len(base), 4 * 1013)
        for name in ("flux", "combo"):
            path = ep.RESULTS / f"eval_programs_{name}_dualfdr"
            pd.testing.assert_frame_equal(manifest, pd.read_csv(path / "folds.csv"))
            self.assertEqual(hashes, json.loads((path / "config.json").read_text())["fold_program_sha256"])
            other = pd.read_csv(path / "per_construct.csv").set_index(keys).sort_index()
            common = base.columns.intersection(other.columns)
            pd.testing.assert_frame_equal(base[common], other[common], atol=1e-10, rtol=1e-10)
            if name == "flux":
                np.testing.assert_allclose(base.ridge_r, other.ridge_icel_r, atol=1e-10)
            else:
                d = other.reset_index()
                d = d[(d.split == "plate") & (d.target == "published")]
                eligible = d.groupby("wbid").covered.all() & (d.groupby("wbid").n_calls.max() >= 21)
                summary = pd.read_csv(path / "summary.csv")
                pop = summary[(summary.split == "plate") & (summary.population == "responsive, covered")]
                self.assertEqual(pop.n_wbids.unique().item(), eligible.sum())
