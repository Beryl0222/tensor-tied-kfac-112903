import json
import unittest
from pathlib import Path

import numpy as np

from tied_kfac import BatchView, Layout, Request, run_training_step
from tied_kfac.synthetic import synthetic_bundle

BUNDLE_PATH = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"

SINGULAR_BUNDLE = {
    "layout": {
        "id": "tiny",
        "rows": 2,
        "cols": 2,
        "uses": {"pose": "direct"},
        "blocks": [[0, 1, 2, 3]],
    },
    "weights": {"a": 1.0, "b": 1.0},
    "expected": {"a": ["pose"], "b": ["pose"]},
    "masked": {},
    "shards": [
        {
            "id": "p0",
            "factors": [
                {"sample": "a", "use": "pose", "u": [1.0, 0.0], "x": [1.0, 0.0]},
                {"sample": "b", "use": "pose", "u": [0.0, 1.0], "x": [0.0, 1.0]},
            ],
        }
    ],
    "request": {
        "damping": [0.0],
        "residual_tol": 1e-9,
        "max_step": 10.0,
        "trust_cap": 1e9,
        "min_decrease": 0.0,
        "workspace_cells": 1000,
    },
}


def load_bundle():
    return json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))


def run_small(solver):
    bundle = load_bundle()
    layout = Layout.from_dict(bundle["layout"])
    request = Request.from_dict(bundle["request"], solver=solver)
    view = BatchView.from_bundle(layout, bundle)
    return run_training_step(view, request)


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle()
        self.layout = Layout.from_dict(self.bundle["layout"])
        self.view = BatchView.from_bundle(self.layout, self.bundle)

    def test_budget_too_small_for_stats(self):
        request = Request(
            damping=(0.0,), residual_tol=1e-9, max_step=1.0,
            trust_cap=0.04, min_decrease=0.001, workspace_cells=10,
        )
        outcome = run_training_step(self.view, request)
        self.assertEqual(outcome.status, "refused")
        self.assertIn("工作区", outcome.reason)

    def test_budget_too_small_for_block_solve(self):
        # 统计峰值约 20 单元;块求解需要更多,预算 25 应让各档以工作区原因拒绝
        request = Request(
            damping=(0.0, 0.01), residual_tol=1e-9, max_step=1.0,
            trust_cap=0.04, min_decrease=0.001, workspace_cells=25,
        )
        outcome = run_training_step(self.view, request)
        self.assertEqual(outcome.status, "refused")
        for level in outcome.levels:
            self.assertEqual(level.status, "rejected")
            self.assertIn("工作区", level.reason)

    def test_cg_matches_dense(self):
        dense = run_small("dense")
        cg = run_small("cg")
        self.assertEqual(dense.status, "delivered")
        self.assertEqual(cg.status, "delivered")
        np.testing.assert_allclose(cg.direction, dense.direction, atol=1e-8)
        self.assertTrue(
            all(b.method == "cg" for b in cg.levels[0].blocks),
            "强制 cg 时应走迭代路径",
        )

    def test_zero_damping_singular_min_norm(self):
        # F = diag(0.5, 0, 0, 0.5) 奇异;零阻尼应交付最小范数解 [-1,0,0,-1]
        for solver in ("dense", "cg"):
            layout = Layout.from_dict(SINGULAR_BUNDLE["layout"])
            request = Request.from_dict(SINGULAR_BUNDLE["request"], solver=solver)
            view = BatchView.from_bundle(layout, SINGULAR_BUNDLE)
            outcome = run_training_step(view, request)
            self.assertEqual(outcome.status, "delivered", msg=solver)
            np.testing.assert_allclose(
                outcome.direction, [-1.0, 0.0, 0.0, -1.0], atol=1e-9, err_msg=solver
            )
            self.assertLessEqual(outcome.levels[0].blocks[0].residual, 1e-9)

    def test_large_recipe_fits_workspace(self):
        recipe = self.bundle["large_recipe"]
        big = synthetic_bundle(recipe)
        layout = Layout.from_dict(big["layout"])
        request = Request.from_dict(big["request"])
        view = BatchView.from_bundle(layout, big)
        outcome = run_training_step(view, request)
        n = layout.size
        self.assertLess(
            outcome.workspace_peak, n * n, "不得落成完整 Fisher"
        )
        self.assertLessEqual(outcome.workspace_peak, request.workspace_cells)
        self.assertEqual(outcome.status, "delivered")
        methods = {b.method for b in outcome.levels[0].blocks}
        self.assertIn("cg", methods)  # 257 单元的块超出稠密预算,走矩阵自由迭代
        for block in outcome.levels[0].blocks:
            self.assertLessEqual(block.residual, request.residual_tol)


if __name__ == "__main__":
    unittest.main()
