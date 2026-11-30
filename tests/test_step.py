import json
import math
import unittest
from pathlib import Path

import numpy as np

from tied_kfac import (
    Archive,
    BatchView,
    IdentityMismatch,
    Layout,
    Request,
    run_training_step,
)

BUNDLE_PATH = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
# 手算基准(见交换格式):Z = 6.5,ḡ = [1,-6,2,4,26,12]/13
HAND_DIRECTION = np.array([-1.0, -1.0, -0.5, -1.0, -0.5, -0.75])
LIN = 22.0 / 13.0  # -ḡᵀd
QUAD = 22.0 / 13.0  # dᵀFd/2


def load_bundle():
    return json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))


class StepTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle()
        self.layout = Layout.from_dict(self.bundle["layout"])
        self.request = Request.from_dict(self.bundle["request"])
        self.view = BatchView.from_bundle(self.layout, self.bundle)
        self.outcome = run_training_step(self.view, self.request)

    def test_delivery_matches_hand_computed(self):
        outcome = self.outcome
        self.assertEqual(outcome.status, "delivered")
        self.assertEqual(outcome.damping, 0.0)
        np.testing.assert_allclose(outcome.direction, HAND_DIRECTION, atol=1e-9)
        expected_step = math.sqrt(0.04 / QUAD)
        self.assertAlmostEqual(outcome.step, expected_step, places=9)
        self.assertAlmostEqual(outcome.decrease, expected_step * LIN - 0.04, places=9)
        self.assertAlmostEqual(outcome.cost, 0.04, places=9)  # 信赖上限顶格

    def test_stats(self):
        stats = self.outcome.stats
        self.assertAlmostEqual(stats["weight_sum"], 6.5)
        np.testing.assert_allclose(
            stats["gbar"], np.array([1.0, -6.0, 2.0, 4.0, 26.0, 12.0]) / 13.0
        )
        self.assertEqual(stats["participants"], ["s14", "s17", "s7", "s9"])
        self.assertEqual(stats["missing"], {})

    def test_first_deliverable_level_wins(self):
        levels = self.outcome.levels
        self.assertEqual(
            [level.status for level in levels],
            ["delivered", "not_attempted", "not_attempted"],
        )
        for block in levels[0].blocks:
            self.assertLessEqual(block.residual, 1e-9)

    def test_step_is_argmax_of_predicted_decrease(self):
        # 解析步长的预测下降不输任何可行网格步长
        best = max(
            np.linspace(0.0, self.request.max_step, 40001),
            key=lambda a: (a * LIN - a * a * QUAD) if a * a * QUAD <= 0.04 + 1e-12 else -1.0,
        )
        best_decrease = best * LIN - best * best * QUAD
        self.assertGreaterEqual(self.outcome.decrease, best_decrease - 1e-9)

    def test_cross_block_report(self):
        report = self.outcome.quad_report
        self.assertAlmostEqual(report.total, 2.0 * QUAD)
        self.assertAlmostEqual(report.diag_total, QUAD)
        self.assertAlmostEqual(report.cross_total, QUAD)
        self.assertAlmostEqual(report.cross_per_pair[(0, 1)], QUAD)
        # 逐样本跨块贡献:2·w_s·(d_b0·g_s[b0])·(d_b1·g_s[b1])/Z
        self.assertAlmostEqual(report.cross_per_sample["s7"], 4.0 / 6.5)
        self.assertAlmostEqual(report.cross_per_sample["s9"], 0.0)
        self.assertAlmostEqual(report.cross_per_sample["s14"], 1.0 / 6.5)
        self.assertAlmostEqual(report.cross_per_sample["s17"], 6.0 / 6.5)
        self.assertAlmostEqual(
            report.diag_total + report.cross_total, report.total, places=12
        )

    def test_incomplete_batch_refused_then_resubmitted(self):
        shard_ids = [shard["id"] for shard in self.bundle["shards"]]
        partial = BatchView.from_bundle(
            self.layout, self.bundle, shard_ids=tuple(shard_ids[:-1])
        )
        early = run_training_step(partial, self.request)
        self.assertEqual(early.status, "refused")
        self.assertIn("s7", early.reason)
        self.assertEqual(early.stats["missing"], {"s7": ("touch",)})
        # 已完整样本的统计仍可查看
        self.assertAlmostEqual(early.stats["weight_sum"], 4.5)
        self.assertEqual(early.stats["participants"], ["s14", "s17", "s9"])
        self.assertIsNone(early.direction)
        # 补齐伴随后重新提交,只用本次完整样本与布局
        full = run_training_step(self.view, self.request)
        self.assertEqual(full.status, "delivered")

    def test_all_levels_rejected_report_reasons(self):
        request = Request(
            damping=(0.0, 0.01, 0.2),
            residual_tol=1e-9,
            max_step=1.0,
            trust_cap=1e-8,  # 信赖上限过紧,任何档都达不到最低下降
            min_decrease=0.001,
            workspace_cells=192,
        )
        outcome = run_training_step(self.view, request)
        self.assertEqual(outcome.status, "refused")
        for level in outcome.levels:
            self.assertEqual(level.status, "rejected")
            self.assertIn("最低下降", level.reason)

    def test_evaluate_all_levels_keeps_first_deliverable(self):
        outcome = run_training_step(self.view, self.request, evaluate_all=True)
        self.assertEqual(outcome.status, "delivered")
        self.assertEqual(outcome.damping, 0.0)
        np.testing.assert_allclose(outcome.direction, HAND_DIRECTION, atol=1e-9)
        self.assertEqual(outcome.levels[0].status, "delivered")
        for level in outcome.levels[1:]:
            self.assertNotEqual(level.status, "not_attempted")
            if level.status == "rejected":
                self.assertIsNotNone(level.reason)

    def test_archive_binds_layout_identity(self):
        archive = Archive()
        delivery = archive.record(self.outcome, self.view)
        update = archive.apply(delivery, "w-base")
        np.testing.assert_allclose(update, self.outcome.step * self.outcome.direction)
        with self.assertRaises(IdentityMismatch):
            archive.apply(delivery, "w-next")
        # 旧方向仍可用于研究回查
        self.assertEqual(len(archive.review()), 1)
        self.assertEqual(len(archive.review("w-next")), 0)
        self.assertEqual(archive.review("w-base")[0].damping, 0.0)

    def test_archive_refuses_undelivered(self):
        shard_ids = [shard["id"] for shard in self.bundle["shards"]]
        partial = BatchView.from_bundle(
            self.layout, self.bundle, shard_ids=tuple(shard_ids[:-1])
        )
        early = run_training_step(partial, self.request)
        with self.assertRaises(ValueError):
            Archive().record(early, partial)

    def test_replacement_layout_is_valid_but_distinct(self):
        replacement = Layout.from_dict(self.bundle["replacement"])
        self.assertEqual(replacement.layout_id, "w-next")
        self.assertNotEqual(replacement.blocks, self.layout.blocks)


if __name__ == "__main__":
    unittest.main()
