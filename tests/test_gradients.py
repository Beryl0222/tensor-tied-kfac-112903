import json
import unittest
from pathlib import Path

import numpy as np

from tied_kfac import BatchView, Layout, Request, run_training_step
from tied_kfac.curvature import Curvature
from tied_kfac.gradients import contribution_gradient
from tied_kfac.workspace import Workspace

BUNDLE_PATH = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"


def load_bundle():
    return json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))


class GradientTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle()
        self.layout = Layout.from_dict(self.bundle["layout"])
        self.view = BatchView.from_bundle(self.layout, self.bundle)

    def test_direct_contribution(self):
        contrib = self.view.contributions[("s7", "pose")]
        # direct: 物理梯度 = u xᵀ,行优先
        np.testing.assert_allclose(
            contribution_gradient(self.layout, contrib),
            [1.0, 0.5, -1.0, -0.5, 2.0, 1.0],
        )

    def test_transpose_contribution(self):
        contrib = self.view.contributions[("s7", "touch")]
        # transpose: 物理梯度 = x uᵀ,行优先
        np.testing.assert_allclose(
            contribution_gradient(self.layout, contrib),
            [0.5, -0.5, 0.0, 0.0, 1.0, -1.0],
        )

    def test_same_sample_uses_merge_into_one_gradient(self):
        # 同一样本的两个用途(跨分片送达)合成一份梯度
        from tied_kfac.gradients import accumulate_sample_gradient

        out = np.zeros(self.layout.size)
        accumulate_sample_gradient(self.layout, self.view.contributions_of("s7"), out)
        np.testing.assert_allclose(out, [1.5, 0.0, -1.0, -0.5, 3.0, 0.0])

    def test_canceling_sample_and_masked_use(self):
        from tied_kfac.gradients import accumulate_sample_gradient

        out = np.zeros(self.layout.size)
        accumulate_sample_gradient(self.layout, self.view.contributions_of("s9"), out)
        np.testing.assert_allclose(out, np.zeros(6))  # 两路正好抵消
        out = np.zeros(self.layout.size)
        accumulate_sample_gradient(self.layout, self.view.contributions_of("s14"), out)
        np.testing.assert_allclose(out, [1.0, 0.0, 0.0, 0.0, 2.0, 0.0])  # touch 已屏蔽

    def test_zero_gradient_sample_still_normalizes(self):
        curvature = Curvature(self.layout, self.view, Workspace(192))
        self.assertIn("s9", curvature.samples)  # 梯度抵消仍参加归一
        self.assertAlmostEqual(curvature.z, 6.5)
        np.testing.assert_allclose(
            curvature.gbar, np.array([1.0, -6.0, 2.0, 4.0, 26.0, 12.0]) / 13.0
        )

    def test_duplicate_record_rejected(self):
        bundle = load_bundle()
        dup = dict(bundle["shards"][0]["factors"][0])
        bundle["shards"][1]["factors"].append(dup)
        with self.assertRaises(ValueError):
            BatchView.from_bundle(self.layout, bundle)

    def test_invalid_records_dropped_and_block_step(self):
        bundle = load_bundle()
        factors = bundle["shards"][2]["factors"]  # late-touch: s7/touch
        factors[0] = {"sample": "s7", "use": "touch", "u": [1.0], "x": [0.5, 0.0, 1.0]}
        view = BatchView.from_bundle(self.layout, bundle)
        reasons = [d.reason for d in view.drops]
        self.assertTrue(any("维度不符" in r for r in reasons))
        self.assertEqual(view.missing_uses(), {"s7": ("touch",)})
        outcome = run_training_step(view, Request.from_dict(bundle["request"]))
        self.assertEqual(outcome.status, "refused")

    def test_unknown_use_dropped(self):
        bundle = load_bundle()
        bundle["shards"][0]["factors"].append(
            {"sample": "s9", "use": "ghost", "u": [1.0, 1.0, 1.0], "x": [1.0, 1.0]}
        )
        view = BatchView.from_bundle(self.layout, bundle)
        self.assertTrue(any("越界用途" in d.reason for d in view.drops))
        # 未登记用途不影响样本完整性
        self.assertEqual(view.missing_uses(), {})


if __name__ == "__main__":
    unittest.main()
