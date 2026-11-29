from pathlib import Path
import json
import unittest

import numpy as np


class ExchangeTests(unittest.TestCase):
    def test_exchange_bundle(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        layout = bundle["layout"]
        n = layout["rows"] * layout["cols"]
        self.assertEqual(sorted(sum(layout["blocks"], [])), list(range(n)))
        self.assertNotEqual(layout["blocks"], bundle["replacement"]["blocks"])
        observations = set()
        for shard in bundle["shards"]:
            for item in shard["factors"]:
                key = (item["sample"], item["use"])
                self.assertNotIn(key, observations)
                observations.add(key)
                transpose = layout["uses"][item["use"]] == "transpose"
                dims = (layout["cols"], layout["rows"]) if transpose else (layout["rows"], layout["cols"])
                self.assertEqual((len(item["u"]), len(item["x"])), dims)
                self.assertTrue(np.isfinite(item["u"] + item["x"]).all())
        expected = {(sample, use) for sample, uses in bundle["expected"].items()
                    for use in uses if use not in bundle["masked"].get(sample, [])}
        self.assertEqual(observations, expected)
        late = bundle["shards"][-1]["factors"][0]
        self.assertEqual((late["sample"], late["use"]), ("s7", "touch"))
        self.assertIn(("s7", "pose"), observations)
        recipe = bundle["large_recipe"]
        self.assertGreater((recipe["rows"] * recipe["cols"]) ** 2, recipe["workspace_cells"])
