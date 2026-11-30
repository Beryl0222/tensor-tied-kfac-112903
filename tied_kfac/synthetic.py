"""按 large_recipe 确定性合成一批投影训练数据。

仅用于验证项目能力:同样的接口、同样的二次模型约定下,下一批数据
可以重新构建训练步并批准更新,且流式实现不把 n x n 的 Fisher 装进
协商工作区。合成数据不是真实训练信号。
"""

from __future__ import annotations

import numpy as np


def synthetic_bundle(recipe: dict) -> dict:
    rng = np.random.default_rng(int(recipe["seed"]))
    rows = int(recipe["rows"])
    cols = int(recipe["cols"])
    n_samples = int(recipe["samples"])
    block_cells = int(recipe["physical_block_cells"])
    n = rows * cols

    blocks = [list(range(start, min(start + block_cells, n))) for start in range(0, n, block_cells)]
    uses = {"pose": "direct", "touch": "transpose"}
    samples = [f"g{i:03d}" for i in range(n_samples)]
    weights = {s: 0.5 + 0.25 * (i % 7) for i, s in enumerate(samples)}
    expected = {s: ["pose", "touch"] for s in samples}

    factors = []
    for s in samples:
        factors.append(
            {
                "sample": s,
                "use": "pose",
                "u": rng.standard_normal(rows).tolist(),
                "x": rng.standard_normal(cols).tolist(),
            }
        )
        factors.append(
            {
                "sample": s,
                "use": "touch",
                "u": rng.standard_normal(cols).tolist(),
                "x": rng.standard_normal(rows).tolist(),
            }
        )
    # 乱序切成三个分片,模拟分批送达。
    order = rng.permutation(len(factors))
    shards = [{"id": f"shard-{k}", "factors": []} for k in range(3)]
    for rank, pos in enumerate(order):
        shards[rank % 3]["factors"].append(factors[int(pos)])

    return {
        "layout": {
            "id": "w-large",
            "rows": rows,
            "cols": cols,
            "uses": uses,
            "blocks": blocks,
        },
        "weights": weights,
        "expected": expected,
        "masked": {},
        "shards": shards,
        "request": {
            "damping": [0.0, 0.01, 0.2],
            "residual_tol": 1e-9,
            "max_step": 1.0,
            "trust_cap": 0.04,
            "min_decrease": 0.001,
            "workspace_cells": int(recipe["workspace_cells"]),
        },
    }
