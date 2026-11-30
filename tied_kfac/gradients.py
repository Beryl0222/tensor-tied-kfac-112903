"""把一条用途记录解释成物理参数上的梯度,并合并成逐样本梯度。

局部梯度是外积 u xᵀ:direct 用途的局部权重就是物理权重,故物理梯度
即 u xᵀ;transpose 用途的局部权重是物理权重的转置,故物理梯度为
(u xᵀ)ᵀ = x uᵀ。物理编号行优先:W[r, c] 对应 r * cols + c。

同一样本来自不同用途的贡献先合成该样本的一份梯度,再进入平均梯度与
经验 Fisher;绝不把每个头各自求好的方向按别名相加。
"""

from __future__ import annotations

import numpy as np

from .factors import Contribution
from .layout import DIRECT, Layout


def contribution_gradient(layout: Layout, contrib: Contribution) -> np.ndarray:
    """单条用途记录在物理参数上的梯度向量(长度 n,行优先)。"""
    u = np.asarray(contrib.u, dtype=np.float64)
    x = np.asarray(contrib.x, dtype=np.float64)
    if layout.uses[contrib.use] == DIRECT:
        # g[r, c] = u[r] * x[c]
        return np.outer(u, x).reshape(-1)
    # g[r, c] = x[r] * u[c]
    return np.outer(x, u).reshape(-1)


def accumulate_sample_gradient(
    layout: Layout, contribs: list[Contribution], out: np.ndarray
) -> np.ndarray:
    """把同样本各用途的贡献累加进 out(调用方负责先清零)。"""
    for contrib in contribs:
        out += contribution_gradient(layout, contrib)
    return out
