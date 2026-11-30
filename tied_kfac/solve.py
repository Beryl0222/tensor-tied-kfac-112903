"""块内加阻尼 Fisher 逆作用:稠密或矩阵自由迭代求解,统一回代验收。

基准方向是负平均梯度:解 (F_bb + λI) x = -ḡ_b。残差限额为二范数
绝对误差;零阻尼且算子奇异时,交付任何通过回代的最小范数解(稠密
路径取 lstsq 的最小范数解,迭代路径从零出发的共轭梯度在相容半正定
系统上收敛到最小范数解)。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .curvature import BlockCache
from .workspace import Workspace


@dataclass
class BlockSolve:
    block_id: int
    x: np.ndarray
    residual: float
    iterations: int
    method: str
    ok: bool


def solve_block(
    block_id: int,
    cache: BlockCache,
    damping: float,
    rhs: np.ndarray,
    tol: float,
    ws: Workspace,
    preference: str = "auto",
) -> BlockSolve:
    """解 (F_bb + λI) x = rhs,并验证回代残差 ‖(F_bb+λI)x − rhs‖₂。"""
    size = cache.size
    use_dense = preference == "dense" or (
        preference == "auto" and ws.fits(size * size)
    )
    if use_dense:
        x, iterations, method = _dense_solve(cache, damping, rhs, ws)
    else:
        x, iterations, method = _cg_solve(cache, damping, rhs, tol, ws)
    residual = _residual(cache, damping, rhs, x, ws)
    return BlockSolve(block_id, x, residual, iterations, method, residual <= tol)


def _dense_solve(cache, damping, rhs, ws):
    size = cache.size
    a = ws.matrix(size, size, "稠密块算子")
    cache.dense(a)
    a[np.diag_indices_from(a)] += damping
    x = ws.vector(size, "块解")
    if damping > 0.0:
        x[:] = np.linalg.solve(a, rhs)
    else:
        # 零阻尼允许奇异:lstsq 给出通过回代的最小范数解。
        x[:] = np.linalg.lstsq(a, rhs, rcond=None)[0]
    return x, 1, "dense"


def _cg_solve(cache, damping, rhs, tol, ws):
    size = cache.size
    x = ws.vector(size, "cg-x")
    r = ws.vector(size, "cg-r")
    p = ws.vector(size, "cg-p")
    ap = ws.vector(size, "cg-ap")
    tmp = ws.vector(size, "cg-tmp")
    r[:] = rhs
    p[:] = rhs
    rs = float(r @ r)
    iterations = 0
    if rs ** 0.5 > tol:
        for iterations in range(1, size + 17):
            cache.apply(p, out=ap)
            if damping > 0.0:
                ap += damping * p
            pap = float(p @ ap)
            if pap <= 0.0:
                # 奇异方向:若当前残差已达标则按最小范数解交付,否则放弃。
                break
            alpha = rs / pap
            np.multiply(p, alpha, out=tmp)
            x += tmp
            np.multiply(ap, alpha, out=tmp)
            r -= tmp
            rs_new = float(r @ r)
            if rs_new ** 0.5 <= tol:
                break
            p *= rs_new / rs
            p += r
            rs = rs_new
    return x, iterations, "cg"


def _residual(cache, damping, rhs, x, ws) -> float:
    with ws.scope():
        back = ws.vector(cache.size, "回代残差")
        cache.apply(x, out=back)
        if damping > 0.0:
            back += damping * x
        back -= rhs
        return float(np.linalg.norm(back))
