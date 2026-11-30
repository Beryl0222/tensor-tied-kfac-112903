"""训练步:按阻尼档尝试受限更新,交付首个可交付的档并保留决策日志。

流程(约定见《交换格式.md》):
1. 正权样本若有未声明缺席的缺口伴随,只给完整样本统计,不交付更新;
2. 逐块应用加阻尼 Fisher 逆作用,基准方向为负平均梯度,块残差超限
   或工作区超预算的档不可交付;
3. 用未加阻尼的全局 F 计算二次代价与预测下降,在信赖上限与最大步长
   内取预测下降最大的步长,达不到最低下降则该档不可交付;
4. 按给定顺序交付首个可交付的档;其余已尝试档的拒绝原因可查询。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .curvature import Curvature, QuadReport
from .factors import BatchView
from .request import Request
from .solve import BlockSolve, solve_block
from .workspace import Workspace, WorkspaceExceeded

DELIVERED = "delivered"
DELIVERABLE = "deliverable"  # 可交付但未首选(仅研究模式出现)
REJECTED = "rejected"
NOT_ATTEMPTED = "not_attempted"


@dataclass
class LevelReport:
    damping: float
    status: str
    reason: str | None = None
    blocks: list[BlockSolve] = field(default_factory=list)
    lin: float | None = None
    quad: float | None = None  # dᵀFd/2
    step: float | None = None
    decrease: float | None = None
    cost: float | None = None


@dataclass
class StepOutcome:
    layout_id: str
    status: str  # "delivered" | "refused"
    reason: str | None
    levels: list[LevelReport]
    stats: dict
    direction: np.ndarray | None = None  # 交付方向 d(未乘步长)
    step: float | None = None  # 交付步长 a
    damping: float | None = None
    decrease: float | None = None
    cost: float | None = None
    quad_report: QuadReport | None = None
    workspace_peak: int = 0
    workspace_budget: int = 0

    @property
    def update(self) -> np.ndarray | None:
        if self.direction is None or self.step is None:
            return None
        return self.step * self.direction


def run_training_step(
    view: BatchView, request: Request, evaluate_all: bool = False
) -> StepOutcome:
    """对一批逻辑视图执行训练步。evaluate_all=True 时评估全部档位
    (研究用途;交付仍取首个可交付档)。"""
    layout = view.layout
    ws = Workspace(request.workspace_cells)
    stats = {
        "samples": sorted(view.weights),
        "complete": view.complete_samples(),
        "missing": view.missing_uses(),
        "drops": list(view.drops),
        "participants": [],
        "weight_sum": 0.0,
        "gbar": None,
    }
    levels = [LevelReport(damping=d, status=NOT_ATTEMPTED) for d in request.damping]

    def refuse(reason: str) -> StepOutcome:
        return StepOutcome(
            layout_id=layout.layout_id,
            status="refused",
            reason=reason,
            levels=levels,
            stats=stats,
            workspace_peak=ws.peak,
            workspace_budget=ws.budget,
        )

    try:
        curvature = Curvature(layout, view, ws)
    except WorkspaceExceeded as exc:
        return refuse(f"工作区不足以建立统计: {exc}")
    stats["participants"] = list(curvature.samples)
    stats["weight_sum"] = curvature.z
    stats["gbar"] = curvature.gbar.copy()

    # 正权样本缺未声明缺席的伴随:统计可看,更新不交付。
    blocking = {
        s: uses for s, uses in stats["missing"].items() if view.weights[s] > 0.0
    }
    if blocking:
        return refuse(f"样本伴随不完整,训练步不得用于更新: {blocking}")
    if not curvature.samples:
        return refuse("无完整正权样本")

    delivered: LevelReport | None = None
    delivered_direction: np.ndarray | None = None
    delivered_quad: QuadReport | None = None

    for level in levels:
        ok, candidate, quad_report = _attempt_level(
            layout, curvature, level, request, ws
        )
        if not ok:
            continue
        if delivered is None:
            delivered = level
            delivered_direction = candidate
            delivered_quad = quad_report
            level.status = DELIVERED
            if not evaluate_all:
                break
        else:
            level.status = DELIVERABLE
            level.reason = "可交付,但首个可交付档已优先"

    if delivered is None:
        return refuse("没有可交付的阻尼档")
    return StepOutcome(
        layout_id=layout.layout_id,
        status=DELIVERED,
        reason=None,
        levels=levels,
        stats=stats,
        direction=delivered_direction,
        step=delivered.step,
        damping=delivered.damping,
        decrease=delivered.decrease,
        cost=delivered.cost,
        quad_report=delivered_quad,
        workspace_peak=ws.peak,
        workspace_budget=ws.budget,
    )


def _attempt_level(
    layout, curvature, level, request, ws
) -> tuple[bool, np.ndarray | None, QuadReport | None]:
    level.status = REJECTED
    direction = np.zeros(layout.size)  # 交付方向不计入工作区
    try:
        for block_id, block in enumerate(layout.blocks):
            with ws.scope():  # 每块的缓存与求解缓冲随块释放
                cache = curvature.block_cache(block, ws)
                rhs = ws.vector(len(block), "块右端")
                rhs[:] = -curvature.gbar[np.asarray(block, dtype=np.intp)]
                result = solve_block(
                    block_id,
                    cache,
                    level.damping,
                    rhs,
                    request.residual_tol,
                    ws,
                    request.solver,
                )
            level.blocks.append(result)
            if not result.ok:
                level.reason = (
                    f"块 {block_id} 回代残差 {result.residual:.3e} "
                    f"超过限额 {request.residual_tol:.1e}"
                )
                return False, None, None
            direction[list(block)] = result.x
        quad_report = curvature.quad(direction, ws)
    except WorkspaceExceeded as exc:
        level.reason = f"工作区超限: {exc}"
        return False, direction, None

    lin = quad_report.lin
    quad = quad_report.total / 2.0
    level.lin = lin
    level.quad = quad
    if lin <= 0.0:
        level.reason = f"无正下降方向: -ḡᵀd = {lin:.6e}"
        return False, direction, None

    # 预测下降 Δ(a) = a·lin − a²·quad 在 [0, lin/(2·quad)] 上递增,
    # 信赖上限 a²·quad ≤ trust_cap 与最大步长共同截断。
    if quad > 0.0:
        a_cap = math.sqrt(request.trust_cap / quad)
        a_peak = lin / (2.0 * quad)
    else:  # 方向在 F 的零空间:代价恒零,下降线性
        a_cap = math.inf
        a_peak = math.inf
    step = min(a_peak, a_cap, request.max_step)
    decrease = step * lin - step * step * quad
    cost = step * step * quad
    level.step = step
    level.decrease = decrease
    level.cost = cost
    if decrease <= 0.0 or decrease < request.min_decrease:
        level.reason = (
            f"预测下降 {decrease:.6e} 未达到最低下降 {request.min_decrease:.6e}"
        )
        return False, direction, None
    return True, direction, quad_report
