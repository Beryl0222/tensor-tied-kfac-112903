"""训练步请求:阻尼档、残差限额、步长与信赖上限、工作区预算。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    damping: tuple[float, ...]
    residual_tol: float
    max_step: float
    trust_cap: float
    min_decrease: float
    workspace_cells: int
    # 块内求解偏好: "auto" 按工作区选择稠密或迭代, "dense"/"cg" 强制。
    solver: str = "auto"

    @classmethod
    def from_dict(cls, data: dict, solver: str = "auto") -> "Request":
        damping = tuple(float(d) for d in data["damping"])
        if not damping:
            raise ValueError("至少需要一个阻尼档")
        if any(d < 0.0 for d in damping):
            raise ValueError("阻尼必须非负")
        req = cls(
            damping=damping,
            residual_tol=float(data["residual_tol"]),
            max_step=float(data["max_step"]),
            trust_cap=float(data["trust_cap"]),
            min_decrease=float(data["min_decrease"]),
            workspace_cells=int(data["workspace_cells"]),
            solver=solver,
        )
        if req.residual_tol <= 0.0:
            raise ValueError("残差限额必须为正")
        if req.max_step <= 0.0:
            raise ValueError("最大步长必须为正")
        if req.trust_cap < 0.0:
            raise ValueError("信赖上限必须非负")
        if req.min_decrease < 0.0:
            raise ValueError("最低下降必须非负")
        if req.solver not in ("auto", "dense", "cg"):
            raise ValueError(f"未知求解偏好 {req.solver!r}")
        return req
