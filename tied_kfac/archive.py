"""交付档案:方向绑定布局身份,旧方向可回查、不可跨身份应用。

布局身份变化(例如交换包中的 replacement 布局被登记)后,旧布局下
批准的方向仍可用于研究回查,但 apply 到新的参数身份会被拒绝。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from .factors import BatchView
from .step import StepOutcome


class IdentityMismatch(RuntimeError):
    pass


@dataclass(frozen=True)
class Delivery:
    layout_id: str
    digest: str  # 样本与布局摘要,供审计对账
    damping: float
    direction: tuple[float, ...]
    step: float
    predicted_decrease: float
    quadratic_cost: float


class Archive:
    def __init__(self) -> None:
        self._records: list[Delivery] = []

    def record(self, outcome: StepOutcome, view: BatchView) -> Delivery:
        if outcome.status != "delivered":
            raise ValueError("只有已交付的训练步才能入档")
        digest = hashlib.sha256(
            json.dumps(
                {
                    "layout": outcome.layout_id,
                    "records": sorted(view.contributions),
                    "weights": view.weights,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]
        delivery = Delivery(
            layout_id=outcome.layout_id,
            digest=digest,
            damping=outcome.damping,
            direction=tuple(float(v) for v in outcome.direction),
            step=outcome.step,
            predicted_decrease=outcome.decrease,
            quadratic_cost=outcome.cost,
        )
        self._records.append(delivery)
        return delivery

    def review(self, layout_id: str | None = None) -> list[Delivery]:
        """研究回查:不限布局身份。"""
        return [
            r for r in self._records if layout_id is None or r.layout_id == layout_id
        ]

    def apply(self, delivery: Delivery, layout_id: str) -> np.ndarray:
        """把交付的方向应用到指定参数身份;身份不符即拒绝。"""
        if delivery.layout_id != layout_id:
            raise IdentityMismatch(
                f"方向绑定布局 {delivery.layout_id!r},"
                f"不能应用到参数身份 {layout_id!r}"
            )
        return delivery.step * np.asarray(delivery.direction)
