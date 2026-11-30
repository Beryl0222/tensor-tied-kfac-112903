"""协商工作区的记账器。

以活动额外的二进制 64 位单元计:活动向量、索引和回代缓冲都计入;
输入分片本身、封存布局以及已交付方向不重复计。各阶段在 scope 内
申请缓冲,退出即释放,峰值随时可查;申请超预算即抛 WorkspaceExceeded,
训练步据此拒绝该档或该步。
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np


class WorkspaceExceeded(RuntimeError):
    pass


class Workspace:
    def __init__(self, budget_cells: int) -> None:
        self.budget = int(budget_cells)
        self.active = 0
        self.peak = 0

    @contextmanager
    def scope(self):
        """进入时记录水位,退出时回落(无论是否异常)。"""
        saved = self.active
        try:
            yield self
        finally:
            self.active = saved

    def fits(self, cells: int) -> bool:
        return self.active + int(cells) <= self.budget

    def alloc(self, cells: int, label: str) -> None:
        cells = int(cells)
        if cells <= 0:
            return
        if self.active + cells > self.budget:
            raise WorkspaceExceeded(
                f"工作区超限: 申请 {cells} 单元({label}), "
                f"活动 {self.active}, 预算 {self.budget}"
            )
        self.active += cells
        if self.active > self.peak:
            self.peak = self.active

    def vector(self, size: int, label: str) -> np.ndarray:
        self.alloc(size, label)
        return np.zeros(int(size), dtype=np.float64)

    def matrix(self, rows: int, cols: int, label: str) -> np.ndarray:
        self.alloc(rows * cols, label)
        return np.zeros((int(rows), int(cols)), dtype=np.float64)
