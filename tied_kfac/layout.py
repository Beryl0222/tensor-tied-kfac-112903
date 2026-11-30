"""物理参数布局:行列形状、逻辑用途与给定的预条件分块。

物理编号按矩阵行优先从零计数。`blocks` 是对全部物理编号的完整互斥
分块,块内顺序有意义(块算子按此顺序取向量子块)。
"""

from __future__ import annotations

from dataclasses import dataclass

DIRECT = "direct"
TRANSPOSE = "transpose"
_KINDS = (DIRECT, TRANSPOSE)


@dataclass(frozen=True)
class Layout:
    layout_id: str
    rows: int
    cols: int
    uses: dict[str, str]
    blocks: tuple[tuple[int, ...], ...]

    @classmethod
    def from_dict(cls, data: dict) -> "Layout":
        try:
            layout_id = str(data["id"])
            rows = int(data["rows"])
            cols = int(data["cols"])
            uses = {str(k): str(v) for k, v in data["uses"].items()}
            blocks = tuple(tuple(int(i) for i in blk) for blk in data["blocks"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"布局字段无法解析: {exc}") from exc
        if rows <= 0 or cols <= 0:
            raise ValueError("布局行列必须为正")
        for name, kind in uses.items():
            if kind not in _KINDS:
                raise ValueError(f"用途 {name!r} 的类型 {kind!r} 未知")
        n = rows * cols
        flat = sorted(i for blk in blocks for i in blk)
        if flat != list(range(n)):
            raise ValueError("blocks 必须是对 0..n-1 的完整互斥分块")
        if any(len(blk) == 0 for blk in blocks):
            raise ValueError("不允许空块")
        return cls(layout_id, rows, cols, uses, blocks)

    @property
    def size(self) -> int:
        """物理参数个数 n = rows * cols。"""
        return self.rows * self.cols

    def use_dims(self, use: str) -> tuple[int, int]:
        """该用途一条记录应有的 (len(u), len(x))。

        direct:    局部权重即物理权重 (rows x cols),u 为输出行维、x 为输入列维。
        transpose: 局部权重是物理权重的转置 (cols x rows),u 为列维、x 为行维。
        """
        kind = self.uses[use]
        if kind == DIRECT:
            return (self.rows, self.cols)
        return (self.cols, self.rows)
