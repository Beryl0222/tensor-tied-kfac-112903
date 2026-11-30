"""流式曲率统计:平均梯度、块算子缓存与全局二次型。

样本因子允许分批重读:每个阶段只驻留 O(n) 的样本梯度缓冲,逐样本
重新装配,不在内存中落成完整的 n x n Fisher。块缓存 G(样本 x 块)
是矩阵自由算子 F_bb v = Gᵀ(W(Gv))/Z 的载体;小块也可落成稠密矩阵。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .factors import BatchView
from .gradients import accumulate_sample_gradient
from .layout import Layout
from .workspace import Workspace


class Curvature:
    """正权完整样本上的流式充分统计。"""

    def __init__(self, layout: Layout, view: BatchView, ws: Workspace) -> None:
        self.layout = layout
        self.view = view
        self.samples = view.participants()
        n = layout.size
        s = len(self.samples)
        # 持久缓冲:平均梯度、样本权重与样本索引(索引也计入工作区)。
        self.gbar = ws.vector(n, "平均梯度")
        self.wvec = ws.vector(s, "样本权重")
        ws.alloc(s, "样本索引")
        self.z = 0.0
        for i, sample in enumerate(self.samples):
            self.wvec[i] = view.weights[sample]
            self.z += view.weights[sample]
        if self.z > 0.0:
            with ws.scope():
                buf = ws.vector(n, "样本梯度缓冲")
                for i, sample in enumerate(self.samples):
                    self._assemble(sample, buf)
                    self.gbar += self.wvec[i] * buf
            self.gbar /= self.z

    # ------------------------------------------------------------------
    def _assemble(self, sample: str, buf: np.ndarray) -> None:
        buf[:] = 0.0
        accumulate_sample_gradient(
            self.layout, self.view.contributions_of(sample), buf
        )

    def block_cache(self, block: tuple[int, ...], ws: Workspace) -> "BlockCache":
        """流式重读样本,装配该块的逐样本块梯度缓存(在调用方作用域内)。"""
        idx = np.asarray(block, dtype=np.intp)
        g = ws.matrix(len(self.samples), len(block), "块梯度缓存")
        scratch = ws.vector(len(self.samples), "回代缓冲")
        with ws.scope():
            buf = ws.vector(self.layout.size, "样本梯度缓冲")
            for i, sample in enumerate(self.samples):
                self._assemble(sample, buf)
                g[i, :] = buf[idx]
        return BlockCache(g, self.wvec, self.z, scratch)

    # ------------------------------------------------------------------
    def quad(self, d: np.ndarray, ws: Workspace) -> "QuadReport":
        """全局未加阻尼二次型及其分解。

        total = dᵀFd(流式累加 w_s (g_s·d)² / Z);
        diag 为落在块内(预条件可见)的部分, cross 为跨块相关项——它们
        不进入块预条件,但参与最终的信赖上限。逐样本 cross 同样给出。
        """
        blocks = self.layout.blocks
        n_blocks = len(blocks)
        total = 0.0
        diag = np.zeros(n_blocks)
        cross_pair = np.zeros((n_blocks, n_blocks))
        cross_sample: dict[str, float] = {}
        with ws.scope():
            buf = ws.vector(self.layout.size, "样本梯度缓冲")
            v = ws.vector(n_blocks, "块内投影")
            for i, sample in enumerate(self.samples):
                self._assemble(sample, buf)
                w = self.wvec[i]
                t = float(buf @ d)
                total += w * t * t
                in_block = 0.0
                for bi, block in enumerate(blocks):
                    v[bi] = buf[np.asarray(block, dtype=np.intp)] @ d[list(block)]
                for bi in range(n_blocks):
                    diag[bi] += w * v[bi] * v[bi]
                    in_block += v[bi] * v[bi]
                    for bj in range(bi + 1, n_blocks):
                        cross_pair[bi, bj] += w * v[bi] * v[bj]
                cross_sample[sample] = w * (t * t - in_block) / self.z
        diag /= self.z
        cross_pair /= self.z
        total /= self.z
        return QuadReport(
            total=total,
            lin=float(-self.gbar @ d),
            diag_per_block={bi: float(diag[bi]) for bi in range(n_blocks)},
            cross_per_pair={
                (bi, bj): 2.0 * float(cross_pair[bi, bj])
                for bi in range(n_blocks)
                for bj in range(bi + 1, n_blocks)
            },
            cross_per_sample=cross_sample,
        )


class BlockCache:
    """单个块的矩阵自由 Fisher 算子:F_bb v = Gᵀ(W(Gv)) / Z。"""

    def __init__(
        self, g: np.ndarray, wvec: np.ndarray, z: float, scratch: np.ndarray
    ) -> None:
        self.g = g
        self.wvec = wvec
        self.z = z
        self.scratch = scratch

    @property
    def size(self) -> int:
        return self.g.shape[1]

    def apply(self, v: np.ndarray, out: np.ndarray) -> np.ndarray:
        np.dot(self.g, v, out=self.scratch)
        self.scratch *= self.wvec
        np.dot(self.g.T, self.scratch, out=out)
        out /= self.z
        return out

    def dense(self, out: np.ndarray) -> np.ndarray:
        """落成稠密 F_bb(仅当块足够小、工作区允许时由调用方选择)。"""
        gw = self.g * self.wvec[:, None]
        np.dot(self.g.T, gw, out=out)
        out /= self.z
        return out


@dataclass
class QuadReport:
    total: float  # dᵀ F d,未加阻尼的全局 F
    lin: float  # -ḡᵀ d
    diag_per_block: dict[int, float] = field(default_factory=dict)
    cross_per_pair: dict[tuple[int, int], float] = field(default_factory=dict)
    cross_per_sample: dict[str, float] = field(default_factory=dict)

    @property
    def diag_total(self) -> float:
        return sum(self.diag_per_block.values())

    @property
    def cross_total(self) -> float:
        return sum(self.cross_per_pair.values())
