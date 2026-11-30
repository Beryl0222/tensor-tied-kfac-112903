"""分批送达的逐样本乘积因子,以及一批数据在封存布局下的逻辑视图。

校验规则(见《交换格式.md》):
- 一份用途记录只能出现一次,重复即视为交换包违约;
- 越界用途(布局未知或该样本未登记)、维度不符、非有限数值、已屏蔽
  用途的记录都不得算入样本,记入 drops 供查询;
- expected 中登记且未屏蔽、却没有有效记录的用途,构成样本的缺口;
  正权样本存在缺口时训练步不得交付更新。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .layout import Layout


@dataclass(frozen=True)
class Contribution:
    sample: str
    use: str
    u: tuple[float, ...]
    x: tuple[float, ...]


@dataclass(frozen=True)
class Drop:
    sample: str
    use: str
    reason: str


class BatchView:
    """一批封存样本在给定布局下的逻辑视图(只读)。"""

    def __init__(
        self,
        layout: Layout,
        weights: dict[str, float],
        expected: dict[str, tuple[str, ...]],
        masked: dict[str, tuple[str, ...]],
        contributions: dict[tuple[str, str], Contribution],
        drops: tuple[Drop, ...],
    ) -> None:
        self.layout = layout
        self.weights = dict(weights)
        self.expected = {s: tuple(u) for s, u in expected.items()}
        self.masked = {s: tuple(u) for s, u in masked.items()}
        self.contributions = dict(contributions)
        self.drops = tuple(drops)

    # ------------------------------------------------------------------
    @classmethod
    def from_bundle(
        cls,
        layout: Layout,
        bundle: dict,
        shard_ids: tuple[str, ...] | None = None,
    ) -> "BatchView":
        """从交换包(或其分片子集)构建逻辑视图。

        shard_ids 给定时只读取这些分片,用于模拟伴随尚未补齐的批次;
        重新提交时传入完整的分片集合即可,视图只反映本次提交的数据。
        """
        weights: dict[str, float] = {}
        for sample, w in bundle.get("weights", {}).items():
            w = float(w)
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"样本 {sample!r} 的权重必须是非负有限数")
            weights[str(sample)] = w
        expected = {
            str(s): tuple(str(u) for u in uses)
            for s, uses in bundle.get("expected", {}).items()
        }
        masked = {
            str(s): tuple(str(u) for u in uses)
            for s, uses in bundle.get("masked", {}).items()
        }

        wanted = None if shard_ids is None else set(shard_ids)
        contributions: dict[tuple[str, str], Contribution] = {}
        drops: list[Drop] = []
        for shard in bundle.get("shards", []):
            if wanted is not None and shard.get("id") not in wanted:
                continue
            for item in shard.get("factors", []):
                sample = str(item.get("sample"))
                use = str(item.get("use"))
                key = (sample, use)
                if key in contributions or any(
                    d.sample == sample and d.use == use for d in drops
                ):
                    raise ValueError(f"用途记录重复出现: {key}")
                try:
                    u = tuple(float(v) for v in item["u"])
                    x = tuple(float(v) for v in item["x"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"用途记录 {key} 无法解析: {exc}") from exc

                reason = cls._validate(layout, weights, expected, masked, sample, use, u, x)
                if reason is not None:
                    drops.append(Drop(sample, use, reason))
                    continue
                contributions[key] = Contribution(sample, use, u, x)
        return cls(layout, weights, expected, masked, contributions, tuple(drops))

    @staticmethod
    def _validate(layout, weights, expected, masked, sample, use, u, x) -> str | None:
        if sample not in weights:
            return "样本不在封存布局中"
        if use not in layout.uses:
            return "越界用途(布局未知)"
        if use not in expected.get(sample, ()):
            return "该样本未登记的用途"
        if use in masked.get(sample, ()):
            return "已屏蔽用途,明确没有贡献"
        dims = layout.use_dims(use)
        if (len(u), len(x)) != dims:
            return f"维度不符: 期望 (len(u), len(x)) = {dims}"
        if not (all(math.isfinite(v) for v in u) and all(math.isfinite(v) for v in x)):
            return "含非有限数值"
        return None

    # ------------------------------------------------------------------
    def missing_uses(self) -> dict[str, tuple[str, ...]]:
        """每个封存样本仍缺的用途:已登记、未屏蔽、但没有有效记录。"""
        missing: dict[str, tuple[str, ...]] = {}
        for sample in self.weights:
            masked = set(self.masked.get(sample, ()))
            gap = tuple(
                use
                for use in self.expected.get(sample, ())
                if use not in masked and (sample, use) not in self.contributions
            )
            if gap:
                missing[sample] = gap
        return missing

    def complete_samples(self) -> list[str]:
        missing = self.missing_uses()
        return sorted(s for s in self.weights if s not in missing)

    def participants(self) -> list[str]:
        """参加统计归一与曲率的样本:完整且权重为正(按字典序确定顺序)。"""
        return [s for s in self.complete_samples() if self.weights[s] > 0.0]

    def contributions_of(self, sample: str) -> list[Contribution]:
        return [
            c for (s, _), c in self.contributions.items() if s == sample
        ]
