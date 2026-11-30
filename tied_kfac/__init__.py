"""姿态/接触共享投影的受限曲率更新算子。

按《交换格式.md》的约定,把分批送达的逐样本乘积因子汇成一次可解释的
受限更新:逐样本合并多用途梯度、块内加阻尼 Fisher 逆作用、全局二次型
限制步长、按档交付并保留决策日志。
"""

from .layout import Layout
from .factors import BatchView, Contribution, Drop
from .request import Request
from .step import StepOutcome, run_training_step
from .archive import Archive, Delivery, IdentityMismatch

__all__ = [
    "Layout",
    "BatchView",
    "Contribution",
    "Drop",
    "Request",
    "StepOutcome",
    "run_training_step",
    "Archive",
    "Delivery",
    "IdentityMismatch",
]
