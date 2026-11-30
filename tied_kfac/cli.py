"""命令行演示:在小样上查看方向、步长、回代残差与跨块相关项,并
验证大批次配方在协商工作区内的流式求解能力。"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .archive import Archive, IdentityMismatch
from .factors import BatchView
from .layout import Layout
from .request import Request
from .step import StepOutcome, run_training_step
from .synthetic import synthetic_bundle


def _fmt_vec(v, limit=8) -> str:
    v = np.asarray(v, dtype=float).ravel()
    if v.size > limit:
        head = " ".join(f"{x:+.6f}" for x in v[:limit])
        return f"[{head} …]({v.size} 维)"
    return "[" + " ".join(f"{x:+.6f}" for x in v) + "]"


def _print_stats(outcome: StepOutcome) -> None:
    stats = outcome.stats
    print(f"  完整样本: {stats['complete']}")
    print(f"  缺口伴随: {stats['missing'] or '无'}")
    if stats["drops"]:
        for drop in stats["drops"]:
            print(f"  丢弃记录: ({drop.sample}, {drop.use}) — {drop.reason}")
    print(f"  参与归一的正权完整样本: {stats['participants']}")
    print(f"  权重和 Z = {stats['weight_sum']:.6f}")
    if stats["gbar"] is not None:
        print(f"  平均梯度 ḡ = {_fmt_vec(stats['gbar'])}")


def _print_outcome(outcome: StepOutcome) -> None:
    print(f"训练步状态: {outcome.status}" + (f" — {outcome.reason}" if outcome.reason else ""))
    for level in outcome.levels:
        line = f"  阻尼档 λ={level.damping:<6} {level.status}"
        if level.reason:
            line += f" — {level.reason}"
        print(line)
        for blk in level.blocks:
            print(
                f"    块 {blk.block_id}: 求解器 {blk.method}, 迭代 {blk.iterations}, "
                f"回代残差 {blk.residual:.3e}, 验收 {'通过' if blk.ok else '未过'}"
            )
        if level.step is not None:
            print(
                f"    -ḡᵀd={level.lin:.6f}  dᵀFd/2={level.quad:.6f}  "
                f"步长 a={level.step:.6f}  预测下降={level.decrease:.6f}  "
                f"二次代价={level.cost:.6f}"
            )
    if outcome.status == "delivered":
        print(f"交付方向 d = {_fmt_vec(outcome.direction)}")
        print(f"交付步长 a = {outcome.step:.6f},更新范数 ‖a·d‖₂ = {np.linalg.norm(outcome.update):.6f}")
        qr = outcome.quad_report
        print(
            f"全局 dᵀFd = {qr.total:.6f},其中块内(预条件可见){qr.diag_total:.6f},"
            f"跨块相关项 {qr.cross_total:.6f} —— 不进入预条件,但参与步长限制"
        )
        for pair, value in list(qr.cross_per_pair.items())[:8]:
            print(f"    跨块对 {pair}: {value:+.6f}")
        if len(qr.cross_per_pair) > 8:
            print(f"    … 共 {len(qr.cross_per_pair)} 对跨块相关项")
        for sample, value in list(qr.cross_per_sample.items())[:8]:
            print(f"    样本 {sample} 的跨块贡献: {value:+.6f}")
        if len(qr.cross_per_sample) > 8:
            print(f"    … 共 {len(qr.cross_per_sample)} 个样本")
    print(f"工作区峰值 {outcome.workspace_peak} / 预算 {outcome.workspace_budget} 单元")


def cmd_run(args) -> int:
    bundle = json.loads(args.exchange.read_text(encoding="utf-8"))
    layout = Layout.from_dict(bundle["layout"])
    request = Request.from_dict(bundle["request"])
    shard_ids = [shard["id"] for shard in bundle["shards"]]

    print(f"== 布局 {layout.layout_id}: {layout.rows}x{layout.cols},块 {layout.blocks}")
    replacement = bundle.get("replacement")
    if replacement is not None:
        repl = Layout.from_dict(replacement)
        print(f"   登记在册的替换布局 {repl.layout_id}(批准前不代表已有更新)")

    if len(shard_ids) > 1:
        print("\n== 阶段一:伴随尚未补齐(缺最后一个分片)")
        partial = BatchView.from_bundle(layout, bundle, shard_ids=tuple(shard_ids[:-1]))
        early = run_training_step(partial, request)
        _print_stats(early)
        _print_outcome(early)

    print("\n== 阶段二:补齐伴随后重新提交(只用本次完整样本与布局)")
    view = BatchView.from_bundle(layout, bundle)
    outcome = run_training_step(view, request, evaluate_all=args.all_levels)
    _print_stats(outcome)
    _print_outcome(outcome)

    if outcome.status == "delivered":
        print("\n== 交付档案与布局身份")
        archive = Archive()
        delivery = archive.record(outcome, view)
        update = archive.apply(delivery, layout.layout_id)
        print(f"  应用到 {layout.layout_id}: 通过,‖更新‖₂ = {np.linalg.norm(update):.6f}")
        if replacement is not None:
            try:
                archive.apply(delivery, repl.layout_id)
                print("  应用到替换布局: 未拒绝(异常)")
            except IdentityMismatch as exc:
                print(f"  应用到替换布局 {repl.layout_id}: 拒绝 — {exc}")
        print(f"  研究回查: 档案中 {len(archive.review())} 条交付记录可读")
    return 0


def cmd_capacity(args) -> int:
    bundle = json.loads(args.exchange.read_text(encoding="utf-8"))
    recipe = bundle["large_recipe"]
    big = synthetic_bundle(recipe)
    layout = Layout.from_dict(big["layout"])
    request = Request.from_dict(big["request"])
    n = layout.size
    print(
        f"== 大批次配方: {layout.rows}x{layout.cols} (n={n}),"
        f" {len(big['weights'])} 个样本, {len(layout.blocks)} 块"
    )
    print(f"   完整 Fisher 需 {n * n} 单元,协商工作区 {request.workspace_cells} 单元")
    view = BatchView.from_bundle(layout, big)
    outcome = run_training_step(view, request)
    _print_outcome(outcome)
    if outcome.workspace_peak > request.workspace_cells:
        print("工作区超预算(异常)")
        return 1
    print("流式求解在协商工作区内完成,未落成完整 Fisher")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tied_kfac", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    from pathlib import Path

    run_p = sub.add_parser("run", help="在交换包小样上执行训练步演示")
    run_p.add_argument("exchange", type=Path)
    run_p.add_argument(
        "--all-levels",
        action="store_true",
        help="研究模式:评估全部阻尼档(交付仍取首个可交付档)",
    )
    run_p.set_defaults(func=cmd_run)

    cap_p = sub.add_parser("capacity", help="按 large_recipe 验证工作区内的流式能力")
    cap_p.add_argument("exchange", type=Path)
    cap_p.set_defaults(func=cmd_capacity)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
