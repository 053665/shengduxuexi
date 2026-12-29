"""数据集划分：按近似重复组做分层 6:2:2 划分。

关键约束
--------
同一原始图像及其增强副本不得跨集合出现。本项目只在训练时做在线增强，
不生成任何落盘的增强图片；同时把 pHash 聚类得到的近似重复组整组分配到
同一个集合，从而避免同一画面的不同帧分处训练集与测试集。
"""
from __future__ import annotations

import random
from collections import defaultdict

import pandas as pd

from .clean import ImageRecord


def group_stratified_split(
    records: list[ImageRecord],
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 42,
) -> pd.DataFrame:
    """按类别分层、按重复组整体分配的划分。

    每个类别内：把该类的重复组按组内图像数从大到小排序，
    依次把每个组分配给当前「相对目标数量亏空最大」的集合，
    使各集合的图像总数尽量接近 6:2:2。
    """
    split_names = ("train", "val", "test")
    rng = random.Random(seed)

    rows: list[dict] = []
    by_class: dict[str, dict[int, list[ImageRecord]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        if rec.status == "ok":
            by_class[rec.class_name][rec.group_id].append(rec)

    for class_name in sorted(by_class):
        groups = list(by_class[class_name].values())
        rng.shuffle(groups)
        groups.sort(key=len, reverse=True)          # 大组优先分配，减少比例偏差

        total = sum(len(g) for g in groups)
        target = {name: ratio * total for name, ratio in zip(split_names, ratios)}
        assigned = {name: 0 for name in split_names}
        assignment: dict[int, list[ImageRecord]] = defaultdict(list)

        for group in groups:
            size = len(group)
            # 选择「分配后与目标的亏空最小」的集合
            best = min(
                split_names,
                key=lambda name: (abs(assigned[name] + size - target[name]) - abs(assigned[name] - target[name]),
                                  rng.random() * 1e-6),
            )
            assignment[best].extend(group)
            assigned[best] += size

        for split in split_names:
            for rec in assignment[split]:
                rows.append({
                    "path": rec.path,
                    "class_name": class_name,
                    "group_id": rec.group_id,
                    "width": rec.width,
                    "height": rec.height,
                    "split": split,
                })

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("划分结果为空，请检查清洗步骤是否过滤掉了全部图像")
    return frame


def split_summary(frame: pd.DataFrame) -> dict:
    """统计各集合的样本数与各类别分布。"""
    pivot = pd.crosstab(frame["class_name"], frame["split"])
    for name in ("train", "val", "test"):
        if name not in pivot.columns:
            pivot[name] = 0
    pivot = pivot[["train", "val", "test"]]
    return {
        "total": int(len(frame)),
        "per_split": {k: int(v) for k, v in frame["split"].value_counts().items()},
        "per_class": pivot.to_dict(orient="index"),
        "ratios": {k: round(v / len(frame), 4) for k, v in frame["split"].value_counts().items()},
    }
