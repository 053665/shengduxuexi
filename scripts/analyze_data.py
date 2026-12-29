"""数据分析模块：类别分布、图像尺寸分布与典型样本示例图。

用法::

    python scripts/analyze_data.py --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitcls.common import get_logger, save_json
from fruitcls.config import load_config
from fruitcls.plotting import save_figure, setup_matplotlib, short_name

import matplotlib.pyplot as plt


def plot_class_distribution(frame: pd.DataFrame, class_names: list[str], out: Path) -> None:
    """类别样本分布图：左图为按集合堆叠的分布，右图为各类别总数排序。"""
    setup_matplotlib()
    pivot = pd.crosstab(frame["class_name"], frame["split"]).reindex(class_names).fillna(0)
    for name in ("train", "val", "test"):
        if name not in pivot.columns:
            pivot[name] = 0

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.55, 1]})
    x = np.arange(len(class_names))
    bottom = np.zeros(len(class_names))
    colors = {"train": "#4C78A8", "val": "#F58518", "test": "#54A24B"}
    labels = {"train": "训练集", "val": "验证集", "test": "测试集"}
    for split in ("train", "val", "test"):
        values = pivot[split].to_numpy(dtype=float)
        axes[0].bar(x, values, bottom=bottom, color=colors[split], label=labels[split], width=0.72)
        bottom += values
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([short_name(c) for c in class_names], rotation=45, ha="right", fontsize=8)
    axes[0].set_xlabel("水果类别")
    axes[0].set_ylabel("图像数量（张）")
    axes[0].set_title("(a) 各集合类别样本分布（6:2:2 划分后）")
    axes[0].legend(title="数据集合", loc="upper right")
    for xi, total in zip(x, bottom):
        axes[0].text(xi, total + 2, f"{int(total)}", ha="center", fontsize=7)

    totals = pivot[["train", "val", "test"]].sum(axis=1).sort_values(ascending=False)
    axes[1].barh([short_name(c).replace("\n", " ") for c in totals.index][::-1],
                 totals.to_numpy()[::-1], color="#72B7B2", height=0.65)
    mean_total = totals.mean()
    axes[1].axvline(mean_total, color="#E45756", linestyle="--", linewidth=1.4,
                    label=f"类别平均样本数 = {mean_total:.1f}")
    axes[1].set_xlabel("图像总数（张）")
    axes[1].set_ylabel("水果类别")
    axes[1].set_title("(b) 各类别总样本量（降序）")
    axes[1].legend(loc="lower right")
    for yi, value in enumerate(totals.to_numpy()[::-1]):
        axes[1].text(value + 1, yi, f"{int(value)}", va="center", fontsize=7)

    fig.suptitle("图 1  水果数据集类别分布统计", fontsize=13)
    fig.tight_layout()
    save_figure(fig, out)


def plot_size_distribution(frame: pd.DataFrame, out: Path) -> None:
    """图像尺寸分布图：宽高散点 + 短边直方图。"""
    setup_matplotlib()
    widths = frame["width"].to_numpy()
    heights = frame["height"].to_numpy()
    short_sides = np.minimum(widths, heights)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    axes[0].scatter(widths, heights, s=14, alpha=0.55, c="#4C78A8", edgecolors="none")
    limit = max(widths.max(), heights.max()) * 1.05
    axes[0].plot([1, limit], [1, limit], color="#E45756", linestyle="--", linewidth=1.2, label="宽 = 高")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("图像宽度（像素，对数坐标）")
    axes[0].set_ylabel("图像高度（像素，对数坐标）")
    axes[0].set_title("(a) 宽高二维分布")
    axes[0].legend(loc="lower right")

    axes[1].hist(short_sides, bins=30, color="#54A24B", edgecolor="white")
    axes[1].axvline(np.median(short_sides), color="#E45756", linestyle="--", linewidth=1.4,
                    label=f"短边中位数 = {np.median(short_sides):.0f} px")
    axes[1].set_xlabel("图像短边长度（像素）")
    axes[1].set_ylabel("图像数量（张）")
    axes[1].set_title("(b) 短边长度分布")
    axes[1].legend(loc="upper right")

    fig.suptitle("图 2  原始图像尺寸分布统计", fontsize=13)
    fig.tight_layout()
    save_figure(fig, out)


def plot_class_samples(frame: pd.DataFrame, class_names: list[str], out: Path, per_class: int = 4) -> None:
    """典型样本示例图：每类随机抽 4 张。"""
    setup_matplotlib()
    from PIL import Image

    fig, axes = plt.subplots(len(class_names), per_class,
                             figsize=(per_class * 1.9 + 1.8, len(class_names) * 1.35))
    rng = np.random.default_rng(0)
    for row, class_name in enumerate(class_names):
        subset = frame[frame["class_name"] == class_name]
        picks = subset.sample(n=min(per_class, len(subset)), random_state=int(rng.integers(1e6)))
        for col in range(per_class):
            ax = axes[row, col]
            if col < len(picks):
                image = Image.open(ROOT / picks.iloc[col]["path"]).convert("RGB")
                ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if col == 0:
                # 行标签写类别名，rotation=0 保证水平可读
                ax.set_ylabel(class_name.replace(" - ", "-"), fontsize=8.5,
                              rotation=0, ha="right", va="center", labelpad=8)
    fig.suptitle("图 3  各类别典型样本示例（每类随机 4 张，行标签为类别名）", fontsize=13)
    fig.tight_layout()
    save_figure(fig, out)


def main() -> None:
    parser = argparse.ArgumentParser(description="数据集统计分析")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = get_logger(ROOT / "outputs" / "logs" / "analyze_data.log")
    frame = pd.read_csv(ROOT / cfg["data"]["split_file"])
    class_names = sorted(frame["class_name"].unique().tolist())
    figures_dir = ROOT / "outputs" / "figures"

    plot_class_distribution(frame, class_names, figures_dir / "fig01_class_distribution.png")
    plot_size_distribution(frame, figures_dir / "fig02_image_size_distribution.png")
    plot_class_samples(frame, class_names, figures_dir / "fig03_class_samples.png")

    counts = pd.crosstab(frame["class_name"], frame["split"])
    totals = counts.sum(axis=1)
    widths = frame["width"].to_numpy()
    heights = frame["height"].to_numpy()
    stats = {
        "num_classes": len(class_names),
        "total_images": int(len(frame)),
        "per_split": {k: int(v) for k, v in frame["split"].value_counts().items()},
        "per_class": {name: {k: int(counts.loc[name, k]) for k in counts.columns} for name in class_names},
        "class_totals": {name: int(totals[name]) for name in class_names},
        "class_imbalance": {
            "max": int(totals.max()),
            "min": int(totals.min()),
            "ratio": round(float(totals.max() / totals.min()), 3),
            "std": round(float(totals.std()), 2),
        },
        "image_size": {
            "width": {"min": int(widths.min()), "max": int(widths.max()),
                      "mean": round(float(widths.mean()), 1), "median": float(np.median(widths))},
            "height": {"min": int(heights.min()), "max": int(heights.max()),
                       "mean": round(float(heights.mean()), 1), "median": float(np.median(heights))},
            "unique_sizes": int(len({(int(w), int(h)) for w, h in zip(widths, heights)})),
            "short_side_median": float(np.median(np.minimum(widths, heights))),
        },
    }
    save_json(stats, ROOT / "data" / "data_analysis.json")

    logger.info("类别数 %d，图像总数 %d，集合分布 %s", stats["num_classes"],
                stats["total_images"], stats["per_split"])
    logger.info("类别样本量 最多 %d / 最少 %d（比值 %.2f）",
                stats["class_imbalance"]["max"], stats["class_imbalance"]["min"],
                stats["class_imbalance"]["ratio"])
    logger.info("图像尺寸 宽 %d~%d，高 %d~%d，共 %d 种不同尺寸",
                stats["image_size"]["width"]["min"], stats["image_size"]["width"]["max"],
                stats["image_size"]["height"]["min"], stats["image_size"]["height"]["max"],
                stats["image_size"]["unique_sizes"])


if __name__ == "__main__":
    main()
