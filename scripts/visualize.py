"""结果可视化：训练曲线、混淆矩阵、错误样本、置信度分布与模型对比。

用法::

    python scripts/visualize.py --best resnet18_pretrained
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitcls.config import load_config
from fruitcls.data.transforms import IMAGENET_MEAN, IMAGENET_STD, build_transforms
from fruitcls.plotting import save_figure, setup_matplotlib

import matplotlib.pyplot as plt
from PIL import Image

EXP_ROOT = ROOT / "outputs" / "experiments"
FIG_DIR = ROOT / "outputs" / "figures"

COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2"]


def _experiments(names: list[str] | None) -> list[str]:
    if names:
        return names
    found = sorted(p.name for p in EXP_ROOT.iterdir() if (p / "history.csv").exists())
    if not found:
        raise SystemExit("outputs/experiments 下没有找到训练记录，请先运行训练脚本")
    return found


def plot_training_loss(names: list[str], out: Path) -> None:
    """训练损失曲线：每轮训练集与验证集损失。"""
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for idx, name in enumerate(names):
        history = pd.read_csv(EXP_ROOT / name / "history.csv")
        color = COLORS[idx % len(COLORS)]
        ax.plot(history["epoch"], history["train_loss"], color=color, linewidth=1.8,
                label=f"{name} 训练损失")
        ax.plot(history["epoch"], history["val_loss"], color=color, linewidth=1.6,
                linestyle="--", marker="o", markersize=3, alpha=0.85,
                label=f"{name} 验证损失")
    ax.set_xlabel("训练轮次（epoch）")
    ax.set_ylabel("交叉熵损失")
    ax.set_title("图 4  各实验训练集与验证集损失曲线")
    ax.legend(fontsize=8, ncol=1, loc="upper right")
    save_figure(fig, out)


def plot_val_accuracy(names: list[str], out: Path) -> None:
    """验证准确率曲线。"""
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    best_value, best_name = -1.0, ""
    for idx, name in enumerate(names):
        history = pd.read_csv(EXP_ROOT / name / "history.csv")
        color = COLORS[idx % len(COLORS)]
        ax.plot(history["epoch"], history["val_acc"] * 100, color=color, linewidth=1.8,
                marker="o", markersize=3, label=f"{name}")
        peak = history.loc[history["val_acc"].idxmax()]
        ax.scatter([peak["epoch"]], [peak["val_acc"] * 100], color=color, s=45, zorder=5,
                   edgecolors="black", linewidths=0.6)
        if peak["val_acc"] > best_value:
            best_value, best_name = float(peak["val_acc"]), name
    ax.axhline(best_value * 100, color="#E45756", linestyle=":", linewidth=1.4,
               label=f"最优验证准确率 {best_value * 100:.2f}%（{best_name}）")
    ax.set_xlabel("训练轮次（epoch）")
    ax.set_ylabel("验证集准确率（%）")
    ax.set_title("图 6  各实验验证集准确率曲线（圆点为各自最优轮次）")
    ax.legend(fontsize=8, loc="lower right")
    save_figure(fig, out)


def plot_augmentation(cfg: dict, out: Path) -> None:
    """数据增强前后对比图：原图与 4 次随机增强结果。"""
    setup_matplotlib()
    frame = pd.read_csv(ROOT / cfg["data"]["split_file"])
    sample = frame[frame["split"] == "train"].sample(n=1, random_state=7).iloc[0]
    original = Image.open(ROOT / sample["path"]).convert("RGB")
    transform = build_transforms(cfg, train=True)
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6))
    axes[0].imshow(original)
    axes[0].set_title(f"原始图像\n{sample['class_name']}", fontsize=9)
    axes[0].set_xlabel("宽×高：%d×%d" % original.size)
    for idx in range(1, 5):
        tensor = transform(original).numpy().transpose(1, 2, 0)   # C×H×W -> H×W×C
        image = np.clip(tensor * std + mean, 0, 1)
        axes[idx].imshow(image)
        axes[idx].set_title(f"增强样本 {idx}\n旋转+随机裁剪+翻转+颜色抖动", fontsize=9)
        axes[idx].set_xlabel("输入网络尺寸：%d×%d" % (image.shape[1], image.shape[0]))
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle("图 6  训练集数据增强与验证/测试集确定性预处理对比", fontsize=13)
    fig.tight_layout()
    save_figure(fig, out)


def plot_confusion(exp: str, out: Path) -> None:
    """混淆矩阵热图（行归一化比例，格内标注样本数）。"""
    setup_matplotlib()
    data = np.load(EXP_ROOT / exp / "predictions.npz", allow_pickle=True)
    y_true, y_pred = data["y_true"], data["y_pred"]
    class_names = [str(name) for name in data["class_names"]]
    n = len(class_names)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    row_sum = cm.sum(axis=1, keepdims=True).clip(min=1)
    normalized = cm / row_sum

    fig, ax = plt.subplots(figsize=(9.6, 8.2))
    im = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("占该真实类别样本的比例")
    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    labels = [name.replace(" - ", "-") for name in class_names]
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(f"图 7  {exp} 在测试集上的混淆矩阵（计数值标注在格内）")
    ax.grid(False)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if normalized[i, j] > 0.5 else "#333333")
    save_figure(fig, out)


def plot_errors(exp: str, out: Path, max_items: int = 8) -> None:
    """错误样本图：真实类别、预测类别与置信度。"""
    setup_matplotlib()
    data = np.load(EXP_ROOT / exp / "predictions.npz", allow_pickle=True)
    y_true, y_pred = data["y_true"], data["y_pred"]
    probs, paths = data["probs"], data["paths"]
    class_names = [str(name) for name in data["class_names"]]

    wrong = np.where(y_true != y_pred)[0]
    wrong = wrong[np.argsort(probs[wrong, y_pred[wrong]])[::-1]][:max_items]
    cols = 4
    rows = max(1, int(np.ceil(len(wrong) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 3.9))
    axes = np.atleast_2d(axes)
    for ax in axes.flatten():
        ax.axis("off")
    for ax, idx in zip(axes.flatten(), wrong):
        image = Image.open(ROOT / str(paths[idx])).convert("RGB")
        ax.imshow(image)
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        confidence = float(probs[idx, y_pred[idx]])
        ax.set_title(f"真值：{class_names[int(y_true[idx])]}\n"
                     f"预测：{class_names[int(y_pred[idx])]}（{confidence:.2%}）", fontsize=8)
    fig.suptitle(f"图 8  {exp} 典型误判样本（按预测置信度降序）", fontsize=13)
    fig.tight_layout()
    save_figure(fig, out)


def plot_confidence(exp: str, out: Path) -> None:
    """预测置信度分布：正确样本与错误样本对比。"""
    setup_matplotlib()
    data = np.load(EXP_ROOT / exp / "predictions.npz", allow_pickle=True)
    y_true, y_pred, probs = data["y_true"], data["y_pred"], data["probs"]
    confidence = probs.max(axis=1)
    correct = y_true == y_pred

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    bins = np.linspace(0, 1, 21)
    ax.hist(confidence[correct], bins=bins, alpha=0.65, color="#54A24B",
            label=f"预测正确（{correct.sum()} 张，平均置信度 {confidence[correct].mean():.3f}）")
    if (~correct).any():
        ax.hist(confidence[~correct], bins=bins, alpha=0.75, color="#E45756",
                label=f"预测错误（{(~correct).sum()} 张，平均置信度 {confidence[~correct].mean():.3f}）")
    ax.set_yscale("log")
    ax.set_xlabel("Top-1 预测置信度（softmax 概率）")
    ax.set_ylabel("样本数量（张，对数坐标）")
    ax.set_title(f"图 9  {exp} 测试集预测置信度分布")
    ax.legend(loc="upper center", fontsize=8)
    save_figure(fig, out)


def plot_comparison(names: list[str], out: Path) -> pd.DataFrame:
    """模型对比柱状图：验证/测试准确率与 Macro-F1。"""
    setup_matplotlib()
    rows = []
    for name in names:
        summary_path = EXP_ROOT / name / "summary.json"
        eval_path = EXP_ROOT / name / "eval_summary.json"
        if not summary_path.exists() or not eval_path.exists():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        evaluation = json.loads(eval_path.read_text(encoding="utf-8"))
        rows.append({
            "experiment": name,
            "model": summary["model"],
            "pretrained": summary["pretrained"],
            "best_val_acc": summary["best_val_acc"] * 100,
            "test_acc": evaluation["accuracy"] * 100,
            "macro_f1": evaluation["macro_f1"] * 100,
            "params_m": evaluation["params"] / 1e6,
            "train_time_s": summary["train_time_sec"],
            "latency_ms": evaluation["latency_on_eval_device"]["ms_per_image"],
        })
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(frame))
    width = 0.26
    ax.bar(x - width, frame["best_val_acc"], width, label="最优验证准确率", color="#4C78A8")
    ax.bar(x, frame["test_acc"], width, label="测试集准确率", color="#F58518")
    ax.bar(x + width, frame["macro_f1"], width, label="测试集 Macro-F1", color="#54A24B")
    for xi, value in zip(x, frame["test_acc"]):
        ax.text(xi, value + 0.5, f"{value:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{row.experiment}\n({row.params_m:.1f}M 参数)" for row in frame.itertuples()],
                       fontsize=8)
    ax.set_xlabel("实验配置")
    ax.set_ylabel("指标数值（%）")
    ax.set_ylim(0, 108)
    ax.set_title("图 10  不同模型与超参数配置的效果对比")
    ax.legend(loc="lower right")
    save_figure(fig, out)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="生成实验图表")
    parser.add_argument("--experiments", nargs="*", default=None)
    parser.add_argument("--best", default=None, help="用于混淆矩阵等单模型图表的实验名")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    names = _experiments(args.experiments)
    cfg = load_config(args.config)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    plot_augmentation(cfg, FIG_DIR / "fig04_augmentation_examples.png")
    plot_training_loss(names, FIG_DIR / "fig05_training_loss_curves.png")
    plot_val_accuracy(names, FIG_DIR / "fig06_validation_accuracy_curves.png")

    best = args.best
    if best is None:
        candidates = [(n, (EXP_ROOT / n / "eval_summary.json")) for n in names]
        candidates = [(n, p) for n, p in candidates if p.exists()]
        if not candidates:
            raise SystemExit("没有任何实验完成测试集评估，请先运行 scripts/evaluate.py")
        best = max(candidates, key=lambda item: json.loads(
            item[1].read_text(encoding="utf-8"))["accuracy"])[0]

    plot_confusion(best, FIG_DIR / f"fig07_confusion_matrix_{best}.png")
    plot_errors(best, FIG_DIR / f"fig08_error_samples_{best}.png")
    plot_confidence(best, FIG_DIR / f"fig09_confidence_distribution_{best}.png")
    comparison = plot_comparison(names, FIG_DIR / "fig10_model_comparison.png")

    if not comparison.empty:
        comparison.to_csv(ROOT / "outputs" / "comparison.csv", index=False, encoding="utf-8-sig")
        print(comparison.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n图表已保存到 {FIG_DIR}（重点图表基于最优实验 {best}）")


if __name__ == "__main__":
    main()
