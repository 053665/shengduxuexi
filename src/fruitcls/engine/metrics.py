"""评估与误差分析：逐类别指标、混淆矩阵、易混类别、错误样本与推理速度。"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device,
            use_amp: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """对 DataLoader 中全部样本做预测，返回真实标签、预测标签、类别概率与文件路径。"""
    model.eval()
    all_probs, all_labels = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
        all_probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        all_labels.append(targets.numpy())

    probs = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    y_pred = probs.argmax(axis=1)
    paths = list(getattr(loader.dataset, "paths", []))
    return y_true, y_pred, probs, paths


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict[str, Any]:
    """计算总体准确率、Macro/Weighted 指标与逐类别 P/R/F1。"""
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)

    per_class = [
        {
            "class_name": class_names[i],
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
        }
        for i in labels
    ]
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_precision": round(float(macro[0]), 4),
        "macro_recall": round(float(macro[1]), 4),
        "macro_f1": round(float(macro[2]), 4),
        "weighted_precision": round(float(weighted[0]), 4),
        "weighted_recall": round(float(weighted[1]), 4),
        "weighted_f1": round(float(weighted[2]), 4),
        "per_class": per_class,
        "report_text": classification_report(y_true, y_pred, labels=labels,
                                              target_names=class_names, digits=4, zero_division=0),
    }


def top_confusions(cm: np.ndarray, class_names: list[str], k: int = 8) -> list[dict[str, Any]]:
    """返回错误数最多的类别组合（排除对角线）。"""
    pairs = []
    n = cm.shape[0]
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                pairs.append({
                    "true": class_names[i],
                    "pred": class_names[j],
                    "count": int(cm[i, j]),
                    "rate_of_true": round(float(cm[i, j] / max(cm[i].sum(), 1)), 4),
                })
    pairs.sort(key=lambda item: item["count"], reverse=True)
    return pairs[:k]


def error_samples(paths: list[str], y_true: np.ndarray, y_pred: np.ndarray,
                  probs: np.ndarray, class_names: list[str], k: int = 12) -> list[dict[str, Any]]:
    """挑出置信度最高的若干误判样本，便于逐个分析误判原因。"""
    wrong = np.where(y_true != y_pred)[0]
    rows = []
    for idx in wrong:
        order = np.argsort(probs[idx])[::-1][:3]
        rows.append({
            "index": int(idx),
            "path": paths[idx] if idx < len(paths) else "",
            "true": class_names[int(y_true[idx])],
            "pred": class_names[int(y_pred[idx])],
            "confidence": round(float(probs[idx, order[0]]), 4),
            "top3": [{"class_name": class_names[int(o)], "prob": round(float(probs[idx, o]), 4)}
                     for o in order],
            "margin": round(float(probs[idx, order[0]] - probs[idx, order[1]]), 4),
        })
    rows.sort(key=lambda item: item["confidence"], reverse=True)
    return rows[:k]


@torch.no_grad()
def benchmark_latency(model: nn.Module, device: torch.device, image_size: int,
                      runs: int = 50, warmup: int = 10, use_amp: bool = False) -> dict[str, float]:
    """测量单张图像推理延迟（毫秒/张）与吞吐量（张/秒）。"""
    model.eval()
    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    for _ in range(warmup):
        with torch.autocast(device_type=device.type, enabled=use_amp):
            model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(runs):
        with torch.autocast(device_type=device.type, enabled=use_amp):
            model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {
        "ms_per_image": round(elapsed / runs * 1000, 3),
        "images_per_sec": round(runs / elapsed, 2),
        "device": str(device),
        "runs": runs,
    }


def save_confusion_matrix(cm: np.ndarray, class_names: list[str], out_csv: Path) -> None:
    """把混淆矩阵保存为 CSV（行为真实类别，列为预测类别）。"""
    import csv

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred", *class_names])
        for name, row in zip(class_names, cm):
            writer.writerow([name, *row.tolist()])
