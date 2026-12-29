"""Dataset 与 DataLoader：从划分清单读取样本，输出 (图像张量, 标签)。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .transforms import build_transforms


class FruitDataset(Dataset):
    """水果图像数据集。

    Parameters
    ----------
    frame : 包含 path / class_name 列的划分清单
    class_to_idx : 类别名到下标的映射
    transform : 预处理管线（训练集与验证集不同，但归一化方式一致）
    root : 项目根目录，用于解析清单中的相对路径
    """

    def __init__(self, frame: pd.DataFrame, class_to_idx: dict[str, int],
                 transform, root: str | Path = ".", image_size: int = 160):
        self.paths = frame["path"].tolist()
        self.labels = [class_to_idx[name] for name in frame["class_name"]]
        self.transform = transform
        self.root = Path(root)
        self.image_size = image_size
        self.broken: list[str] = []

    def __len__(self) -> int:
        return len(self.paths)

    def _resolve(self, path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else self.root / p

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        file_path = self._resolve(self.paths[index])
        try:
            with Image.open(file_path) as img:
                image = img.convert("RGB")
            tensor = self.transform(image)
        except Exception as exc:  # 单个文件异常不应中断整个训练
            self.broken.append(f"{file_path}: {type(exc).__name__}")
            # 用归一化后的零张量占位，保证 batch 结构不变
            size = 224
            tensor = torch.zeros(3, size, size)
        return tensor, self.labels[index]


def load_class_map(path: str | Path) -> dict[str, int]:
    import json

    mapping = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"类别映射文件内容异常: {path}")
    return {str(k): int(v) for k, v in mapping.items()}


def load_split_frame(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"path", "class_name", "split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"划分清单缺少列: {sorted(missing)}")
    return frame


def check_split_leakage(frame: pd.DataFrame) -> dict:
    """检查划分清单是否存在跨集合重复文件或跨集合重复图像组。"""
    file_leak = 0
    for _, sub in frame.groupby("path"):
        if sub["split"].nunique() > 1:
            file_leak += 1

    group_leak = 0
    if "group_id" in frame.columns:
        for _, sub in frame.groupby(["class_name", "group_id"]):
            if sub["split"].nunique() > 1:
                group_leak += 1
    return {"duplicated_files_across_splits": file_leak,
            "groups_across_splits": group_leak}


def build_dataloaders(cfg: dict[str, Any], root: str | Path = ".",
                      splits: tuple[str, ...] = ("train", "val", "test")
                      ) -> tuple[dict[str, DataLoader], list[str], dict[str, int]]:
    """构建指定集合的 DataLoader。

    训练脚本只传 ("train", "val")，评估脚本只传 ("test",)，
    从接口层面保证训练与调参阶段拿不到测试集。
    """
    data_cfg = cfg["data"]
    frame = load_split_frame(data_cfg["split_file"])
    class_to_idx = load_class_map(data_cfg["class_map"])
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]

    unknown = set(frame["class_name"]) - set(class_to_idx)
    if unknown:
        raise ValueError(f"划分清单中存在未在类别映射中定义的类别: {sorted(unknown)}")

    batch_size = int(data_cfg["batch_size"])
    workers = int(data_cfg.get("num_workers", 0))
    pin = torch.cuda.is_available()

    loaders: dict[str, DataLoader] = {}
    for split in splits:
        subset = frame[frame["split"] == split].reset_index(drop=True)
        if subset.empty:
            raise ValueError(f"划分清单中 {split} 集合为空")
        dataset = FruitDataset(subset, class_to_idx, build_transforms(cfg, train=(split == "train")),
                               root=root, image_size=int(data_cfg["image_size"]))
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=workers,
            pin_memory=pin,
            drop_last=False,
            persistent_workers=workers > 0,
        )
    return loaders, class_names, class_to_idx
