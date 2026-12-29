"""模型注册与构建入口。"""
from __future__ import annotations

from typing import Any

import torch.nn as nn

from .resnet import ResNet18, load_state_dict_from_file, resnet18
from .small_cnn import SmallCNN, small_cnn

__all__ = ["build_model", "SmallCNN", "ResNet18", "small_cnn", "resnet18"]

_REGISTRY = {
    "small_cnn": small_cnn,
    "resnet18": resnet18,
}


def build_model(cfg: dict[str, Any], num_classes: int | None = None) -> nn.Module:
    """按配置构建模型，并在需要时载入预训练权重。

    Parameters
    ----------
    cfg : 完整配置字典（读取 ``model`` 段）
    num_classes : 覆盖配置中的类别数（通常由 class_map 决定）
    """
    model_cfg = cfg["model"]
    name = str(model_cfg["name"]).lower()
    if name not in _REGISTRY:
        raise ValueError(f"未知模型 {name}，可选: {sorted(_REGISTRY)}")

    classes = int(num_classes if num_classes is not None else model_cfg["num_classes"])
    model = _REGISTRY[name](num_classes=classes, dropout=float(model_cfg.get("dropout", 0.3)))

    if model_cfg.get("pretrained", False):
        if name != "resnet18":
            raise ValueError(f"模型 {name} 未提供预训练权重加载逻辑")
        info = load_state_dict_from_file(model, model_cfg["pretrained_path"])
        model.pretrained_info = info  # type: ignore[attr-defined]
    return model
