"""数据预处理与数据增强。

训练、验证、测试与推理必须使用同一份实现：
- 验证 / 测试 / 推理：Resize(短边) -> CenterCrop -> ToTensor -> Normalize
- 训练：在上述确定性流程基础上增加 随机旋转、随机裁剪、水平翻转、颜色抖动
"""
from __future__ import annotations

from typing import Any

from torchvision import transforms as T

# ImageNet 统计量：本项目深层模型使用 ImageNet 预训练权重，因此统一采用该均值方差
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# 旋转时边界填充的灰度值，避免出现纯黑边角
ROTATION_FILL = 124


def build_transforms(cfg: dict[str, Any], train: bool = False) -> T.Compose:
    """构建预处理管线。

    Parameters
    ----------
    cfg : 完整配置，读取 ``data.image_size`` / ``data.resize_size`` / ``data.augmentation``
    train : True 时加入随机数据增强（只允许用于训练集）
    """
    data_cfg = cfg["data"]
    size = int(data_cfg["image_size"])
    resize = int(data_cfg["resize_size"])
    aug = data_cfg.get("augmentation", {}) or {}

    if not train:
        # 确定性预处理：验证集、测试集与推理完全一致
        return T.Compose([
            T.Resize(resize),
            T.CenterCrop(size),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    jitter = aug.get("color_jitter", [0, 0, 0, 0]) or [0, 0, 0, 0]
    return T.Compose([
        T.Resize(resize),
        T.RandomRotation(degrees=float(aug.get("rotation_degrees", 0)), fill=ROTATION_FILL),
        T.RandomCrop(size, padding=int(aug.get("crop_padding", 0))),
        T.RandomHorizontalFlip(p=float(aug.get("hflip_prob", 0.0))),
        T.ColorJitter(brightness=float(jitter[0]), contrast=float(jitter[1]),
                      saturation=float(jitter[2]), hue=float(jitter[3])),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def describe_transforms(cfg: dict[str, Any]) -> dict[str, list[str]]:
    """返回可写入报告的文字描述。"""
    data_cfg = cfg["data"]
    size = int(data_cfg["image_size"])
    resize = int(data_cfg["resize_size"])
    aug = data_cfg.get("augmentation", {}) or {}
    jitter = aug.get("color_jitter", [0, 0, 0, 0]) or [0, 0, 0, 0]

    eval_steps = [
        f"Resize 短边至 {resize}",
        f"CenterCrop {size}×{size}",
        "ToTensor",
        "Normalize(ImageNet 均值/标准差)",
    ]
    train_steps = [
        f"Resize 短边至 {resize}",
        f"RandomRotation ±{aug.get('rotation_degrees', 0)}°（灰度填充）",
        f"RandomCrop {size}×{size}",
        f"RandomHorizontalFlip p={aug.get('hflip_prob', 0)}",
        f"ColorJitter 亮度{jitter[0]} 对比度{jitter[1]} 饱和度{jitter[2]} 色调{jitter[3]}",
        "ToTensor",
        "Normalize(ImageNet 均值/标准差)",
    ]
    return {"train": train_steps, "eval": eval_steps}
