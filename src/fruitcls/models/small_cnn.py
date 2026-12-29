"""基线模型：LeNet-5 风格的小型卷积网络（3 个卷积-池化块）。

结构完全由基础算子（Conv2d / BatchNorm2d / ReLU / MaxPool2d / Linear）手工搭建，
不调用任何高层模型接口。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvBNReLU(nn.Sequential):
    """卷积 + 批归一化 + ReLU 的组合块。"""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, stride: int = 1, padding: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class SmallCNN(nn.Module):
    """小型卷积网络。

    Parameters
    ----------
    num_classes : 类别数
    dropout : 全连接层前的 Dropout 比例
    in_ch : 输入通道数（RGB 为 3）
    """

    # (阶段名称, 该阶段包含的模块名列表, 输出尺寸取自哪个模块)
    STAGE_SPEC = [
        ("卷积块1：Conv3×3/1 3→32 + BN + ReLU + MaxPool2×2", ["block1"], "block1"),
        ("卷积块2：Conv3×3/1 32→64 + BN + ReLU + MaxPool2×2", ["block2"], "block2"),
        ("卷积块3：Conv3×3/1 64→128 + BN + ReLU + MaxPool2×2", ["block3"], "block3"),
        ("全局平均池化 + Dropout", ["gap", "dropout"], "gap"),
        ("全连接分类头 128→N", ["fc"], "fc"),
    ]

    def __init__(self, num_classes: int = 15, dropout: float = 0.3, in_ch: int = 3):
        super().__init__()
        # 每个块：卷积(3×3, stride=1, padding=1) -> BN -> ReLU -> 2×2 最大池化（分辨率减半）
        self.block1 = nn.Sequential(ConvBNReLU(in_ch, 32), nn.MaxPool2d(2))
        self.block2 = nn.Sequential(ConvBNReLU(32, 64), nn.MaxPool2d(2))
        self.block3 = nn.Sequential(ConvBNReLU(64, 128), nn.MaxPool2d(2))
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc(x)


def small_cnn(num_classes: int = 15, dropout: float = 0.3) -> SmallCNN:
    return SmallCNN(num_classes=num_classes, dropout=dropout)
