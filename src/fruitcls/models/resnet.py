"""深层网络：手工实现的 ResNet18（BasicBlock 残差结构）。

说明
----
- 所有层（7×7 主干卷积、最大池化、4 个残差阶段、全局平均池化、全连接头）
  均由基础算子自行定义，未调用 ``torchvision.models`` / ``timm.create_model``
  等高层接口实例化完整网络。
- 模块命名与公开的 ImageNet 权重键名保持一致（conv1/bn1/layer1..4/fc），
  因此可以把公开预训练权重按 state_dict 加载进来做迁移学习，
  权重来源为 torchvision 官方发布的 resnet18-f37072fd.pth。
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    """ResNet 基础残差块：两个 3×3 卷积 + 恒等/投影捷径。"""

    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1,
                 downsample: nn.Module | None = None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        # 尺寸或通道数变化时，捷径分支需要 1×1 卷积投影
        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        return self.relu(out)


class ResNet18(nn.Module):
    """ResNet18：conv1(7×7/2) + maxpool(3×3/2) + 4 个阶段 + GAP + FC。"""

    STAGE_SPEC = [
        ("主干：Conv7×7/2 3→64 + BN + ReLU + MaxPool3×3/2", ["conv1", "bn1", "maxpool"], "maxpool"),
        ("阶段1：2×BasicBlock（64 通道，stride=1）", ["layer1"], "layer1"),
        ("阶段2：2×BasicBlock（128 通道，首个 stride=2）", ["layer2"], "layer2"),
        ("阶段3：2×BasicBlock（256 通道，首个 stride=2）", ["layer3"], "layer3"),
        ("阶段4：2×BasicBlock（512 通道，首个 stride=2）", ["layer4"], "layer4"),
        ("全局平均池化 + Dropout", ["avgpool", "dropout"], "avgpool"),
        ("全连接分类头 512→N", ["fc"], "fc"),
    ]

    def __init__(self, num_classes: int = 15, dropout: float = 0.2):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)

        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, num_classes)

        self._init_weights()

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * BasicBlock.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * BasicBlock.expansion, 1, stride, bias=False),
                nn.BatchNorm2d(planes * BasicBlock.expansion),
            )
        layers = [BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * BasicBlock.expansion
        layers += [BasicBlock(self.inplanes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        """Kaiming 初始化；残差块最后一个 BN 置零（ResNet 论文做法）。"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, BasicBlock):
                nn.init.zeros_(module.bn2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc(x)


def resnet18(num_classes: int = 15, dropout: float = 0.2) -> ResNet18:
    return ResNet18(num_classes=num_classes, dropout=dropout)


def load_state_dict_from_file(model: nn.Module, weight_path: str | Path) -> dict:
    """把外部 state_dict 载入自定义网络。

    分类头类别数不一致时跳过 fc 权重，其余层严格对应；
    返回缺失/多余的键信息，便于在日志中核对迁移是否成功。
    """
    path = Path(weight_path)
    if not path.exists():
        raise FileNotFoundError(f"预训练权重不存在: {path}")
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    # 去掉可能存在的 "module." 前缀
    state = {k.replace("module.", "", 1): v for k, v in state.items()}

    # 分类头类别数与 ImageNet 不同，形状不匹配的键直接跳过（保留随机初始化）
    own = model.state_dict()
    skipped = [k for k, v in state.items() if k in own and own[k].shape != v.shape]
    state = {k: v for k, v in state.items() if k not in skipped}

    missing, unexpected = model.load_state_dict(state, strict=False)
    return {"missing_keys": list(missing), "unexpected_keys": list(unexpected),
            "skipped_shape_mismatch": skipped}
