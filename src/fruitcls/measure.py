"""参数量与计算量统计。

只对 Conv2d / Linear 统计乘加运算次数（MACs），
FLOPs ≈ 2 × MACs（一次乘法 + 一次加法）。
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def _resolve(model: nn.Module, name: str) -> nn.Module | None:
    node: Any = model
    for part in name.split("."):
        if not hasattr(node, part):
            return None
        node = getattr(node, part)
    return node


def model_stats(model: nn.Module, input_size: int = 224, device: str | torch.device = "cpu") -> dict:
    """统计单个模型的参数量、MACs 与逐阶段维度变化表。

    实现方式：注册前向钩子累计 Conv2d / Linear 的乘加次数，
    并按模型类提供的 ``STAGE_SPEC`` 归属到各阶段。
    """
    model = model.to(device).eval()
    stage_spec = getattr(model, "STAGE_SPEC", None)
    if stage_spec is None:
        raise ValueError(f"模型 {type(model).__name__} 未定义 STAGE_SPEC，无法生成维度表")

    # 模块全名 -> 阶段下标
    module_to_stage: dict[str, int] = {}
    for idx, (_, module_names, _) in enumerate(stage_spec):
        for name in module_names:
            target = _resolve(model, name)
            if target is None:
                continue
            prefix = name
            for sub_name, _ in target.named_modules():
                full = f"{prefix}.{sub_name}" if sub_name else prefix
                module_to_stage[full] = idx

    macs_per_stage = [0] * len(stage_spec)
    params_per_stage = [0] * len(stage_spec)
    shapes: dict[int, tuple] = {}

    leaf = {name: sub for name, sub in model.named_modules()
            if name and not list(sub.children())}

    for name, sub in leaf.items():
        idx = module_to_stage.get(name)
        if idx is None:
            continue
        params_per_stage[idx] += sum(p.numel() for p in sub.parameters(recurse=False))

    handles = []

    def hook_factory(stage_idx: int):
        def hook(module: nn.Module, inputs, output):
            with torch.no_grad():
                if isinstance(module, nn.Conv2d):
                    out = output
                    macs_per_stage[stage_idx] += int(
                        out.shape[1] * out.shape[2] * out.shape[3]
                        * (module.in_channels // module.groups)
                        * module.kernel_size[0] * module.kernel_size[1]
                    )
                elif isinstance(module, nn.Linear):
                    macs_per_stage[stage_idx] += int(module.in_features * module.out_features)
        return hook

    for name, sub in leaf.items():
        idx = module_to_stage.get(name)
        if idx is not None and isinstance(sub, (nn.Conv2d, nn.Linear)):
            handles.append(sub.register_forward_hook(hook_factory(idx)))

    # 记录各阶段输出尺寸
    for idx, (_, _, shape_from) in enumerate(stage_spec):
        target = _resolve(model, shape_from)
        if target is None:
            continue

        def shape_hook(module, inputs, output, idx=idx):
            shapes[idx] = tuple(output.shape[1:])

        handles.append(target.register_forward_hook(shape_hook))

    dummy = torch.zeros(1, 3, input_size, input_size, device=device)
    with torch.no_grad():
        model(dummy)
    for handle in handles:
        handle.remove()

    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    table = []
    for idx, (stage, _, _) in enumerate(stage_spec):
        shape = shapes.get(idx)
        shape_text = "×".join(str(s) for s in shape) if shape else "-"
        table.append({
            "stage": stage,
            "output_shape": shape_text,
            "params": params_per_stage[idx],
            "macs": macs_per_stage[idx],
        })

    total_macs = sum(macs_per_stage)
    return {
        "model": type(model).__name__,
        "input_size": input_size,
        "total_params": total_params,
        "trainable_params": trainable,
        "total_macs": total_macs,
        "gflops": round(2 * total_macs / 1e9, 4),
        "table": table,
        "input_shape": f"3×{input_size}×{input_size}",
    }


def format_stats_markdown(stats: dict) -> str:
    """把统计结果渲染成 Markdown 表格，方便直接写入报告。"""
    lines = [
        f"输入尺寸：{stats['input_shape']}；总参数量：{stats['total_params']:,}"
        f"（可训练 {stats['trainable_params']:,}）；MACs：{stats['total_macs'] / 1e6:.2f} M；"
        f"FLOPs≈{stats['gflops']} G",
        "",
        "| 阶段（层配置） | 输出尺寸 (C×H×W) | 参数量 | MACs |",
        "| --- | --- | ---: | ---: |",
    ]
    for row in stats["table"]:
        lines.append(f"| {row['stage']} | {row['output_shape']} | {row['params']:,} | {row['macs']:,} |")
    return "\n".join(lines)
