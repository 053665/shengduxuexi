"""输出两个网络的逐层维度表、参数量与计算量，供报告直接引用。

用法::

    python scripts/model_summary.py --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitcls.common import save_json
from fruitcls.config import load_config
from fruitcls.measure import format_stats_markdown, model_stats
from fruitcls.models import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="模型结构与参数量统计")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    image_size = int(cfg["data"]["image_size"])
    blocks = []
    for name in ("small_cnn", "resnet18"):
        cfg["model"]["name"] = name
        cfg["model"]["pretrained"] = False
        model = build_model(cfg)
        stats = model_stats(model, input_size=image_size, device="cpu")
        blocks.append((name, stats))

    lines = ["# 网络结构与计算量统计", ""]
    for name, stats in blocks:
        lines += [f"## {name}", "", format_stats_markdown(stats), ""]
    comparison = ["## 两模型对比", "",
                  "| 模型 | 参数量 | MACs | FLOPs≈ |", "| --- | ---: | ---: | ---: |"]
    for name, stats in blocks:
        comparison.append(f"| {name} | {stats['total_params']:,} | "
                          f"{stats['total_macs'] / 1e6:.2f} M | {stats['gflops']:.2f} G |")
    lines += comparison

    out = ROOT / "outputs" / "model_summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json({name: stats for name, stats in blocks}, ROOT / "outputs" / "model_summary.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
