"""模型训练入口。

用法::

    python scripts/train.py --config configs/exp_baseline_cnn.yaml
    python scripts/train.py --config configs/exp_resnet18_pretrained.yaml \\
        --override train.lr=0.0005 train.epochs=12
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitcls.common import get_logger, save_json, set_seed, env_info
from fruitcls.config import dump_config, load_config
from fruitcls.data.dataset import build_dataloaders
from fruitcls.engine.trainer import train_model
from fruitcls.measure import model_stats
from fruitcls.models import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="训练水果分类模型")
    parser.add_argument("--config", required=True, help="实验配置文件")
    parser.add_argument("--override", nargs="*", default=[], help="覆盖配置，如 train.lr=0.0005")
    parser.add_argument("--exp-name", default=None, help="实验目录名（缺省用配置中的 experiment_name）")
    parser.add_argument("--device", default=None, help="cpu / cuda / auto")
    args = parser.parse_args()

    cfg = load_config(args.config, args.override)
    if args.device:
        cfg["train"]["device"] = args.device
    exp_name = args.exp_name or str(cfg["experiment_name"])
    exp_dir = ROOT / cfg["output"]["dir"] / "experiments" / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger(exp_dir / "train.log")
    set_seed(int(cfg["seed"]))
    dump_config(cfg, exp_dir / "config.yaml")

    device = torch.device("cuda" if (cfg["train"]["device"] == "auto" and torch.cuda.is_available())
                          else ("cpu" if cfg["train"]["device"] == "auto" else cfg["train"]["device"]))
    logger.info("实验 %s | 设备 %s | 环境 %s", exp_name, device, env_info())

    # 只构建训练集与验证集：测试集不参与训练、选模与调参
    loaders, class_names, class_to_idx = build_dataloaders(cfg, ROOT, splits=("train", "val"))
    logger.info("训练阶段仅加载 train/val（测试集只在 scripts/evaluate.py 中读取一次）")
    if int(cfg["model"]["num_classes"]) != len(class_names):
        logger.warning("配置类别数 %d 与类别映射中的 %d 不一致，以映射文件为准",
                       cfg["model"]["num_classes"], len(class_names))

    try:
        model = build_model(cfg, num_classes=len(class_names)).to(device)
    except FileNotFoundError as exc:
        logger.error("预训练权重缺失: %s", exc)
        raise SystemExit("请先运行 python scripts/get_pretrained.py 下载 ImageNet 预训练权重")

    if hasattr(model, "pretrained_info"):
        logger.info("预训练权重加载结果: %s", model.pretrained_info)

    stats = model_stats(model, input_size=int(cfg["data"]["image_size"]), device="cpu")
    save_json(stats, exp_dir / "model_stats.json")
    logger.info("参数量 %.3f M（可训练 %.3f M），MACs %.2f M，FLOPs≈%.2f G",
                stats["total_params"] / 1e6, stats["trainable_params"] / 1e6,
                stats["total_macs"] / 1e6, stats["gflops"])

    summary = train_model(cfg, model, loaders, device, exp_dir, logger, class_names)
    summary["model_stats"] = {key: stats[key] for key in
                              ("total_params", "trainable_params", "total_macs", "gflops")}
    summary["pretrained_info"] = getattr(model, "pretrained_info", None)
    summary["class_names"] = class_names
    save_json(summary, exp_dir / "summary.json")

    print(f"\n实验 {exp_name} 完成：最优验证准确率 {summary['best_val_acc']:.4f}"
          f"（第 {summary['best_epoch']} 轮），训练耗时 {summary['train_time_sec']:.1f}s")
    print(f"最优权重: {exp_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
