"""测试集评估入口：输出分类报告、混淆矩阵、错误样本与推理速度。

用法::

    python scripts/evaluate.py --exp-dir outputs/experiments/resnet18_pretrained
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitcls.common import get_logger, save_json, set_seed
from fruitcls.data.dataset import build_dataloaders
from fruitcls.engine.metrics import (benchmark_latency, compute_metrics, error_samples,
                                     predict, save_confusion_matrix, top_confusions)
from fruitcls.measure import model_stats
from fruitcls.models import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="在测试集上评估模型")
    parser.add_argument("--exp-dir", required=True, help="实验输出目录")
    parser.add_argument("--checkpoint", default=None, help="权重路径，缺省为 exp-dir/best.pt")
    parser.add_argument("--device", default=None, help="cpu / cuda / auto")
    parser.add_argument("--error-samples", type=int, default=12, help="保存的误判样本数量")
    args = parser.parse_args()

    exp_dir = ROOT / args.exp_dir
    ckpt_path = Path(args.checkpoint) if args.checkpoint else exp_dir / "best.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"权重文件不存在: {ckpt_path}")

    logger = get_logger(exp_dir / "evaluate.log")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    class_names = ckpt["class_names"]
    set_seed(int(cfg["seed"]))

    device_name = args.device or cfg["train"].get("device", "auto")
    device = torch.device("cuda" if (device_name == "auto" and torch.cuda.is_available())
                          else ("cpu" if device_name == "auto" else device_name))
    logger.info("在 %s 上评估 %s（第 %d 轮，验证准确率 %.4f）",
                device, ckpt_path.name, ckpt["epoch"], ckpt["val_acc"])

    # 直接使用本实验保存的权重，无需再加载 ImageNet 预训练参数
    cfg["model"]["pretrained"] = False
    model = build_model(cfg, num_classes=len(class_names))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    loaders, loaders_class_names, _ = build_dataloaders(cfg, ROOT, splits=("test",))
    if loaders_class_names != class_names:
        raise RuntimeError("划分清单中的类别顺序与权重文件不一致，请检查 data/class_map.json")

    use_amp = device.type == "cuda"
    y_true, y_pred, probs, paths = predict(model, loaders["test"], device, use_amp=use_amp)
    metrics = compute_metrics(y_true, y_pred, class_names)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    save_json({key: value for key, value in metrics.items() if key != "report_text"},
              exp_dir / "test_metrics.json")
    (exp_dir / "classification_report.txt").write_text(metrics["report_text"], encoding="utf-8")
    save_confusion_matrix(cm, class_names, exp_dir / "confusion_matrix.csv")
    np.savez(exp_dir / "predictions.npz", y_true=y_true, y_pred=y_pred,
             probs=probs.astype(np.float32), paths=np.array(paths), class_names=np.array(class_names))

    errors = error_samples(paths, y_true, y_pred, probs, class_names, k=args.error_samples)
    confusions = top_confusions(cm, class_names, k=8)
    save_json({"top_confusions": confusions, "error_samples": errors}, exp_dir / "error_analysis.json")

    latency_gpu = benchmark_latency(model, device, int(cfg["data"]["image_size"]), use_amp=use_amp)
    model_cpu = copy.deepcopy(model).to("cpu")
    latency_cpu = benchmark_latency(model_cpu, torch.device("cpu"), int(cfg["data"]["image_size"]))
    stats = model_stats(model_cpu, input_size=int(cfg["data"]["image_size"]), device="cpu")

    summary = {
        "experiment": cfg.get("experiment_name", exp_dir.name),
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        "model": cfg["model"]["name"],
        "pretrained": bool(cfg["model"].get("pretrained", False)),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "test_size": int(len(y_true)),
        "latency_on_eval_device": latency_gpu,
        "latency_cpu": latency_cpu,
        "params": stats["total_params"],
        "macs": stats["total_macs"],
        "gflops": stats["gflops"],
        "image_size": cfg["data"]["image_size"],
        "epochs_run": ckpt["epoch"],
    }
    save_json(summary, exp_dir / "eval_summary.json")

    print("\n分类报告：")
    print(metrics["report_text"])
    print(f"测试集准确率 {metrics['accuracy']:.4f}，Macro-F1 {metrics['macro_f1']:.4f}")
    print(f"单张推理延迟：{latency_gpu['device']} {latency_gpu['ms_per_image']:.2f} ms，"
          f"CPU {latency_cpu['ms_per_image']:.2f} ms")
    print("错误最多的类别组合（真实→预测）：")
    for item in confusions[:5]:
        print(f"  {item['true']} → {item['pred']}: {item['count']} 张"
              f"（占该类 {item['rate_of_true'] * 100:.1f}%）")


if __name__ == "__main__":
    main()
