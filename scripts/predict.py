"""推理程序：支持单张图片或整个文件夹，输出类别、置信度与前三个候选，可保存 CSV。

用法::

    python scripts/predict.py --input samples/apple.jpg
    python scripts/predict.py --input samples/ --output outputs/predictions.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitcls.common import get_logger
from fruitcls.data.transforms import build_transforms
from fruitcls.models import build_model

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(input_path: Path) -> list[Path]:
    """展开输入路径：单文件直接返回，文件夹递归收集所有图像。"""
    if input_path.is_file():
        return [input_path]
    return sorted(p for p in input_path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


@torch.no_grad()
def predict_one(model, transform, image_path: Path, device: torch.device,
                class_names: list[str], topk: int = 3) -> dict:
    """对单张图片推理；文件损坏时返回失败信息而不是抛出异常。"""
    start = time.perf_counter()
    try:
        with Image.open(image_path) as img:
            tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
    except Exception as exc:
        return {"path": str(image_path), "status": "failed",
                "error": f"{type(exc).__name__}: {exc}", "latency_ms": 0.0}

    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        logits = model(tensor)
    probs = torch.softmax(logits.float(), dim=1)[0]
    values, indices = probs.topk(min(topk, probs.numel()))
    latency = (time.perf_counter() - start) * 1000

    return {
        "path": str(image_path),
        "status": "ok",
        "pred_class": class_names[int(indices[0])],
        "confidence": round(float(values[0]), 4),
        "topk": [(class_names[int(i)], round(float(v), 4)) for i, v in zip(indices, values)],
        "latency_ms": round(latency, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="水果图像分类推理")
    parser.add_argument("--input", required=True, help="单张图片路径或图片文件夹")
    parser.add_argument("--checkpoint", default="outputs/experiments/resnet18_pretrained/best.pt")
    parser.add_argument("--output", default=None, help="结果 CSV 保存路径")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    logger = get_logger(ROOT / "outputs" / "logs" / "predict.log")
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise SystemExit(f"权重文件不存在: {ckpt_path}，请检查 --checkpoint 参数")
    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"输入路径不存在: {input_path}")

    images = collect_images(input_path)
    if not images:
        raise SystemExit(f"目录 {input_path} 中没有找到支持的图像文件（jpg/png/bmp/webp）")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    class_names: list[str] = ckpt["class_names"]

    if args.device == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_name = args.device
    device = torch.device(device_name)

    # 权重来自本实验训练结果，构建网络时不再加载 ImageNet 预训练参数
    cfg["model"]["pretrained"] = False
    model = build_model(cfg, num_classes=len(class_names))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    transform = build_transforms(cfg, train=False)     # 与验证/测试完全一致

    logger.info("模型 %s | 权重 %s | 设备 %s | 待预测 %d 张",
                cfg["model"]["name"], ckpt_path.name, device, len(images))

    rows = []
    for image_path in images:
        result = predict_one(model, transform, image_path, device, class_names, args.topk)
        rows.append(result)
        if result["status"] == "ok":
            top_text = "，".join(f"{name} {prob:.2%}" for name, prob in result["topk"])
            print(f"{image_path.name}: {result['pred_class']}（{result['confidence']:.2%}）| Top3: {top_text}")
        else:
            print(f"{image_path.name}: 预测失败 -> {result['error']}")

    ok_rows = [r for r in rows if r["status"] == "ok"]
    if ok_rows:
        avg_latency = sum(r["latency_ms"] for r in ok_rows) / len(ok_rows)
        print(f"\n共 {len(rows)} 张，成功 {len(ok_rows)} 张，失败 {len(rows) - len(ok_rows)} 张，"
              f"平均单张推理耗时 {avg_latency:.2f} ms")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image_path", "status", "predicted_class", "confidence",
                             "top1_class", "top1_prob", "top2_class", "top2_prob",
                             "top3_class", "top3_prob", "latency_ms", "error"])
            for row in rows:
                top = row.get("topk", [])
                padded = top + [("", "")] * (3 - len(top))
                writer.writerow([
                    row["path"], row["status"], row.get("pred_class", ""), row.get("confidence", ""),
                    padded[0][0], padded[0][1], padded[1][0], padded[1][1],
                    padded[2][0], padded[2][1], row["latency_ms"], row.get("error", ""),
                ])
        print(f"结果已保存: {out_path}")


if __name__ == "__main__":
    main()
