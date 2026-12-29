"""构建数据集：清洗 → 去重 → 6:2:2 划分 → 生成类别映射与统计报告。

用法::

    python scripts/prepare_data.py --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitcls.common import get_logger, save_json, set_seed
from fruitcls.config import load_config
from fruitcls.data.clean import scan_dataset
from fruitcls.data.dataset import check_split_leakage
from fruitcls.data.split import group_stratified_split, split_summary


def relative_to_root(path: str, root: Path) -> str:
    """把绝对路径转成相对项目根目录的 POSIX 路径，便于仓库迁移。"""
    p = Path(path)
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def main() -> None:
    parser = argparse.ArgumentParser(description="数据清洗与 6:2:2 划分")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--phash-threshold", type=int, default=None,
                        help="近似重复判定的汉明距离阈值（缺省读取配置）")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg["seed"])
    threshold = int(args.phash_threshold if args.phash_threshold is not None
                    else cfg["data"].get("phash_threshold", 6))
    set_seed(seed)
    logger = get_logger(ROOT / "outputs" / "logs" / "prepare_data.log")

    logger.info("扫描原始数据目录 %s（pHash 阈值=%d）", cfg["data"]["raw_dir"], threshold)
    records, report = scan_dataset(ROOT / cfg["data"]["raw_dir"], phash_threshold=threshold)
    logger.info("原始文件 %d，有效 %d，损坏 %d，尺寸异常 %d，完全重复 %d，近似重复组 %d",
                report["files_total"], report["valid_total"], report["corrupted"],
                report["abnormal_size"], report["exact_duplicate"], report["near_duplicate_groups"])

    frame = group_stratified_split(records, ratios=(0.6, 0.2, 0.2), seed=seed)
    frame["path"] = [relative_to_root(p, ROOT) for p in frame["path"]]

    leakage = check_split_leakage(frame)
    if leakage["duplicated_files_across_splits"] or leakage["groups_across_splits"]:
        raise RuntimeError(f"划分存在泄漏: {leakage}")

    class_names = sorted(frame["class_name"].unique().tolist())
    class_map = {name: idx for idx, name in enumerate(class_names)}
    frame["label"] = frame["class_name"].map(class_map)
    frame = frame.sort_values(["class_name", "split", "path"]).reset_index(drop=True)

    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(data_dir / "splits.csv", index=False, encoding="utf-8")
    save_json(class_map, data_dir / "class_map.json")

    summary = split_summary(frame)
    save_json({"clean_report": report, "split_summary": summary,
               "leakage_check": leakage, "seed": seed}, data_dir / "data_report.json")

    logger.info("类别数 %d，样本数 %d，训练/验证/测试 = %d/%d/%d", len(class_names), len(frame),
                summary["per_split"].get("train", 0), summary["per_split"].get("val", 0),
                summary["per_split"].get("test", 0))
    logger.info("类别映射: %s", class_map)

    rows = ["| 类别 | 索引 | 训练集 | 验证集 | 测试集 | 合计 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in class_names:
        counts = summary["per_class"].get(name, {})
        total = sum(int(counts.get(k, 0)) for k in ("train", "val", "test"))
        rows.append(f"| {name} | {class_map[name]} | {counts.get('train', 0)} | "
                    f"{counts.get('val', 0)} | {counts.get('test', 0)} | {total} |")
    table = "\n".join(rows)
    (data_dir / "split_table.md").write_text(table + "\n", encoding="utf-8")
    print(table)

    cfg["model"]["num_classes"] = len(class_names)
    logger.info("注意：类别数为 %d，请确认配置文件 model.num_classes 与之一致", len(class_names))
    print(f"\n划分清单: {data_dir / 'splits.csv'}\n类别映射: {data_dir / 'class_map.json'}")


if __name__ == "__main__":
    main()
