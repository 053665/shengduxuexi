"""测试集隔离审计：用可复核的证据证明测试集未参与训练、选模与调参。

审计项：

1. `data/splits.csv` 中 train / val / test 三集合的文件路径两两不相交；
2. pHash 同源组（`group_id`）不跨集合，即同一原图及其增强副本只出现在一个集合；
3. 训练入口 `scripts/train.py` 只请求 ("train", "val") 两个 DataLoader，
   `src/fruitcls/engine/trainer.py` 中不存在对测试集 loader 的访问；
4. 每个实验的最优轮次由**验证集**准确率决定（`best_val_acc` 等于验证集最高准确率，
   `history` 中不记录任何测试集指标）；
5. 每个实验配置的随机种子与划分文件与当前审计用清单一致，保证"评估用的测试集"
   就是"训练时未接触过的测试集"。

结果写入 `outputs/isolation_report.json`。

用法::

    python scripts/audit_isolation.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitcls.common import save_json
from fruitcls.config import load_config


def check_paths(frame: pd.DataFrame) -> dict:
    """检查三个集合的文件路径是否两两不相交。"""
    sets = {name: set(frame.loc[frame["split"] == name, "path"]) for name in ("train", "val", "test")}
    overlaps = {
        "train∩val": len(sets["train"] & sets["val"]),
        "train∩test": len(sets["train"] & sets["test"]),
        "val∩test": len(sets["val"] & sets["test"]),
    }
    return {
        "name": "三集合文件路径不重叠",
        "passed": all(value == 0 for value in overlaps.values()),
        "detail": {**overlaps, "sizes": {key: len(value) for key, value in sets.items()}},
    }


def check_groups(frame: pd.DataFrame) -> dict:
    """检查同一 pHash 同源组是否只出现在一个集合。"""
    crossing = frame.groupby("group_id")["split"].nunique()
    bad = crossing[crossing > 1]
    return {
        "name": "同源组不跨集合（原图与增强副本不泄漏）",
        "passed": bool(bad.empty),
        "detail": {"groups": int(frame["group_id"].nunique()),
                   "crossing_groups": int(len(bad)),
                   "crossing_ids": [int(item) for item in bad.index[:10]]},
    }


def check_train_entry() -> dict:
    """静态检查训练入口与训练循环是否可能访问测试集。"""
    train_src = (ROOT / "scripts" / "train.py").read_text(encoding="utf-8")
    eval_src = (ROOT / "scripts" / "evaluate.py").read_text(encoding="utf-8")
    trainer_src = (ROOT / "src" / "fruitcls" / "engine" / "trainer.py").read_text(encoding="utf-8")
    facts = {
        "train.py 只构建 train/val": 'splits=("train", "val")' in train_src,
        "train.py 未引用 test loader": 'loaders["test"]' not in train_src,
        "trainer.py 未引用 test loader": 'loaders["test"]' not in trainer_src,
        "evaluate.py 只构建 test": 'splits=("test",)' in eval_src,
    }
    return {
        "name": "训练代码路径不接触测试集",
        "passed": all(facts.values()),
        "detail": facts,
    }


def check_experiments(frame: pd.DataFrame, seed: int, split_file: str) -> tuple[dict, list[dict]]:
    """检查各实验的选模依据、日志字段与所用划分。"""
    exp_root = ROOT / "outputs" / "experiments"
    rows, problems = [], []
    for exp_dir in sorted(p for p in exp_root.iterdir() if (p / "summary.json").exists()):
        summary = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
        history = summary.get("history", [])
        if not history:
            problems.append(f"{exp_dir.name} 缺少训练历史")
            continue
        val_max = max(item["val_acc"] for item in history)
        best_epoch = int(summary["best_epoch"])
        best_val = float(summary["best_val_acc"])
        epoch_ok = abs(float(history[best_epoch - 1]["val_acc"]) - best_val) < 1e-9
        select_ok = abs(val_max - best_val) < 1e-9 and epoch_ok
        test_fields = [key for key in history[0] if "test" in str(key).lower()]
        cfg = load_config(exp_dir / "config.yaml")
        cfg_seed = int(cfg["seed"])
        cfg_split = str(cfg["data"]["split_file"])
        split_ok = cfg_seed == seed and cfg_split == split_file
        if not select_ok:
            problems.append(f"{exp_dir.name} 最优轮次与验证集最高准确率不一致")
        if test_fields:
            problems.append(f"{exp_dir.name} 训练日志包含测试集字段 {test_fields}")
        if not split_ok:
            problems.append(f"{exp_dir.name} 使用的划分/种子与审计清单不一致")
        rows.append({
            "experiment": exp_dir.name,
            "model": summary["model"],
            "best_epoch": best_epoch,
            "best_val_acc": round(best_val, 6),
            "val_acc_max_in_history": round(float(val_max), 6),
            "select_by_val_only": bool(select_ok),
            "train_log_has_test_metric": bool(test_fields),
            "seed": cfg_seed,
            "split_file": cfg_split,
            "split_consistent": bool(split_ok),
            "train_size": summary.get("train_size"),
            "val_size": summary.get("val_size"),
        })
    check = {
        "name": "选模只依据验证集，且各实验划分一致",
        "passed": not problems,
        "detail": {"experiments": len(rows), "problems": problems},
    }
    return check, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="测试集隔离审计")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--out", default="outputs/isolation_report.json")
    parser.add_argument("--no-experiments", action="store_true", help="跳过对已训练实验的检查")
    args = parser.parse_args()

    cfg = load_config(args.config)
    split_path = ROOT / cfg["data"]["split_file"]
    if not split_path.exists():
        raise SystemExit(f"划分文件不存在: {split_path}，请先运行 python scripts/prepare_data.py")
    frame = pd.read_csv(split_path)
    seed = int(cfg["seed"])

    checks = [check_paths(frame), check_groups(frame), check_train_entry()]
    experiments: list[dict] = []
    if not args.no_experiments:
        exp_check, experiments = check_experiments(frame, seed, str(cfg["data"]["split_file"]))
        checks.append(exp_check)

    report = {
        "split_file": str(cfg["data"]["split_file"]),
        "seed": seed,
        "counts": {name: int((frame["split"] == name).sum()) for name in ("train", "val", "test")},
        "checks": checks,
        "all_passed": all(item["passed"] for item in checks),
        "experiments": experiments,
    }
    save_json(report, ROOT / args.out)

    for item in checks:
        print(f"[{'通过' if item['passed'] else '失败'}] {item['name']}")
    print(f"\n{'全部检查通过' if report['all_passed'] else '存在未通过项，请查看'} {args.out}")


if __name__ == "__main__":
    main()
