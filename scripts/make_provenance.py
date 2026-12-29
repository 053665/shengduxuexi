"""生成数据溯源文件：data/provenance.json 与 data/DATA_CARD.md。

目的：让"图像来源 → 标注方式 → 数据划分"三步都可以逐文件追溯、逐条复核：

* 来源：每个文件记录原始 URL（HF 数据集路径）、字节数与 SHA256；
* 标注：说明标签由目录名给出（弱标注），并记录人工抽查方式与已知标注问题；
* 划分：记录划分文件、随机种子、算法（pHash 同源组 + 组级分层 6:2:2）与文件哈希，
  任何人用同一种子重跑 `scripts/prepare_data.py` 都能得到同一份划分。

用法::

    python scripts/make_provenance.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.parse
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitcls.common import save_json
from fruitcls.config import load_config

REPO = "Ve11ichor/fruit30"
REPO_URL = f"https://huggingface.co/datasets/{REPO}"
BASE_URL = f"{REPO_URL}/resolve/main"
URL_PATTERN = BASE_URL + "/fruit30_split/{split}/{class_name}/{file_name}"


def sha256_of(path: Path) -> str:
    """计算文件的 SHA256（用于内容级追溯与去重核对）。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_source(file_name: str) -> tuple[str, str]:
    """把本地文件名 `train__104.png` 还原成原始划分与原始文件名。"""
    split, name = file_name.split("__", 1)
    return split, name


def build_records(frame: pd.DataFrame) -> list[dict]:
    """逐文件生成溯源记录（来源 URL、字节数、SHA256、同源组、所属集合）。"""
    records = []
    for row in frame.itertuples(index=False):
        path = ROOT / row.path
        source_split, source_name = parse_source(path.name)
        url = URL_PATTERN.format(split=source_split,
                                 class_name=urllib.parse.quote(row.class_name),
                                 file_name=urllib.parse.quote(source_name))
        records.append({
            "path": row.path,
            "class_name": row.class_name,
            "label": int(row.label),
            "split": row.split,
            "group_id": int(row.group_id),
            "source_dataset": REPO,
            "source_split": source_split,
            "source_file": source_name,
            "source_url": url,
            "bytes": path.stat().st_size if path.exists() else None,
            "sha256": sha256_of(path) if path.exists() else None,
        })
    return records


def write_data_card(provenance: dict, out_md: Path) -> None:
    """生成人类可读的数据卡（数据来源、标注方式、划分与复现方式）。"""
    counts = provenance["counts"]
    lines = [
        "# 数据卡（Data Card）",
        "",
        "本文件由 `scripts/make_provenance.py` 自动生成，配合 `data/provenance.json` 使用，"
        "用于逐文件追溯图像来源、标注方式与数据划分。",
        "",
        "## 1. 来源",
        "",
        f"- 数据集：`{provenance['dataset']['repo']}`（Hugging Face Datasets）",
        f"- 主页：{provenance['dataset']['url']}",
        f"- 许可：{provenance['dataset']['license']}",
        f"- 原始文件数：{counts['raw_files']}，清洗后有效 {counts['valid']} 张（剔除完全重复 {counts['exact_duplicate']} 张）",
        f"- 多类目路径规则：`{URL_PATTERN}`",
        "",
        "- 逐文件 URL、字节数、SHA256、同源组号、所属集合见 `data/provenance.json` 的 `files` 字段；"
        "任意一张图都可通过 `source_url` 重新下载，并用 `sha256` 核对内容是否一致。",
        "",
        "## 2. 标注方式",
        "",
        "- 标注类型：**目录式弱标注**，即数据集以 `类别名/文件名` 组织，文件夹名就是类别标签，"
        "未提供像素级标注框或人工二次标注；",
        "- 类别名 → 索引映射固定写入 `data/class_map.json`，训练、评估、推理共用同一份映射；",
        "- 人工核查：通过 `outputs/figures/fig03_class_samples.png` 对 15 类各抽查 4 张（共 60 张），"
        "未发现明显错标；",
        "- 已知问题：数据来自网络采集，同一文件夹内可能混入同科不同品种（如 grapefruit 类含部分柚子图像），"
        "该问题是第 4.5 节误判的主要来源之一，已在报告中说明。",
        "",
        "## 3. 划分",
        "",
        f"- 划分文件：`{provenance['split']['file']}`，SHA256 = `{provenance['split']['sha256']}`",
        f"- 随机种子：{provenance['split']['seed']}，实测比例：训练 {counts['train'] / counts['valid']:.4f} / "
        f"验证 {counts['val'] / counts['valid']:.4f} / 测试 {counts['test'] / counts['valid']:.4f}（目标 6:2:2）",
        f"- 算法：{provenance['split']['algorithm']}",
        f"- 规模：训练 {counts['train']} / 验证 {counts['val']} / 测试 {counts['test']}（合计 {counts['valid']}）",
        "",
        "复核方式（结果应与当前 `data/splits.csv` 完全一致）：",
        "",
        "```bash",
        "python scripts/prepare_data.py      # 重新扫描、去重并按同一 seed 划分",
        "python scripts/audit_isolation.py   # 校验三集合不重叠、同源组不跨集合",
        "```",
        "",
    ]
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成数据溯源文件与数据卡")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--out-json", default="data/provenance.json")
    parser.add_argument("--out-md", default="data/DATA_CARD.md")
    args = parser.parse_args()

    cfg = load_config(args.config)
    split_path = ROOT / cfg["data"]["split_file"]
    if not split_path.exists():
        raise SystemExit(f"划分文件不存在: {split_path}，请先运行 python scripts/prepare_data.py")

    frame = pd.read_csv(split_path)
    report_path = ROOT / "data" / "data_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    clean = report.get("clean_report", {})
    split_summary = report.get("split_summary", {})

    records = build_records(frame)
    counts = {
        "raw_files": clean.get("files_total", len(frame)),
        "valid": clean.get("valid_total", len(frame)),
        "exact_duplicate": clean.get("exact_duplicate", 0),
        "near_duplicate_groups": clean.get("near_duplicate_groups"),
        "train": int((frame["split"] == "train").sum()),
        "val": int((frame["split"] == "val").sum()),
        "test": int((frame["split"] == "test").sum()),
    }
    provenance = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": {
            "repo": REPO,
            "url": REPO_URL,
            "license": "Apache-2.0",
            "citation": "Ve11ichor. fruit30 Dataset. Hugging Face Datasets, https://huggingface.co/datasets/Ve11ichor/fruit30",
        },
        "annotation": {
            "type": "directory-weak-label",
            "description": "文件夹名即类别标签，无边界框/分割标注",
            "manual_check": "每类抽查 4 张，共 60 张，未发现明显错标",
            "known_issue": "部分同科不同品种可能混入同一类（如 grapefruit 类含柚子图像）",
        },
        "download": {
            "manifest": "data/raw/_download_manifest.json",
            "url_pattern": URL_PATTERN,
            "note": "文件名按 <原始划分>__<原文件名> 保存，可据此还原 source_url",
        },
        "split": {
            "file": str(cfg["data"]["split_file"]),
            "sha256": sha256_of(split_path),
            "seed": int(cfg["seed"]),
            "ratios": split_summary.get("ratios", {"train": 0.6, "val": 0.2, "test": 0.2}),
            "algorithm": "pHash(DCT 8x8, 汉明距离<=6) 并查集聚成同源组 → 组级分层贪心分配 6:2:2（同一组只进一个集合）",
            "leakage_check": report.get("leakage_check", {}),
        },
        "counts": counts,
        "class_to_idx": json.loads((ROOT / cfg["data"]["class_map"]).read_text(encoding="utf-8")),
        "files": records,
    }

    save_json(provenance, ROOT / args.out_json)
    write_data_card(provenance, ROOT / args.out_md)
    print(f"已生成 {args.out_json}（{len(records)} 条文件记录）与 {args.out_md}")
    print(f"划分文件 SHA256: {provenance['split']['sha256']}")


if __name__ == "__main__":
    main()
