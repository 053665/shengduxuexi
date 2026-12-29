"""从 Hugging Face 公开数据集 Ve11ichor/fruit30 下载指定类别的原始图像。

数据集主页: https://huggingface.co/datasets/Ve11ichor/fruit30
许可协议  : Apache-2.0
目录结构  : fruit30_split/{train,val}/<类别名>/<图片文件名>.jpg

本脚本只做下载，不做任何清洗或划分，原始文件保持仓库中的原样，
以保证数据来源可追溯。
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO = "Ve11ichor/fruit30"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
SPLITS = ("train", "val")

# 选定的 15 个水果类别：包含多组外观相近的类别（红/绿苹果、红/白葡萄、
# 西柚/脐橙/砂糖橘、柠檬/脐橙），便于后续误差分析。
DEFAULT_CLASSES = [
    "apple - green",
    "apple - red",
    "banana",
    "cherry",
    "red grape",
    "white grape",
    "grapefruit",
    "navel orange",
    "sugar mandarin",
    "kiwi fruit",
    "lemon",
    "mango",
    "pear",
    "strawberry",
    "watermelon",
]


def list_remote_classes() -> dict[str, dict[str, list[str]]]:
    """读取仓库文件清单，返回 {类别: {split: [文件名, ...]}}。"""
    url = f"https://huggingface.co/api/datasets/{REPO}"
    meta = json.loads(urllib.request.urlopen(url, timeout=60).read())
    table: dict[str, dict[str, list[str]]] = {}
    for item in meta["siblings"]:
        parts = item["rfilename"].split("/")
        if len(parts) != 4 or parts[0] != "fruit30_split":
            continue
        _, split, cls, name = parts
        if split in SPLITS:
            table.setdefault(cls, {}).setdefault(split, []).append(name)
    return table


def fetch(rel_path: str, dst: Path, retries: int = 3) -> tuple[str, bool, str]:
    """下载单个文件；已存在则跳过。返回 (相对路径, 是否成功, 说明)。"""
    if dst.exists() and dst.stat().st_size > 0:
        return rel_path, True, "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE}/{urllib.parse.quote(rel_path)}"
    last_error = ""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=180) as resp:
                data = resp.read()
            tmp = dst.with_suffix(dst.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dst)
            return rel_path, True, "ok"
        except Exception as exc:  # 网络异常时重试，仍失败则记录
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(1 + attempt)
    return rel_path, False, last_error


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw", help="原始图像输出目录")
    ap.add_argument("--classes", nargs="*", default=None, help="只下载这些类别，缺省为预设的 15 类")
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()

    table = list_remote_classes()
    chosen = args.classes or DEFAULT_CLASSES
    missing = [c for c in chosen if c not in table]
    if missing:
        raise SystemExit(f"数据集中不存在以下类别: {missing}")

    out_root = Path(args.out)
    tasks = []
    for cls in chosen:
        for split in SPLITS:
            for name in table[cls].get(split, []):
                rel = f"fruit30_split/{split}/{cls}/{name}"
                tasks.append((rel, out_root / cls / f"{split}__{name}"))

    print(f"待下载 {len(tasks)} 个文件，类别数 {len(chosen)}")
    ok = 0
    failed = []
    with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for rel, success, msg in pool.map(lambda t: fetch(*t), tasks):
            if success:
                ok += 1
            else:
                failed.append((rel, msg))
    print(f"完成: 成功 {ok} / {len(tasks)}")
    if failed:
        print("失败清单:")
        for rel, msg in failed[:20]:
            print(" ", rel, msg)

    manifest = out_root / "_download_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "repo": REPO,
                "url": f"https://huggingface.co/datasets/{REPO}",
                "license": "Apache-2.0",
                "classes": chosen,
                "files": len(tasks),
                "ok": ok,
                "failed": failed,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("清单已写入", manifest)


if __name__ == "__main__":
    main()
