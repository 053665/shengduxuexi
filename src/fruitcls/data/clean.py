"""数据清洗模块。

功能
----
1. 扫描按类别分目录的原始图像；
2. 检测损坏文件、色彩模式异常与尺寸异常样本；
3. 计算 SHA256 检出完全重复图像；
4. 计算 pHash 并聚类，得到近似重复图像组（同一原始画面及其变体），
   后续划分时整组进入同一集合，避免训练集与测试集之间发生泄漏。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

# 允许读取截断的 JPEG，避免个别损坏文件直接抛出异常
ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_SIDE = 64          # 短边小于该值视为尺寸异常
MAX_SIDE = 8000        # 长边大于该值视为尺寸异常


@dataclass
class ImageRecord:
    """单张图像的清洗记录。"""

    path: str
    class_name: str
    width: int = 0
    height: int = 0
    mode: str = ""
    sha256: str = ""
    phash: int = 0
    group_id: int = -1
    status: str = "ok"          # ok | corrupted | abnormal_size
    note: str = ""

    @property
    def size_key(self) -> str:
        return f"{self.width}x{self.height}"


def list_class_dirs(raw_dir: str | Path) -> dict[str, list[Path]]:
    """返回 {类别名: [图像路径, ...]}，跳过空目录与非图像文件。"""
    root = Path(raw_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"原始数据目录不存在: {root}")
    table: dict[str, list[Path]] = {}
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if files:
            table[cls_dir.name] = files
    if not table:
        raise RuntimeError(f"{root} 下没有找到任何类别子目录或图像文件")
    return table


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dct_matrix(n: int) -> np.ndarray:
    """生成正交 DCT-II 变换矩阵。"""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    mat = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    mat[0, :] /= np.sqrt(2.0)
    return mat


_DCT32 = _dct_matrix(32)


def phash_of(path: Path, hash_size: int = 8) -> int:
    """计算 64 位感知哈希（pHash）：灰度缩放 32×32 → DCT → 取左上低频 → 与中位数比较。"""
    with Image.open(path) as img:
        gray = img.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        arr = np.asarray(gray, dtype=np.float64)
    dct = _DCT32 @ arr @ _DCT32.T
    low = dct[:hash_size, :hash_size].flatten()
    threshold = np.median(low[1:])          # 忽略直流分量
    bits = (low > threshold).astype(np.uint8)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    return int(a ^ b).bit_count()


def cluster_by_phash(records: list[ImageRecord], threshold: int = 6) -> int:
    """按汉明距离聚类近似重复图像，返回簇数量。

    采用并查集：距离不超过 threshold 的两张图像归入同一组，
    组号写入 ``record.group_id``。
    """
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    hashes = [r.phash for r in records]
    for i in range(n):
        hi = hashes[i]
        for j in range(i + 1, n):
            if hamming(hi, hashes[j]) <= threshold:
                union(i, j)

    roots = {}
    for i in range(n):
        root = find(i)
        if root not in roots:
            roots[root] = len(roots)
        records[i].group_id = roots[root]
    return len(roots)


def scan_dataset(raw_dir: str | Path, phash_threshold: int = 6) -> tuple[list[ImageRecord], dict]:
    """扫描原始数据集并返回清洗记录与统计报告。

    处理逻辑
    --------
    - 无法解码的图像标记为 corrupted 并从后续流程剔除；
    - 短边 < MIN_SIDE 或长边 > MAX_SIDE 的图像标记为 abnormal_size 并剔除；
    - SHA256 相同的图像视为完全重复，仅保留排序后的第一张；
    - 剩余图像按 pHash 聚类，得到近似重复组号。
    """
    table = list_class_dirs(raw_dir)
    records: list[ImageRecord] = []

    for class_name, files in table.items():
        for path in files:
            rec = ImageRecord(path=str(path).replace("\\", "/"), class_name=class_name)
            try:
                with Image.open(path) as img:
                    img.verify()                     # 校验文件完整性
                with Image.open(path) as img:
                    img.load()
                    rec.width, rec.height = img.size
                    rec.mode = img.mode
                    if img.mode != "RGB":
                        rec.note = f"色彩模式 {img.mode}，读取时统一转换为 RGB"
            except Exception as exc:
                rec.status = "corrupted"
                rec.note = f"{type(exc).__name__}: {exc}"
                records.append(rec)
                continue

            if min(rec.width, rec.height) < MIN_SIDE or max(rec.width, rec.height) > MAX_SIDE:
                rec.status = "abnormal_size"
                rec.note = f"尺寸异常 {rec.size_key}（短边阈值 {MIN_SIDE}，长边阈值 {MAX_SIDE}）"
                records.append(rec)
                continue

            rec.sha256 = sha256_of(path)
            records.append(rec)

    # 完全重复：同一 SHA256 只保留第一张
    seen: dict[str, str] = {}
    for rec in records:
        if rec.status != "ok":
            continue
        if rec.sha256 in seen:
            rec.status = "exact_duplicate"
            rec.note = f"与 {seen[rec.sha256]} 的 SHA256 完全一致"
        else:
            seen[rec.sha256] = rec.path

    valid = [r for r in records if r.status == "ok"]
    for rec in valid:
        rec.phash = phash_of(Path(rec.path))
    group_count = cluster_by_phash(valid, threshold=phash_threshold)

    sizes = sorted({(r.width, r.height) for r in valid})
    report = {
        "raw_dir": str(raw_dir),
        "num_classes": len(table),
        "files_total": len(records),
        "valid_total": len(valid),
        "corrupted": sum(r.status == "corrupted" for r in records),
        "abnormal_size": sum(r.status == "abnormal_size" for r in records),
        "exact_duplicate": sum(r.status == "exact_duplicate" for r in records),
        "near_duplicate_groups": group_count,
        "phash_threshold": phash_threshold,
        "unique_sizes": len(sizes),
        "min_side": int(min(min(r.width, r.height) for r in valid)) if valid else 0,
        "max_side": int(max(max(r.width, r.height) for r in valid)) if valid else 0,
        "per_class_valid": {c: sum(r.class_name == c and r.status == "ok" for r in records) for c in table},
    }
    return records, report
