"""通用工具：随机种子、设备解析、日志、计时、环境信息与 JSON 读写。"""
from __future__ import annotations

import json
import logging
import os
import platform
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """固定 Python / NumPy / PyTorch 的随机源，保证结果可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # 允许 cuDNN 自动搜索卷积算法以提升速度，该设置会记录在实验报告中
    torch.backends.cudnn.benchmark = True


def resolve_device(name: str = "auto") -> torch.device:
    """解析设备字符串；请求 GPU 但不可用时降级为 CPU 而不是直接退出。"""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        print(f"[警告] 请求设备 {name} 不可用（CUDA 不可用），已自动降级为 CPU")
        name = "cpu"
    return torch.device(name)


def get_logger(log_file: Path | str | None = None, name: str = "fruitcls") -> logging.Logger:
    """创建同时输出到控制台与文件的日志器。"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    return logger


def save_json(obj: Any, path: Path | str) -> None:
    """以 UTF-8 保存 JSON，自动创建父目录。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class AverageMeter:
    """滑动累计平均值，用于统计一个 epoch 的平均损失与准确率。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / self.count if self.count else 0.0


@contextmanager
def timer() -> Iterator[dict]:
    """上下文计时器：with timer() as t: ... 之后读取 t["elapsed"]（秒）。"""
    box: dict[str, float] = {"elapsed": 0.0}
    start = time.perf_counter()
    try:
        yield box
    finally:
        box["elapsed"] = time.perf_counter() - start


def human_time(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m{sec:.0f}s"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}h{minutes:02d}m{sec:.0f}s"


def env_info() -> dict:
    """收集运行环境信息，写入实验日志以便复现。"""
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": gpu,
        "cpu": platform.processor() or platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }
