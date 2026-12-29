"""下载 ImageNet 预训练权重（ResNet18），供手写网络做迁移学习。

权重来源：torchvision 官方发布的 resnet18-f37072fd.pth（BSD-3-Clause 许可）。
本项目仅把该 state_dict 载入自行定义的 ResNet18 结构，不使用任何高层模型接口。
支持断点续传与自动重试，网络较差时重复运行即可。
"""
from __future__ import annotations

import hashlib
import time
import urllib.request
from pathlib import Path

URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
OUT = Path(__file__).resolve().parents[1] / "weights" / "resnet18_imagenet.pth"


def download(url: str, target: Path, retries: int = 8, chunk: int = 1 << 20) -> None:
    """分块下载，失败时按已有字节数续传。"""
    part = target.with_suffix(".part")
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response, part.open("ab") as handle:
                while True:
                    data = response.read(chunk)
                    if not data:
                        break
                    handle.write(data)
                total = part.stat().st_size
            if total > 40 * 1024 * 1024:
                part.replace(target)
                return
            print(f"[{attempt + 1}/{retries}] 下载不完整（{total / 1e6:.1f} MB），继续重试")
        except Exception as exc:
            print(f"[{attempt + 1}/{retries}] 中断：{type(exc).__name__}")
            time.sleep(2)
    raise SystemExit("预训练权重下载失败，请稍后重试或手动下载后放到 weights/ 目录")


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and OUT.stat().st_size > 40 * 1024 * 1024:
        print(f"权重已存在: {OUT}（{OUT.stat().st_size / 1e6:.1f} MB）")
    else:
        print(f"正在下载 {URL}")
        download(URL, OUT)
        print(f"已保存: {OUT}（{OUT.stat().st_size / 1e6:.1f} MB）")

    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"SHA256: {digest}")


if __name__ == "__main__":
    main()
