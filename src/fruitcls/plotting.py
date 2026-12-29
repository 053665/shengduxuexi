"""绘图公共设置：中文字体、统一风格与保存辅助。"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")           # 无界面后端，保证在命令行下正常出图
import matplotlib.pyplot as plt
from matplotlib import font_manager

_FONT_CANDIDATES = ("Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC", "DejaVu Sans")
_CONFIGURED = False


def setup_matplotlib() -> str:
    """配置中文字体与统一样式，返回实际使用的字体名。"""
    global _CONFIGURED
    available = {font.name for font in font_manager.fontManager.ttflist}
    chosen = next((name for name in _FONT_CANDIDATES if name in available), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False     # 正确显示负号
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 200
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.labelsize"] = 10
    plt.rcParams["legend.fontsize"] = 9
    _CONFIGURED = True
    return chosen


def save_figure(fig, path: str | Path) -> Path:
    """保存图像并关闭画布。"""
    if not _CONFIGURED:
        setup_matplotlib()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def short_name(name: str) -> str:
    """把类别名转成适合图例显示的短标签。"""
    return name.replace(" - ", "-").replace(" ", "\n")
