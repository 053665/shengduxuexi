"""配置加载：YAML 文件 + 命令行 ``key.sub=value`` 覆盖 + 实验配置继承。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import yaml


def _deep_update(base: dict, patch: dict) -> dict:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _set_by_path(cfg: dict, dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    node = cfg
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def load_config(path: str | Path, overrides: Iterable[str] | None = None) -> dict:
    """读取配置。

    Parameters
    ----------
    path : YAML 配置文件路径
    overrides : 形如 ``train.lr=0.0005`` 的覆盖项，值按 YAML 规则解析类型
    """
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}

    # 实验配置支持 ``extends: base.yaml`` 继承基础配置
    parent = cfg.pop("extends", None)
    if parent:
        base = load_config(config_path.parent / parent)
        cfg = _deep_update(base, cfg)

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"覆盖参数格式应为 key=value，收到: {item}")
        key, raw = item.split("=", 1)
        _set_by_path(cfg, key.strip(), yaml.safe_load(raw))

    return cfg


def dump_config(cfg: dict, path: str | Path) -> None:
    """把最终生效的配置存档，保证实验可追溯。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
