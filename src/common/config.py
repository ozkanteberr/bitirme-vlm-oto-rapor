"""Ayar dosyalarını okur.

Örnek:
    from src.common.config import load_config
    cfg = load_config("configs/paths.yaml")
    cfg["datasets"]["vrsbench"]  # -> /content/drive/MyDrive/Bitirme/data/VRSBench

YAML içindeki ${anahtar} ifadeleri aynı dosyadaki üst düzey anahtarla doldurulur.
Ortam değişkeni DATA_ROOT tanımlıysa data_root değerinin yerine geçer (yerelde çalışmak için).
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

_VAR = re.compile(r"\$\{([A-Za-z0-9_]+)\}")


def _resolve(value: Any, top: dict) -> Any:
    if isinstance(value, str):
        return _VAR.sub(lambda m: str(top.get(m.group(1), m.group(0))), value)
    if isinstance(value, dict):
        return {k: _resolve(v, top) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v, top) for v in value]
    return value


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if os.environ.get("DATA_ROOT") and "data_root" in cfg:
        cfg["data_root"] = os.environ["DATA_ROOT"]
    return _resolve(cfg, cfg)
