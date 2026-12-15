"""各模組共用的路徑、設定檔讀取與 logging 工具。"""

from __future__ import annotations

import datetime as dt
import logging
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG_PATH: Path = ROOT / "config" / "corridor_config.yaml"
DATA_RAW: Path = ROOT / "data" / "raw"
DATA_EXTERNAL: Path = ROOT / "data" / "external"
DATA_PROCESSED: Path = ROOT / "data" / "processed"
MODELS: Path = ROOT / "models"
FIGURES: Path = ROOT / "reports" / "figures"


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """讀取專案設定檔。"""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def corridor_gantry_ids(cfg: dict[str, Any]) -> list[str]:
    """回傳設定檔中廊道雙向的所有門架 ID。"""
    return [g["id"] for direction in cfg["gantries"].values() for g in direction]


def date_range(start: dt.date, end: dt.date) -> list[dt.date]:
    """回傳 [start, end] 閉區間內的每一天。"""
    return [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]


def setup_logging(name: str, log_file: Path | None = None) -> logging.Logger:
    """設定同時輸出到主控台與檔案的 logger。"""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger(name)
