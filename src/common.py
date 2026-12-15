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


def segment_sql(cfg: dict[str, Any], length: str = "trip_length", vtype: str = "vehicle_type") -> str:
    """規則分群的 SQL 運算式：重型貨運優先，其餘依旅次長度分短程／中程／長途。"""
    s = cfg["segments"]
    freight = ", ".join(str(v) for v in s["freight_vehicle_types"])
    return (f"CASE WHEN {vtype} IN ({freight}) THEN 'freight' "
            f"WHEN {length} < {s['short_km']} THEN 'short' "
            f"WHEN {length} <= {s['medium_km']} THEN 'medium' ELSE 'long' END")


def sql_path(path: Path) -> str:
    """轉成可放進 SQL 字串常值的路徑。"""
    return path.as_posix().replace("'", "''")


def import_module_file(filename: str, name: str | None = None) -> Any:
    """匯入檔名以數字開頭的模組（例如 07_pricing_sim.py），供 app.py 與測試使用。"""
    import importlib.util

    name = name or "m_" + Path(filename).stem
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
