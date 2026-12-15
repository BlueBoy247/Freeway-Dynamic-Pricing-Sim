"""模組 0：資料擷取。

依 config 的研究期間下載下列資料到 data/raw/ 與 data/external/：

- ETC 門架主檔（motc20/ETag.xml）→ data/external/gantries.parquet
- TDCS M03A / M05A / M08A → data/raw/tdcs/<資料集>/YYYYMMDD.parquet（只保留 fetch.keep_gantry_prefixes 的門架）
- TDCS M06A → data/raw/m06a_corridor/YYYYMMDD.parquet（只保留經過廊道門架的旅次，原始壓縮檔處理後刪除）
- 一分鐘事件快照（motc20/LiveEvents）→ data/raw/events/YYYYMMDD.parquet（依 EventID 去重）
- TDX 公路客運與鐵路車站 → data/external/tdx/<name>.json（需在 .env 設定 TDX 金鑰）
- CWA 測站清單 → data/external/cwa_stations.parquet（需在 .env 設定 CWA 金鑰）
- 氣象逐時觀測（CODiS 網頁背後的 API，按月請求）→ data/raw/weather/<站號>_<起>_<迄>.parquet

TDCS 有兩種檔案格式：較舊的日期為每日一個 tar.gz，最近的日期則是每日一個資料夾、內含逐時（或每 5 分鐘）的 CSV。
本程式會先試 tar.gz，若不存在再改抓資料夾內的個別檔案。

用法：
    python src/00_fetch_data.py --date 2026-11-10              # 測試單日
    python src/00_fetch_data.py                                # 依 config 的 study_period 全部下載
    python src/00_fetch_data.py --start 2026-09-01 --end 2026-09-07 --only tdcs events
    python src/00_fetch_data.py --did-extension                # 模組 05 擴充樣本（只抓 M06A）
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import os
import shutil
import tarfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from dotenv import load_dotenv
from tqdm import tqdm

from common import (
    DATA_EXTERNAL,
    DATA_RAW,
    ROOT,
    corridor_gantry_ids,
    date_range,
    did_extension_days,
    load_config,
    setup_logging,
)

log = setup_logging("fetch", DATA_RAW / "fetch.log")

TMP_DIR: Path = DATA_RAW / "_tmp"
MANIFEST_PATH: Path = DATA_RAW / "manifest.json"
TIME_FORMATS_MIN = "['%Y-%m-%d %H:%M', '%Y/%m/%d %H:%M']"
TIME_FORMATS_SEC = "['%Y-%m-%d %H:%M:%S', '%Y/%m/%d %H:%M:%S']"

# TDCS 原始 CSV（無標頭）的欄位定義
TDCS_COLUMNS: dict[str, dict[str, str]] = {
    "M03A": {"TimeStamp": "VARCHAR", "GantryID": "VARCHAR", "Direction": "VARCHAR",
             "VehicleType": "SMALLINT", "Volume": "INTEGER"},
    "M05A": {"TimeInterval": "VARCHAR", "GantryFrom": "VARCHAR", "GantryTo": "VARCHAR",
             "VehicleType": "SMALLINT", "SpaceMeanSpeed": "INTEGER", "Volume": "INTEGER"},
    "M06A": {"VehicleType": "SMALLINT", "DetectionTime_O": "VARCHAR", "GantryID_O": "VARCHAR",
             "DetectionTime_D": "VARCHAR", "GantryID_D": "VARCHAR", "TripLength": "DOUBLE",
             "TripEnd": "VARCHAR", "TripInformation": "VARCHAR"},
    "M08A": {"TimeInterval": "VARCHAR", "GantryFrom": "VARCHAR", "GantryTo": "VARCHAR",
             "VehicleType": "SMALLINT", "TrafficVolume": "INTEGER"},
}
# 每日預期的檔案數（M06A 逐時；其餘每 5 分鐘）
EXPECTED_FILES: dict[str, int] = {"M03A": 288, "M05A": 288, "M06A": 24, "M08A": 288}
PRECIP_TRACE = -9.8  # CWA 雨量欄位的「雨跡」代碼


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
class Downloader:
    """具重試機制的 HTTP 下載器（requests.Session 可跨執行緒共用連線池）。"""

    def __init__(self, timeout: int, retries: int, workers: int) -> None:
        self.timeout = timeout
        self.retries = retries
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
        self.session.mount("https://", adapter)
        self.session.headers["User-Agent"] = "freeway-pricing-sim-research/0.1"

    def get(self, url: str, **kwargs: Any) -> requests.Response | None:
        """GET；404 回傳 None，其他錯誤重試，最後仍失敗則拋出例外。"""
        for attempt in range(1, self.retries + 1):
            try:
                resp = self.session.get(url, timeout=self.timeout, **kwargs)
                if resp.status_code == 404:
                    return None
                resp.raise_for_status()
                return resp
            except requests.RequestException as exc:
                if attempt == self.retries:
                    raise
                wait = 2 ** attempt
                log.warning("下載失敗（第 %d 次）%s：%s，%d 秒後重試", attempt, url, exc, wait)
                time.sleep(wait)
        return None

    def download_file(self, url: str, dest: Path) -> bool:
        """串流下載到 dest（先寫 .part 再改名）；檔案不存在（404）回傳 False。"""
        for attempt in range(1, self.retries + 1):
            part = dest.with_suffix(dest.suffix + ".part")
            try:
                with self.session.get(url, timeout=self.timeout, stream=True) as resp:
                    if resp.status_code == 404:
                        return False
                    resp.raise_for_status()
                    with open(part, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=1 << 20):
                            f.write(chunk)
                part.replace(dest)
                return True
            except requests.RequestException as exc:
                part.unlink(missing_ok=True)
                if attempt == self.retries:
                    raise
                wait = 2 ** attempt
                log.warning("下載失敗（第 %d 次）%s：%s，%d 秒後重試", attempt, url, exc, wait)
                time.sleep(wait)
        return False


class Manifest:
    """記錄每個資料集、每一天的處理狀態，寫入 data/raw/manifest.json。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, Any] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )

    def update(self, key: str, **info: Any) -> None:
        self.data[key] = {**info, "updated_at": dt.datetime.now().isoformat(timespec="seconds")}
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)


def sql_path(path: Path) -> str:
    """轉成可放進 SQL 字串常值的路徑。"""
    return path.as_posix().replace("'", "''")


def parse_km(text: str | None) -> float | None:
    """將 '84K+500'、'61k+600' 之類的里程字串轉為公里數（84.5）。"""
    if not text:
        return None
    try:
        km, _, m = text.upper().partition("K")
        return float(km) + (float(m.lstrip("+")) / 1000 if m.strip("+") else 0.0)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# ETC 門架主檔
# ---------------------------------------------------------------------------
NS_TRAFFIC = {"t": "http://traffic.transportdata.tw/standard/traffic/schema/"}


def fetch_etag(cfg: dict[str, Any], dl: Downloader) -> None:
    """下載 ETag.xml 並轉成 gantries.parquet，同時檢查 config 中的廊道門架是否存在。"""
    DATA_EXTERNAL.mkdir(parents=True, exist_ok=True)
    xml_path = DATA_EXTERNAL / "etag.xml"
    if not dl.download_file(cfg["sources"]["etag_xml"], xml_path):
        raise RuntimeError("找不到 ETag.xml")

    root = ET.parse(xml_path).getroot()
    link_version = root.findtext("t:LinkVersion", namespaces=NS_TRAFFIC)
    rows: list[dict[str, Any]] = []
    for e in root.iterfind(".//t:ETag", NS_TRAFFIC):
        def text(tag: str) -> str | None:
            return e.findtext(f"t:{tag}", namespaces=NS_TRAFFIC)

        lon, lat = text("PositionLon"), text("PositionLat")
        rows.append({
            "gantry_id": text("ETagGantryID"),
            "road_id": text("RoadID"),
            "road_name": text("RoadName"),
            "direction": text("RoadDirection"),
            "km": parse_km(text("LocationMile")),
            "lon": float(lon) if lon else None,
            "lat": float(lat) if lat else None,
            "section_start": text("RoadSection/t:Start"),
            "section_end": text("RoadSection/t:End"),
            "link_id": text("LinkID"),
            "location_type": text("LocationType"),
            "link_version": link_version,
        })
    pq.write_table(pa.Table.from_pylist(rows), DATA_EXTERNAL / "gantries.parquet")
    log.info("門架主檔：%d 個門架（LinkVersion %s）", len(rows), link_version)

    known = {r["gantry_id"] for r in rows}
    missing = [g for g in corridor_gantry_ids(cfg) if g not in known]
    if missing:
        log.warning("config 中的廊道門架不在 ETag.xml 內：%s", missing)


# ---------------------------------------------------------------------------
# TDCS（M03A / M05A / M06A / M08A）
# ---------------------------------------------------------------------------
def safe_extract_csvs(tar_path: Path, dest: Path) -> list[Path]:
    """只取出 tar 中的一般 CSV 檔，並以檔名（去除目錄）存放，避免路徑穿越。"""
    out: list[Path] = []
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if not member.isfile() or not name.endswith((".csv", ".csv.gz")):
                continue
            src = tar.extractfile(member)
            if src is None:
                continue
            target = dest / name
            with src, open(target, "wb") as f:
                shutil.copyfileobj(src, f)
            out.append(target)
    return sorted(out)


def download_tdcs_day(dataset: str, day: dt.date, workdir: Path, cfg: dict[str, Any],
                      dl: Downloader) -> tuple[list[Path], str]:
    """取得某資料集某日的所有 CSV，回傳（檔案清單, 來源格式 tar|folder）。"""
    base = cfg["sources"]["tdcs_base"]
    ymd = day.strftime("%Y%m%d")
    tar_path = workdir / f"{dataset}_{ymd}.tar.gz"
    if dl.download_file(f"{base}/{dataset}/{dataset}_{ymd}.tar.gz", tar_path):
        files = safe_extract_csvs(tar_path, workdir)
        tar_path.unlink()
        return files, "tar"

    # 資料夾格式：檔名可由時間推得，不需逐一解析目錄頁
    step = 60 if dataset == "M06A" else 5
    names = [
        (f"{m // 60:02d}", f"TDCS_{dataset}_{ymd}_{m // 60:02d}{m % 60:02d}00.csv")
        for m in range(0, 24 * 60, step)
    ]

    def fetch_one(hour: str, name: str) -> Path | None:
        target = workdir / name
        ok = dl.download_file(f"{base}/{dataset}/{ymd}/{hour}/{name}", target)
        return target if ok else None

    files: list[Path] = []
    with ThreadPoolExecutor(max_workers=cfg["fetch"]["workers"]) as pool:
        for fut in as_completed([pool.submit(fetch_one, h, n) for h, n in names]):
            if (p := fut.result()) is not None:
                files.append(p)
    return sorted(files), "folder"


def build_tdcs_query(dataset: str, files: list[Path], cfg: dict[str, Any]) -> str:
    """組出讀取原始 CSV、轉型並過濾的 SQL。"""
    file_list = ", ".join(f"'{sql_path(p)}'" for p in files)
    columns = ", ".join(f"'{k}': '{v}'" for k, v in TDCS_COLUMNS[dataset].items())
    src = (f"read_csv([{file_list}], header=false, delim=',', quote='', escape='', "
           f"auto_detect=false, columns={{{columns}}})")
    prefixes = cfg["fetch"]["keep_gantry_prefixes"]

    def prefix_filter(col: str) -> str:
        return "(" + " OR ".join(f"starts_with({col}, '{p}')" for p in prefixes) + ")"

    if dataset == "M03A":
        return (f"SELECT strptime(TimeStamp, {TIME_FORMATS_MIN}) AS TimeStamp, GantryID, Direction, "
                f"VehicleType, Volume FROM {src} WHERE {prefix_filter('GantryID')}")
    if dataset == "M05A":
        return (f"SELECT strptime(TimeInterval, {TIME_FORMATS_MIN}) AS TimeInterval, GantryFrom, "
                f"GantryTo, VehicleType, SpaceMeanSpeed, Volume FROM {src} "
                f"WHERE {prefix_filter('GantryFrom')}")
    if dataset == "M08A":
        return (f"SELECT strptime(TimeInterval, {TIME_FORMATS_MIN}) AS TimeInterval, GantryFrom, "
                f"GantryTo, VehicleType, TrafficVolume FROM {src} "
                f"WHERE {prefix_filter('GantryFrom')} OR {prefix_filter('GantryTo')}")
    if dataset == "M06A":
        pattern = "|".join(corridor_gantry_ids(cfg))
        return (f"SELECT VehicleType, strptime(DetectionTime_O, {TIME_FORMATS_SEC}) AS DetectionTime_O, "
                f"GantryID_O, strptime(DetectionTime_D, {TIME_FORMATS_SEC}) AS DetectionTime_D, "
                f"GantryID_D, TripLength, TripEnd, TripInformation FROM {src} "
                f"WHERE regexp_matches(TripInformation, '{pattern}')")
    raise ValueError(f"未知的資料集：{dataset}")


def process_tdcs_day(dataset: str, day: dt.date, cfg: dict[str, Any], dl: Downloader,
                     manifest: Manifest, force: bool) -> None:
    """下載、過濾並輸出某資料集某日的 parquet。"""
    ymd = day.strftime("%Y%m%d")
    out_dir = DATA_RAW / ("m06a_corridor" if dataset == "M06A" else f"tdcs/{dataset}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{ymd}.parquet"
    key = f"{dataset}/{ymd}"
    if out.exists() and not force:
        log.info("%s 已存在，略過", key)
        return

    workdir = TMP_DIR / f"{dataset}_{ymd}"
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    t0 = time.time()
    try:
        files, fmt = download_tdcs_day(dataset, day, workdir, cfg, dl)
        if not files:
            log.warning("%s 沒有任何檔案", key)
            manifest.update(key, status="missing")
            return
        expected = EXPECTED_FILES[dataset]
        if len(files) < expected:
            log.warning("%s 只有 %d / %d 個檔案", key, len(files), expected)

        tmp_out = out.with_suffix(".parquet.tmp")
        con = duckdb.connect()
        con.execute(f"SET temp_directory = '{sql_path(workdir / 'duckdb_tmp')}'")
        con.execute(f"COPY ({build_tdcs_query(dataset, files, cfg)}) TO '{sql_path(tmp_out)}' "
                    f"(FORMAT parquet, COMPRESSION zstd)")
        rows = con.execute(f"SELECT count(*) FROM read_parquet('{sql_path(tmp_out)}')").fetchone()[0]
        con.close()
        tmp_out.replace(out)
        manifest.update(key, status="ok", rows=rows, files=len(files), expected_files=expected,
                        source=fmt, seconds=round(time.time() - t0, 1))
        log.info("%s 完成：%d 筆（%d 個檔案，%s，%.0f 秒）", key, rows, len(files), fmt,
                 time.time() - t0)
    except Exception as exc:  # 單日失敗不中斷整批下載，記錄後繼續
        log.exception("%s 失敗", key)
        manifest.update(key, status="error", error=str(exc))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 一分鐘事件快照
# ---------------------------------------------------------------------------
def parse_event_snapshot(xml_bytes: bytes, fallback_time: str) -> tuple[str, list[dict[str, Any]]]:
    """解析一份 LiveEventList 快照，回傳（快照時間, 事件清單）。"""
    root = ET.fromstring(xml_bytes)
    snap_time = root.findtext("UpdateTime") or fallback_time
    events: list[dict[str, Any]] = []
    for ev in root.iterfind(".//LiveEvent"):
        loc = ev.find("Location/FreeExpressHighway")

        def lt(tag: str) -> str | None:
            return loc.findtext(tag) if loc is not None else None

        pos = (ev.findtext("Positions") or "").strip()
        lon = lat = None
        if pos.upper().startswith("POINT(") and pos.endswith(")"):
            try:
                lon, lat = (float(x) for x in pos[6:-1].split()[:2])
            except ValueError:
                pass
        events.append({
            "event_id": ev.findtext("EventID"),
            "title": ev.findtext("EventTitle"),
            "description": ev.findtext("Description"),
            "event_type": ev.findtext("EventType"),
            "event_subtype": ev.findtext("EventSubType"),
            "event_step": ev.findtext("EventStep"),
            "effective_time": ev.findtext("EffectiveTime"),
            "publish_time": ev.findtext("PublishTime"),
            "last_update_time": ev.findtext("LastUpdateTime"),
            "road": lt("Road"),
            "direction": lt("Direction"),
            "start_km": parse_km(lt("StartKM")),
            "end_km": parse_km(lt("EndKM")),
            "section_start": lt("SectionStart"),
            "section_end": lt("SectionEnd"),
            "interchange": lt("Interchange"),
            "lon": lon,
            "lat": lat,
            "severity": ev.findtext("Impact/Severity"),
            "block_way": ev.findtext("Impact/BlockWay"),
            "blocked_lanes": ev.findtext("Impact/BlockedLanes"),
            "impact_description": ev.findtext("Impact/Description"),
            "source": ev.findtext("Source"),
        })
    return snap_time, events


def process_events_day(day: dt.date, cfg: dict[str, Any], dl: Downloader, manifest: Manifest,
                       force: bool) -> None:
    """下載某日所有事件快照，依 EventID 合併為事件表（含首次／最後出現時間）。"""
    ymd = day.strftime("%Y%m%d")
    out_dir = DATA_RAW / "events"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{ymd}.parquet"
    key = f"events/{ymd}"
    if out.exists() and not force:
        log.info("%s 已存在，略過", key)
        return

    base = cfg["sources"]["live_events_base"]
    step = int(cfg["fetch"]["live_events_step_min"])
    minutes = range(0, 24 * 60, step)
    t0 = time.time()

    def fetch_one(m: int) -> tuple[str, list[dict[str, Any]]] | None:
        hhmm = f"{m // 60:02d}{m % 60:02d}"
        resp = dl.get(f"{base}/{ymd}/LiveEventList_{hhmm}.xml.gz")
        if resp is None:
            return None
        content = resp.content
        if content[:2] == b"\x1f\x8b":  # 伺服器未自動解壓時自行解壓
            content = gzip.decompress(content)
        return parse_event_snapshot(content, f"{day.isoformat()}T{hhmm[:2]}:{hhmm[2:]}:00+08:00")

    merged: dict[str, dict[str, Any]] = {}
    n_snapshots = 0
    try:
        with ThreadPoolExecutor(max_workers=cfg["fetch"]["workers"]) as pool:
            futures = [pool.submit(fetch_one, m) for m in minutes]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=key, leave=False,
                            ascii=True):
                result = fut.result()
                if result is None:
                    continue
                n_snapshots += 1
                snap_time, events = result
                for ev in events:
                    rec = merged.get(ev["event_id"])
                    if rec is None:
                        merged[ev["event_id"]] = {**ev, "first_seen": snap_time,
                                                  "last_seen": snap_time, "n_snapshots": 1}
                        continue
                    rec["n_snapshots"] += 1
                    rec["first_seen"] = min(rec["first_seen"], snap_time)
                    if snap_time >= rec["last_seen"]:  # 以最新一次快照的內容為準
                        rec.update(ev)
                        rec["last_seen"] = snap_time
    except Exception as exc:
        log.exception("%s 失敗", key)
        manifest.update(key, status="error", error=str(exc))
        return

    if n_snapshots == 0:
        log.warning("%s 沒有任何快照", key)
        manifest.update(key, status="missing")
        return
    table = pa.Table.from_pylist(list(merged.values()))
    pq.write_table(table, out, compression="zstd")
    manifest.update(key, status="ok", rows=table.num_rows, snapshots=n_snapshots,
                    expected_snapshots=len(minutes), seconds=round(time.time() - t0, 1))
    log.info("%s 完成：%d 個事件（%d / %d 份快照，%.0f 秒）", key, table.num_rows, n_snapshots,
             len(minutes), time.time() - t0)


# ---------------------------------------------------------------------------
# TDX（公路客運、鐵路車站）
# ---------------------------------------------------------------------------
def fetch_tdx(cfg: dict[str, Any], dl: Downloader) -> None:
    """以 client credentials 取得 token 後下載各端點 JSON。未設定金鑰則略過。"""
    load_dotenv(ROOT / ".env")
    client_id, secret = os.getenv("TDX_CLIENT_ID"), os.getenv("TDX_CLIENT_SECRET")
    if not client_id or not secret or client_id.startswith("your_"):
        log.warning("未設定 TDX_CLIENT_ID / TDX_CLIENT_SECRET（.env），略過 TDX 下載")
        return

    resp = dl.session.post(
        cfg["sources"]["tdx_auth"],
        data={"grant_type": "client_credentials", "client_id": client_id, "client_secret": secret},
        timeout=dl.timeout,
    )
    resp.raise_for_status()
    headers = {"Authorization": f"Bearer {resp.json()['access_token']}"}

    out_dir = DATA_EXTERNAL / "tdx"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, path in cfg["sources"]["tdx_endpoints"].items():
        url = f"{cfg['sources']['tdx_base']}/{path}"
        for attempt in range(1, dl.retries + 1):
            r = dl.session.get(url, params={"$format": "JSON"}, headers=headers, timeout=dl.timeout)
            if r.status_code == 429 and attempt < dl.retries:  # 流量限制
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            break
        (out_dir / f"{name}.json").write_bytes(r.content)
        log.info("TDX %s 完成（%.1f MB）", name, len(r.content) / 1e6)


# ---------------------------------------------------------------------------
# 氣象：測站清單（CWA API）與逐時觀測（CODiS API）
# ---------------------------------------------------------------------------
def fetch_cwa_stations(cfg: dict[str, Any], dl: Downloader) -> None:
    """以 CWA 開放資料 API 下載測站基本資料（局屬站 + 自動站），輸出 cwa_stations.parquet。"""
    load_dotenv(ROOT / ".env")
    key = os.getenv("CWA_API_KEY")
    if not key or key.startswith("your_"):
        log.warning("未設定 CWA_API_KEY（.env），略過測站清單下載")
        return

    rows: list[dict[str, Any]] = []
    for dataset, kind in cfg["sources"]["cwa_station_datasets"].items():
        resp = dl.get(f"{cfg['sources']['cwa_base']}/{dataset}",
                      params={"Authorization": key, "format": "JSON"})
        if resp is None:
            log.warning("CWA 資料集 %s 不存在", dataset)
            continue
        records = resp.json()["records"]
        for s in records.get("data", records)["stationStatus"]["station"]:
            if s.get("status") not in (None, "現存測站"):
                continue
            try:
                lat, lon = float(s["StationLatitude"]), float(s["StationLongitude"])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append({"station_id": s["StationID"], "station_name": s["StationName"],
                         "kind": kind, "county": s.get("CountyName"), "lon": lon, "lat": lat,
                         "location": s.get("Location")})
    if rows:
        pq.write_table(pa.Table.from_pylist(rows), DATA_EXTERNAL / "cwa_stations.parquet")
        log.info("CWA 測站清單：%d 站", len(rows))


def codis_station_type(station_id: str) -> str:
    """CODiS API 的測站類型參數：局屬站 46xxxx → cwb；自動站 C0xxxx / C1xxxx → auto_C0 / auto_C1。"""
    if station_id.startswith("46"):
        return "cwb"
    return f"auto_{station_id[:2]}"


def _obs_value(rec: dict[str, Any], field: str, sub: str) -> float | None:
    """取出 CODiS 觀測值；負值為 CWA 的特殊代碼（如微量、儀器故障），一律視為缺值。"""
    value = (rec.get(field) or {}).get(sub)
    return float(value) if isinstance(value, (int, float)) and value >= 0 else None


def fetch_weather(cfg: dict[str, Any], days: list[dt.date], dl: Downloader, manifest: Manifest,
                  force: bool) -> None:
    """從 CODiS 網頁背後的 API 下載測站逐時觀測（按月請求），每站輸出一個 parquet。

    註：此 API 是 CODiS 網頁使用的非正式介面，若日後改版失效，可改至
    https://codis.cwa.gov.tw/StationData 手動下載 CSV。
    """
    out_dir = DATA_RAW / "weather"
    out_dir.mkdir(parents=True, exist_ok=True)
    start, end = days[0], days[-1]
    months: list[tuple[dt.date, dt.date]] = []
    cursor = start
    while cursor <= end:
        next_month = (cursor.replace(day=1) + dt.timedelta(days=32)).replace(day=1)
        months.append((cursor, min(end, next_month - dt.timedelta(days=1))))
        cursor = next_month

    for st in cfg["weather_stations"]:
        sid = st["id"]
        out = out_dir / f"{sid}_{start:%Y%m%d}_{end:%Y%m%d}.parquet"
        key = f"weather/{sid}/{start:%Y%m%d}-{end:%Y%m%d}"
        if out.exists() and not force:
            log.info("%s 已存在，略過", key)
            continue
        rows: list[dict[str, Any]] = []
        try:
            for m_start, m_end in months:
                resp = dl.session.post(cfg["sources"]["codis_api"], timeout=dl.timeout, data={
                    "date": f"{m_start}T00:00:00.000+08:00", "type": "report_date",
                    "stn_ID": sid, "stn_type": codis_station_type(sid), "more": "",
                    "start": f"{m_start}T00:00:00", "end": f"{m_end}T23:59:59", "item": "",
                })
                resp.raise_for_status()
                for block in resp.json().get("data") or []:
                    for rec in block.get("dts", []):
                        # 每筆代表「該時刻之前一小時」；24 時以 23:59 表示，轉為隔日 00:00
                        t = dt.datetime.fromisoformat(rec["DataTime"])
                        if t.minute == 59:
                            t += dt.timedelta(minutes=1)
                        precip_raw = (rec.get("Precipitation") or {}).get("Accumulation")
                        rows.append({
                            "station_id": sid,
                            "obs_hour_end": t,
                            # CWA 慣例：-9.8 為雨跡（< 0.1 mm）→ 視為 0 並標記；-999.x 等為缺值
                            "precip_mm": 0.0 if precip_raw == PRECIP_TRACE
                            else _obs_value(rec, "Precipitation", "Accumulation"),
                            "precip_trace": precip_raw == PRECIP_TRACE,
                            "precip_raw": precip_raw,
                            "temperature_c": _obs_value(rec, "AirTemperature", "Instantaneous"),
                            "relative_humidity": _obs_value(rec, "RelativeHumidity", "Instantaneous"),
                            "wind_speed_ms": _obs_value(rec, "WindSpeed", "Mean"),
                            "visibility_km": _obs_value(rec, "Visibility", "Instantaneous"),
                        })
                time.sleep(1)  # 對非正式 API 保持禮貌的請求間隔
        except Exception as exc:
            log.exception("%s 失敗", key)
            manifest.update(key, status="error", error=str(exc))
            continue
        expected = len(days) * 24
        if not rows:
            log.warning("%s 沒有資料", key)
            manifest.update(key, status="missing")
            continue
        pq.write_table(pa.Table.from_pylist(rows), out, compression="zstd")
        manifest.update(key, status="ok", rows=len(rows), expected_rows=expected)
        log.info("%s(%s) 完成：%d / %d 小時", st["name"], sid, len(rows), expected)


# ---------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------
def parse_args(cfg: dict[str, Any]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="模組 0：資料擷取")
    p.add_argument("--date", type=dt.date.fromisoformat, help="只處理單日（YYYY-MM-DD）")
    p.add_argument("--start", type=dt.date.fromisoformat,
                   default=dt.date.fromisoformat(cfg["study_period"]["start"]))
    p.add_argument("--end", type=dt.date.fromisoformat,
                   default=dt.date.fromisoformat(cfg["study_period"]["end"]))
    items = ["etag", "tdcs", "events", "tdx", "cwa", "weather"]
    p.add_argument("--only", nargs="+", choices=items, default=items, help="只執行指定項目")
    p.add_argument("--datasets", nargs="+", choices=list(TDCS_COLUMNS),
                   default=cfg["fetch"]["tdcs_datasets"], help="TDCS 資料集")
    p.add_argument("--force", action="store_true", help="已存在的輸出也重新下載")
    p.add_argument("--did-extension", action="store_true",
                   help="只下載模組 05 彈性擴充樣本的 M06A（config did.extension 的週末與事件日）")
    return p.parse_args()


def main() -> None:
    cfg = load_config()
    args = parse_args(cfg)
    days = [args.date] if args.date else date_range(args.start, args.end)
    if args.did_extension:
        days = did_extension_days(cfg)
        args.only, args.datasets = ["tdcs"], ["M06A"]
    fc = cfg["fetch"]
    dl = Downloader(timeout=fc["timeout_sec"], retries=fc["retries"], workers=fc["workers"])
    manifest = Manifest(MANIFEST_PATH)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    log.info("處理期間：%s ~ %s（%d 天），項目：%s", days[0], days[-1], len(days), args.only)

    if "etag" in args.only:
        fetch_etag(cfg, dl)
    if "tdcs" in args.only:
        for day in days:
            for dataset in args.datasets:
                process_tdcs_day(dataset, day, cfg, dl, manifest, args.force)
    if "events" in args.only:
        earliest = dt.date(2025, 6, 1)
        for day in days:
            if day < earliest:
                log.warning("事件資料自 %s 起才有，略過 %s", earliest, day)
                continue
            process_events_day(day, cfg, dl, manifest, args.force)
    if "tdx" in args.only:
        try:
            fetch_tdx(cfg, dl)
        except Exception:
            log.exception("TDX 下載失敗")
    if "cwa" in args.only:
        try:
            fetch_cwa_stations(cfg, dl)
        except Exception:
            log.exception("CWA 測站清單下載失敗")
    if "weather" in args.only:
        fetch_weather(cfg, days, dl, manifest, args.force)

    shutil.rmtree(TMP_DIR, ignore_errors=True)
    failed = [k for k, v in manifest.data.items() if v.get("status") != "ok"]
    if failed:
        log.warning("有 %d 個項目未成功，詳見 manifest.json：%s", len(failed), failed[:10])
    log.info("完成")


if __name__ == "__main__":
    main()
