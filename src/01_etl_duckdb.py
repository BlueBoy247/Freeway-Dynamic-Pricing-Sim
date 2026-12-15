"""模組 1：資料清洗與特徵工程（DuckDB）。

讀取模組 00 的產出，輸出到 data/processed/：

- gantries.parquet：門架主檔加上路線簡稱、廊道順序與代表長度
- interchanges.parquet：由門架座標推估的交流道大略位置
- calendar.parquet：研究期間每日的星期、週末、連假與費率措施
- corridor_trips.parquet：經過廊道的旅次（一列一趟），含出入口交流道、現行通行費、廊道通行時間與時段
- trip_passes.parquet：旅次通過廊道門架的紀錄（trip_id, gantry_id, pass_ts），供 03／07 重建各族群的門架流量
- od_matrix.parquet：出入口交流道 × 車種 × 日 × 小時的旅次量
- bottleneck_ts.parquet：國 1 主線各門架的 5 分鐘時空表（流量、PCU、車速、降雨、事故、時段）
- events.parquet：跨日合併後的事件表
- data_quality.json：M06A 與 M03A 的門架通過量一致率、缺漏值報表
- did_od_bins.parquet（--did-extension）：模組 05 用的「OD × 日 × 15 分鐘 × 車種」旅次量，
  涵蓋研究期間與 config did.extension 的擴充日期（只需出入口交流道，不展開門架軌跡）

時間戳一律為臺灣當地時間（不含時區）。

用法：
    python src/01_etl_duckdb.py
    python src/01_etl_duckdb.py --start 2026-09-01 --end 2026-09-07   # 只處理部分日期（測試用）
    python src/01_etl_duckdb.py --did-extension                       # 只建 did_od_bins（模組 05 用）
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from common import (
    DATA_EXTERNAL,
    DATA_PROCESSED,
    DATA_RAW,
    date_range,
    did_extension_days,
    load_config,
    setup_logging,
)

log = setup_logging("etl", DATA_PROCESSED / "etl.log")

VEHICLE_TYPES: list[int] = [31, 32, 41, 42, 5]
PERIOD_LABELS: dict[str, str] = {
    "am_peak": "平日早尖峰", "pm_peak": "平日晚尖峰", "offpeak": "平日離峰",
    "weekend": "一般假日", "holiday": "連續假期",
}


def sql_path(path: Path) -> str:
    """轉成可放進 SQL 字串常值的路徑。"""
    return path.as_posix().replace("'", "''")


def sql_list(values: list[Any]) -> str:
    """轉成 SQL 的 IN 清單。"""
    return ", ".join(f"'{v}'" for v in values)


def hhmm_to_min(text: str) -> int:
    """'06:30' → 390。"""
    h, m = text.split(":")
    return int(h) * 60 + int(m)


# ---------------------------------------------------------------------------
# 門架、交流道、日曆
# ---------------------------------------------------------------------------
def build_gantries(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any]) -> None:
    """門架主檔加上路線簡稱、廊道順序與廊道內代表長度（km）。

    代表長度：廊道內相鄰門架距離的一半分給兩側門架，廊道兩端不向外延伸，
    因此廊道門架代表長度總和 = 廊道起訖門架的里程差（約 23 km）。
    """
    short = cfg["etl"]["road_short_names"]
    rows = []
    for direction, items in cfg["gantries"].items():
        kms = [g["km"] for g in items]
        for i, g in enumerate(items):
            left = abs(kms[i] - kms[i - 1]) / 2 if i > 0 else 0.0
            right = abs(kms[i + 1] - kms[i]) / 2 if i < len(kms) - 1 else 0.0
            rows.append({"gantry_id": g["id"], "corridor_order": i,
                         "corridor_direction": direction[0].upper(), "seg_km": left + right})
    con.register("corridor_df", pd.DataFrame(rows))
    con.register("road_short_df", pd.DataFrame(
        {"road_id": list(short), "road_short": list(short.values())}))
    con.execute(f"""
        CREATE OR REPLACE TABLE gantries AS
        SELECT g.gantry_id, g.road_id, coalesce(r.road_short, g.road_name) AS road_short,
               g.direction, g.km, g.lon, g.lat, g.section_start, g.section_end,
               c.gantry_id IS NOT NULL AS is_corridor, c.corridor_order, c.corridor_direction, c.seg_km
        FROM read_parquet('{sql_path(DATA_EXTERNAL / 'gantries.parquet')}') g
        LEFT JOIN road_short_df r USING (road_id)
        LEFT JOIN corridor_df c USING (gantry_id)
    """)
    missing = con.execute(
        "SELECT list(gantry_id) FROM corridor_df WHERE gantry_id NOT IN (SELECT gantry_id FROM gantries)"
    ).fetchall()[0][0]
    if missing:
        raise ValueError(f"config 的廊道門架不在門架主檔中：{missing}")
    con.execute(f"COPY gantries TO '{sql_path(DATA_PROCESSED / 'gantries.parquet')}' (FORMAT parquet)")


def build_interchanges(con: duckdb.DuckDBPyConnection) -> None:
    """由門架座標推估交流道位置。

    交流道 X 位於「路段終點為 X 的門架」與「路段起點為 X 的門架」之間，
    取同一路線上所有與 X 相鄰的門架座標平均（雙向各兩個門架 → 中點）。
    名稱在多條路線出現時（如新竹系統：國 1、國 3 各一），非國 1 的加註路線簡稱，作為唯一的 ic_id。
    """
    con.execute("""
        CREATE OR REPLACE TABLE interchanges AS
        WITH adj AS (
            SELECT road_id, road_short, section_end AS ic_name, lon, lat, km FROM gantries
            UNION ALL
            SELECT road_id, road_short, section_start, lon, lat, km FROM gantries
        ), agg AS (
            SELECT road_id, any_value(road_short) AS road_short, ic_name,
                   avg(lon) AS lon, avg(lat) AS lat, avg(km) AS km, count(*) AS n_gantries
            FROM adj WHERE ic_name IS NOT NULL GROUP BY road_id, ic_name
        )
        SELECT CASE WHEN count(*) OVER (PARTITION BY ic_name) > 1 AND road_id <> '000010'
                    THEN ic_name || '(' || road_short || ')' ELSE ic_name END AS ic_id,
               ic_name, road_id, road_short, lon, lat, km, n_gantries
        FROM agg
    """)
    con.execute(f"COPY interchanges TO '{sql_path(DATA_PROCESSED / 'interchanges.parquet')}' (FORMAT parquet)")
    n = con.execute("SELECT count(*) FROM interchanges").fetchall()[0][0]
    log.info("交流道：%d 個", n)


def build_calendar(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any], days: list[dt.date]) -> None:
    """研究期間（前後各多一天，處理跨日旅次）的日曆。"""
    holiday_of: dict[dt.date, dict[str, Any]] = {}
    for h in cfg.get("holidays") or []:
        for d in date_range(dt.date.fromisoformat(h["start"]), dt.date.fromisoformat(h["end"])):
            holiday_of[d] = h
    rows = []
    for d in date_range(days[0] - dt.timedelta(days=1), days[-1] + dt.timedelta(days=1)):
        h = holiday_of.get(d)
        night = (h or {}).get("night_free") or [None, None]
        rows.append({
            "date": d, "dow": d.isoweekday(), "is_weekend": d.isoweekday() >= 6,
            "is_holiday": h is not None, "holiday_name": (h or {}).get("name"),
            "suspend_free_km": bool((h or {}).get("suspend_free_km", False)),
            "night_free_from": hhmm_to_min(night[0]) if night[0] else None,
            "night_free_to": hhmm_to_min(night[1]) if night[1] else None,
            "is_weekday": d.isoweekday() <= 5 and h is None,
            "in_study": days[0] <= d <= days[-1],
        })
    con.register("calendar_df", pd.DataFrame(rows))
    con.execute("CREATE OR REPLACE TABLE calendar AS SELECT * FROM calendar_df")
    con.execute(f"COPY (SELECT * FROM calendar WHERE in_study) TO "
                f"'{sql_path(DATA_PROCESSED / 'calendar.parquet')}' (FORMAT parquet)")


def period_sql(ts: str, cfg: dict[str, Any]) -> str:
    """回傳依時間戳判斷時段的 SQL 運算式（需先 JOIN calendar AS cal）。"""
    tw = cfg["time_windows"]
    am0, am1 = (hhmm_to_min(x) for x in tw["morning_peak"])
    pm0, pm1 = (hhmm_to_min(x) for x in tw["evening_peak"])
    mod = f"(hour({ts}) * 60 + minute({ts}))"
    return (f"CASE WHEN cal.is_holiday THEN 'holiday' WHEN cal.is_weekend THEN 'weekend' "
            f"WHEN {mod} >= {am0} AND {mod} < {am1} THEN 'am_peak' "
            f"WHEN {mod} >= {pm0} AND {mod} < {pm1} THEN 'pm_peak' ELSE 'offpeak' END")


# ---------------------------------------------------------------------------
# M06A 旅次
# ---------------------------------------------------------------------------
def toll_sql(cfg: dict[str, Any]) -> tuple[str, str]:
    """回傳（現行通行費, 20km 優惠補貼金額）的 SQL 運算式。

    欄位需求：L（旅次長度）、vclass、cal.*、t_origin。
    平日：rate × max(0, min(L,200) − free_km) + long_rate × max(0, L − 200)
    暫停優惠的連假：單一費率 × L；夜間暫停收費時段出發的旅次記為 0（以出發時間近似）。
    """
    pb = cfg["pricing_baseline"]
    free_km, long_km = pb["free_km"], pb["long_distance_threshold_km"]

    def by_class(values: dict[str, float]) -> str:
        return "CASE vclass " + " ".join(f"WHEN '{k}' THEN {v}" for k, v in values.items()) + " END"

    std = by_class({k: v["standard"] for k, v in pb["rates"].items()})
    lng = by_class({k: v["long"] for k, v in pb["rates"].items()})
    hol = by_class(cfg.get("holiday_rate_override") or {k: v["standard"] for k, v in pb["rates"].items()})
    normal = (f"({std}) * greatest(0, least(L, {long_km}) - {free_km}) "
              f"+ ({lng}) * greatest(0, L - {long_km})")
    mod = "(hour(t_origin) * 60 + minute(t_origin))"
    night = (f"(cal.night_free_from IS NOT NULL AND {mod} >= cal.night_free_from "
             f"AND {mod} < cal.night_free_to)")
    toll = (f"round(CASE WHEN {night} THEN 0 WHEN cal.suspend_free_km THEN ({hol}) * L "
            f"ELSE {normal} END, 1)")
    subsidy = f"round(CASE WHEN {night} OR cal.suspend_free_km THEN 0 ELSE ({std}) * least(L, {free_km}) END, 1)"
    return toll, subsidy


def process_trip_day(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any], day: dt.date,
                     tmp: Path) -> int:
    """解析某日的 M06A 廊道旅次，輸出 trips 與 passes 兩個暫存 parquet，回傳旅次數。"""
    src = DATA_RAW / "m06a_corridor" / f"{day:%Y%m%d}.parquet"
    vmap = cfg["pricing_baseline"]["vehicle_class_map"]
    vclass = "CASE VehicleType " + " ".join(f"WHEN {k} THEN '{v}'" for k, v in vmap.items()) + " END"
    toll, subsidy = toll_sql(cfg)
    base_id = int(day.strftime("%Y%m%d")) * 10_000_000

    # 旅次編號：以「日期 × 1e7 + 當日序號」編碼，排序鍵固定，重跑結果一致
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE raw_trips AS
        SELECT {base_id} + row_number() OVER (ORDER BY DetectionTime_O, GantryID_O, DetectionTime_D,
                                                GantryID_D, TripInformation) AS trip_id, *
        FROM read_parquet('{sql_path(src)}')
    """)
    # TripInformation：'YYYY-MM-DD HH:MM:SS+門架; ...'，只保留廊道門架的通過紀錄
    con.execute("""
        CREATE OR REPLACE TEMP TABLE day_passes AS
        WITH p AS (
            SELECT trip_id, unnest(string_split(TripInformation, ';')) AS item FROM raw_trips
        )
        SELECT p.trip_id, trim(split_part(p.item, '+', 2)) AS gantry_id,
               strptime(trim(split_part(p.item, '+', 1)), '%Y-%m-%d %H:%M:%S') AS pass_ts
        FROM p
        SEMI JOIN (SELECT gantry_id FROM gantries WHERE is_corridor) c
          ON trim(split_part(p.item, '+', 2)) = c.gantry_id
    """)
    con.execute(f"""
        COPY (SELECT * FROM day_passes ORDER BY trip_id, pass_ts)
        TO '{sql_path(tmp / f'passes_{day:%Y%m%d}.parquet')}' (FORMAT parquet, COMPRESSION zstd)
    """)
    con.execute(f"""
        COPY (
        WITH corr AS (
            SELECT d.trip_id, min(pass_ts) AS corridor_enter_ts, max(pass_ts) AS corridor_exit_ts,
                   count(*) AS n_corridor_gantries, sum(g.seg_km) AS corridor_km,
                   any_value(g.corridor_direction) AS corridor_direction
            FROM day_passes d JOIN gantries g USING (gantry_id)
            GROUP BY d.trip_id
        ), t AS (
            SELECT r.trip_id, r.VehicleType AS vehicle_type, {vclass} AS vclass,
                   r.DetectionTime_O AS t_origin, r.DetectionTime_D AS t_dest,
                   go.road_id AS road_o, go.section_start AS ic_o,
                   gd.road_id AS road_d, gd.section_end AS ic_d,
                   r.TripLength AS L, c.corridor_enter_ts, c.corridor_exit_ts,
                   c.n_corridor_gantries, c.corridor_km, c.corridor_direction
            FROM raw_trips r
            JOIN corr c USING (trip_id)
            LEFT JOIN gantries go ON go.gantry_id = r.GantryID_O
            LEFT JOIN gantries gd ON gd.gantry_id = r.GantryID_D
        )
        SELECT t.trip_id, t.vehicle_type, t.t_origin, t.t_dest,
               io.ic_id AS entry_ic, id.ic_id AS exit_ic,
               t.L AS trip_length, {toll} AS toll_current, {subsidy} AS free_km_subsidy,
               t.corridor_enter_ts, t.corridor_exit_ts,
               epoch(t.corridor_exit_ts - t.corridor_enter_ts)::INTEGER AS corridor_travel_sec,
               t.corridor_direction, t.corridor_km, t.n_corridor_gantries,
               hour(t.corridor_enter_ts) AS hour, ce.is_weekday,
               CAST(t.corridor_enter_ts AS DATE) AS date,
               {period_sql('t.corridor_enter_ts', cfg).replace('cal.', 'ce.')} AS period
        FROM t
        JOIN calendar cal ON cal.date = CAST(t.t_origin AS DATE)
        JOIN calendar ce ON ce.date = CAST(t.corridor_enter_ts AS DATE)
        LEFT JOIN interchanges io ON io.road_id = t.road_o AND io.ic_name = t.ic_o
        LEFT JOIN interchanges id ON id.road_id = t.road_d AND id.ic_name = t.ic_d
        ORDER BY t.trip_id
        ) TO '{sql_path(tmp / f'trips_{day:%Y%m%d}.parquet')}' (FORMAT parquet, COMPRESSION zstd)
    """)
    n = con.execute("SELECT count(*) FROM raw_trips").fetchall()[0][0]
    con.execute("DROP TABLE raw_trips; DROP TABLE day_passes;")
    return n


def build_trips(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any], days: list[dt.date]) -> None:
    """逐日解析 M06A，合併為 corridor_trips、trip_passes，並彙總 od_matrix。"""
    tmp = DATA_PROCESSED / "_tmp_trips"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    total = 0
    for day in days:
        if not (DATA_RAW / "m06a_corridor" / f"{day:%Y%m%d}.parquet").exists():
            log.warning("M06A %s 不存在，略過", day)
            continue
        t0 = time.time()
        n = process_trip_day(con, cfg, day, tmp)
        total += n
        log.info("M06A %s：%d 趟（%.1f 秒）", day, n, time.time() - t0)

    for name in ("trips", "passes"):
        out = DATA_PROCESSED / ("corridor_trips.parquet" if name == "trips" else "trip_passes.parquet")
        con.execute(f"COPY (SELECT * FROM read_parquet('{sql_path(tmp)}/{name}_*.parquet')) "
                    f"TO '{sql_path(out)}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 1000000)")
    shutil.rmtree(tmp, ignore_errors=True)

    trips = sql_path(DATA_PROCESSED / "corridor_trips.parquet")
    con.execute(f"""
        COPY (
            SELECT entry_ic, exit_ic, vehicle_type, CAST(t_origin AS DATE) AS date,
                   hour(t_origin) AS hour, count(*) AS trips
            FROM read_parquet('{trips}')
            GROUP BY ALL ORDER BY date, hour, entry_ic, exit_ic, vehicle_type
        ) TO '{sql_path(DATA_PROCESSED / 'od_matrix.parquet')}' (FORMAT parquet)
    """)
    unmatched = con.execute(
        f"SELECT count(*) FILTER (WHERE entry_ic IS NULL OR exit_ic IS NULL) FROM read_parquet('{trips}')"
    ).fetchall()[0][0]
    log.info("corridor_trips：%d 趟，出入口交流道無法對應 %d 趟", total, unmatched)


# ---------------------------------------------------------------------------
# 事件、氣象、5 分鐘時空表
# ---------------------------------------------------------------------------
def build_events(con: duckdb.DuckDBPyConnection) -> None:
    """合併每日事件表：同一 event_id 取最早 first_seen、最晚 last_seen，其他欄位取最後一次快照。"""
    files = sorted((DATA_RAW / "events").glob("*.parquet"))
    if not files:
        log.warning("沒有事件資料，has_incident 全部記為 false")
        con.execute("CREATE OR REPLACE TABLE events (event_id VARCHAR, event_type VARCHAR, road VARCHAR, "
                    "direction VARCHAR, start_km DOUBLE, end_km DOUBLE, t_start TIMESTAMP, t_end TIMESTAMP)")
        return
    # first_seen / last_seen 形如 '2026-09-01T08:00:26+08:00'，取前 19 碼為當地時間
    con.execute(f"""
        CREATE OR REPLACE TABLE events AS
        WITH e AS (
            SELECT *, strptime(left(first_seen, 19), '%Y-%m-%dT%H:%M:%S') AS fs,
                      strptime(left(last_seen, 19), '%Y-%m-%dT%H:%M:%S') AS ls
            FROM read_parquet('{sql_path(DATA_RAW / 'events')}/*.parquet', union_by_name=true)
        )
        SELECT event_id, arg_max(event_type, ls) AS event_type, arg_max(event_subtype, ls) AS event_subtype,
               arg_max(title, ls) AS title, arg_max(road, ls) AS road, arg_max(direction, ls) AS direction,
               arg_max(least(start_km, end_km), ls) AS start_km,
               arg_max(greatest(start_km, end_km), ls) AS end_km,
               arg_max(severity, ls) AS severity, arg_max(block_way, ls) AS block_way,
               min(fs) AS t_start, max(ls) + INTERVAL 1 MINUTE AS t_end, sum(n_snapshots) AS n_snapshots
        FROM e GROUP BY event_id
    """)
    con.execute(f"COPY events TO '{sql_path(DATA_PROCESSED / 'events.parquet')}' (FORMAT parquet)")
    log.info("事件：%d 筆", con.execute("SELECT count(*) FROM events").fetchall()[0][0])


def build_weather(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any]) -> None:
    """建立 weather_hourly（station_id, obs_hour_end, precip_mm）與門架→最近測站對照。"""
    files = sorted((DATA_RAW / "weather").glob("*.parquet"))
    stations_path = DATA_EXTERNAL / "cwa_stations.parquet"
    if not files or not stations_path.exists():
        log.warning("缺少氣象資料或測站清單，降雨欄位記為缺值")
        con.execute("CREATE OR REPLACE TABLE weather_hourly (station_id VARCHAR, obs_hour_end TIMESTAMP, precip_mm DOUBLE)")
        con.execute("CREATE OR REPLACE TABLE gantry_station (gantry_id VARCHAR, station_id VARCHAR, dist_km DOUBLE)")
        return
    con.execute(f"""
        CREATE OR REPLACE TABLE weather_hourly AS
        SELECT station_id, obs_hour_end, avg(precip_mm) AS precip_mm
        FROM read_parquet({[f.as_posix() for f in files]}) GROUP BY ALL
    """)
    ids = [s["id"] for s in cfg["weather_stations"]]
    # 局屬站優先：距離加上微小懲罰讓同距離時選局屬站；超過最大距離者不配對
    con.execute(f"""
        CREATE OR REPLACE TABLE gantry_station AS
        WITH s AS (
            SELECT station_id, kind, lon, lat FROM read_parquet('{sql_path(stations_path)}')
            WHERE station_id IN ({sql_list(ids)})
              AND station_id IN (SELECT DISTINCT station_id FROM weather_hourly)
        ), d AS (
            SELECT g.gantry_id, s.station_id,
                   6371 * 2 * asin(sqrt(pow(sin(radians(s.lat - g.lat) / 2), 2)
                       + cos(radians(g.lat)) * cos(radians(s.lat)) * pow(sin(radians(s.lon - g.lon) / 2), 2))) AS dist_km
            FROM gantries g CROSS JOIN s WHERE g.gantry_id LIKE '01F%'
        )
        SELECT gantry_id, arg_min(station_id, dist_km) AS station_id, min(dist_km) AS dist_km
        FROM d GROUP BY gantry_id HAVING min(dist_km) <= {cfg['etl']['weather_max_distance_km']}
    """)
    log.info("降雨：%d 個門架配對到測站", con.execute("SELECT count(*) FROM gantry_station").fetchall()[0][0])


def build_bottleneck_ts(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any], days: list[dt.date]) -> None:
    """國 1 主線各門架 5 分鐘時空表。

    - 流量：M03A 分車種，PCU 依 config 換算
    - 車速：M05A 以「本門架 → 同向下一個國 1 門架」的路段中位數車速代表本門架，
      優先取 etl.speed_vehicle_type（小客車），無資料時改用各車種流量加權平均；車速 0 視為缺值
    - 降雨：rain_mm 為當下那一小時的雨量（描述分析用）；rain_mm_lag1h 為已結束的上一小時雨量（預測用，避免資料洩漏）
    - 事故：has_incident 表示門架上游 incident_upstream_km 至下游 incident_downstream_km 範圍內，
      ts 這個 5 分鐘時段內有已發布（first_seen ≤ ts+5min）的事故類事件；has_roadwork 同理（施工）
    """
    ecfg, dcfg = cfg["etl"], cfg["diagnosis"]
    prefix = dcfg["freeway_prefix"]
    pcu = cfg["pricing_baseline"]["pcu"]
    tdcs = DATA_RAW / "tdcs"
    ymds = [f"{d:%Y%m%d}" for d in days]

    def files(ds: str) -> str:
        fs = [(tdcs / ds / f"{y}.parquet").as_posix() for y in ymds if (tdcs / ds / f"{y}.parquet").exists()]
        if not fs:
            raise FileNotFoundError(f"沒有 {ds} 資料")
        return str(fs)

    vol_cols = ", ".join(f"sum(Volume) FILTER (WHERE VehicleType = {v}) AS volume_{v}" for v in VEHICLE_TYPES)
    pcu_expr = " + ".join(f"coalesce(volume_{v}, 0) * {pcu[str(v)]}" for v in VEHICLE_TYPES)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE flow AS
        SELECT GantryID AS gantry_id, TimeStamp AS ts, {vol_cols}
        FROM read_parquet({files('M03A')})
        WHERE starts_with(GantryID, '{prefix}') GROUP BY ALL
    """)
    # 每個門架的同向下一個門架（依行車方向：北上里程遞減、南下遞增）
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE next_gantry AS
        SELECT gantry_id, direction, km,
               CASE WHEN direction = 'N'
                    THEN lag(gantry_id) OVER (PARTITION BY road_id, direction ORDER BY km)
                    ELSE lead(gantry_id) OVER (PARTITION BY road_id, direction ORDER BY km) END AS next_id
        FROM gantries WHERE starts_with(gantry_id, '{prefix}') AND road_id = '000010'
    """)
    sv = int(ecfg["speed_vehicle_type"])
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE speed AS
        SELECT m.GantryFrom AS gantry_id, m.TimeInterval AS ts,
               coalesce(max(m.SpaceMeanSpeed) FILTER (WHERE m.VehicleType = {sv} AND m.SpaceMeanSpeed > 0),
                        sum(m.SpaceMeanSpeed * m.Volume) FILTER (WHERE m.SpaceMeanSpeed > 0)
                          / nullif(sum(m.Volume) FILTER (WHERE m.SpaceMeanSpeed > 0), 0)) AS speed_median
        FROM read_parquet({files('M05A')}) m
        JOIN next_gantry n ON n.gantry_id = m.GantryFrom AND n.next_id = m.GantryTo
        GROUP BY ALL
    """)
    road_name = ecfg["event_road_names"][prefix]
    dir_names = ecfg["event_direction_names"]
    up, down = dcfg["incident_upstream_km"], dcfg["incident_downstream_km"]
    # 北上：上游為里程較大處 → 範圍 [km − down, km + up]；南下相反
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE gantry_event_window AS
        SELECT g.gantry_id, e.event_id, e.event_type, e.t_start, e.t_end
        FROM next_gantry g JOIN events e
          ON e.road = '{road_name}'
         AND e.direction = CASE g.direction WHEN 'N' THEN '{dir_names['N']}' ELSE '{dir_names['S']}' END
         AND e.end_km >= g.km - CASE g.direction WHEN 'N' THEN {down} ELSE {up} END
         AND e.start_km <= g.km + CASE g.direction WHEN 'N' THEN {up} ELSE {down} END
        WHERE e.event_type IN ({sql_list(ecfg['incident_event_types'] + ecfg['roadwork_event_types'])})
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE ev_flag AS
        SELECT f.gantry_id, f.ts,
               bool_or(w.event_type IN ({sql_list(ecfg['incident_event_types'])})) AS has_incident,
               bool_or(w.event_type IN ({sql_list(ecfg['roadwork_event_types'])})) AS has_roadwork
        FROM flow f JOIN gantry_event_window w
          ON w.gantry_id = f.gantry_id AND w.t_start < f.ts + INTERVAL 5 MINUTE AND w.t_end > f.ts
        GROUP BY ALL
    """)
    thr = ecfg["rain_threshold_mm"]
    con.execute(f"""
        COPY (
            SELECT f.gantry_id, g.direction, g.km, f.ts,
                   {', '.join(f'coalesce(f.volume_{v}, 0) AS volume_{v}' for v in VEHICLE_TYPES)},
                   {pcu_expr} AS pcu, s.speed_median,
                   w.precip_mm AS rain_mm, w.precip_mm >= {thr} AS is_rain,
                   wl.precip_mm AS rain_mm_lag1h,
                   coalesce(ev.has_incident, false) AS has_incident,
                   coalesce(ev.has_roadwork, false) AS has_roadwork,
                   {period_sql('f.ts', cfg)} AS period
            FROM flow f
            JOIN next_gantry g USING (gantry_id)
            JOIN calendar cal ON cal.date = CAST(f.ts AS DATE)
            LEFT JOIN speed s USING (gantry_id, ts)
            LEFT JOIN ev_flag ev USING (gantry_id, ts)
            LEFT JOIN gantry_station gs USING (gantry_id)
            LEFT JOIN weather_hourly w ON w.station_id = gs.station_id
                 AND w.obs_hour_end = date_trunc('hour', f.ts) + INTERVAL 1 HOUR
            LEFT JOIN weather_hourly wl ON wl.station_id = gs.station_id
                 AND wl.obs_hour_end = date_trunc('hour', f.ts)
            ORDER BY f.gantry_id, f.ts
        ) TO '{sql_path(DATA_PROCESSED / 'bottleneck_ts.parquet')}' (FORMAT parquet, COMPRESSION zstd)
    """)
    n = con.execute(f"SELECT count(*) FROM read_parquet('{sql_path(DATA_PROCESSED / 'bottleneck_ts.parquet')}')").fetchall()[0][0]
    log.info("bottleneck_ts：%d 列", n)


# ---------------------------------------------------------------------------
# 資料品質
# ---------------------------------------------------------------------------
def build_data_quality(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any], days: list[dt.date]) -> None:
    """比對 M06A 推算的廊道門架通過量與 M03A 流量，並統計缺漏值。

    第一天會漏掉前一天出發、跨日通過的旅次，因此一致率只計算第 2 天起的日期。
    """
    p = sql_path(DATA_PROCESSED)
    comp = con.execute(f"""
        WITH m06 AS (
            SELECT gantry_id, CAST(pass_ts AS DATE) AS date, count(*) AS m06a_passes
            FROM read_parquet('{p}/trip_passes.parquet') GROUP BY ALL
        ), m03 AS (
            SELECT gantry_id, CAST(ts AS DATE) AS date,
                   sum({' + '.join(f'volume_{v}' for v in VEHICLE_TYPES)}) AS m03a_volume
            FROM read_parquet('{p}/bottleneck_ts.parquet')
            WHERE gantry_id IN (SELECT gantry_id FROM gantries WHERE is_corridor) GROUP BY ALL
        )
        SELECT m03.gantry_id, m03.date, m03a_volume, coalesce(m06a_passes, 0) AS m06a_passes,
               coalesce(m06a_passes, 0) / nullif(m03a_volume, 0) AS ratio
        FROM m03 LEFT JOIN m06 USING (gantry_id, date)
        WHERE m03.date > DATE '{days[0]}' AND m03.date <= DATE '{days[-1]}'
    """).df()
    by_gantry = (comp.groupby("gantry_id")[["m03a_volume", "m06a_passes"]].sum()
                 .assign(ratio=lambda d: d.m06a_passes / d.m03a_volume).round(4))
    total_ratio = comp.m06a_passes.sum() / comp.m03a_volume.sum() if len(comp) else math.nan

    miss = con.execute(f"""
        SELECT count(*) AS rows,
               count(DISTINCT gantry_id) AS gantries,
               avg((speed_median IS NULL)::INT) AS speed_missing_rate,
               avg((rain_mm IS NULL)::INT) AS rain_missing_rate,
               avg(has_incident::INT) AS incident_rate,
               avg((pcu = 0)::INT) AS zero_flow_rate
        FROM read_parquet('{p}/bottleneck_ts.parquet')
    """).df().iloc[0].to_dict()
    expected_rows = int(miss["gantries"]) * len(days) * 288
    trips = con.execute(f"""
        SELECT count(*) AS trips,
               avg((entry_ic IS NULL OR exit_ic IS NULL)::INT) AS ic_unmatched_rate,
               avg((trip_length < 20)::INT) AS short_trip_share,
               count(DISTINCT CAST(t_origin AS DATE)) AS days
        FROM read_parquet('{p}/corridor_trips.parquet')
    """).df().iloc[0].to_dict()

    manifest_path = DATA_RAW / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    incomplete = {k: {kk: v.get(kk) for kk in ("status", "files", "expected_files", "snapshots",
                                                  "expected_snapshots", "rows", "expected_rows")}
                  for k, v in manifest.items()
                  if v.get("status") != "ok"
                  or v.get("files", 0) < v.get("expected_files", 0)
                  or v.get("snapshots", 0) < 0.9 * v.get("expected_snapshots", 0)}

    report = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "period": [str(days[0]), str(days[-1])],
        "m06a_vs_m03a": {
            "description": "廊道門架每日通過量：M06A 推算 ÷ M03A 偵測（第 2 天起）",
            "overall_ratio": round(float(total_ratio), 4),
            "daily_ratio_p05_p50_p95": [round(float(x), 4) for x in comp.ratio.quantile([.05, .5, .95])]
            if len(comp) else [],
            "by_gantry": by_gantry.reset_index().to_dict(orient="records"),
        },
        "bottleneck_ts": {**{k: (float(v) if isinstance(v, float) else int(v)) for k, v in miss.items()},
                          "expected_rows": expected_rows,
                          "row_completeness": round(int(miss["rows"]) / expected_rows, 4) if expected_rows else None},
        "corridor_trips": {k: (float(v) if isinstance(v, float) else int(v)) for k, v in trips.items()},
        "download_incomplete": incomplete,
    }
    (DATA_PROCESSED / "data_quality.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    log.info("M06A/M03A 一致率：%.3f；bottleneck_ts 完整率：%s；下載不完整：%d 項",
             total_ratio, report["bottleneck_ts"]["row_completeness"], len(incomplete))


# ---------------------------------------------------------------------------
# 模組 05 擴充樣本：OD × 日 × 15 分鐘
# ---------------------------------------------------------------------------
def build_did_bins(con: duckdb.DuckDBPyConnection, days: list[dt.date]) -> None:
    """彙總 M06A 廊道旅次為「出入口交流道 × 出發日 × 15 分鐘 × 車種」的旅次量。

    出入口交流道的推導與 corridor_trips 相同（第一個門架的路段起點、最後一個門架的路段終點），
    因此研究期間內兩者的 OD 定義一致。出發時間 t_origin 為進入國道後第一個門架的偵測時間。
    """
    tmp = DATA_PROCESSED / "_tmp_did"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    n_days = 0
    for day in days:
        src = DATA_RAW / "m06a_corridor" / f"{day:%Y%m%d}.parquet"
        if not src.exists():
            log.warning("M06A %s 不存在，略過", day)
            continue
        con.execute(f"""
            COPY (
                SELECT io.ic_id AS entry_ic, id.ic_id AS exit_ic,
                       CAST(r.DetectionTime_O AS DATE) AS date,
                       (hour(r.DetectionTime_O) * 4 + minute(r.DetectionTime_O) // 15)::SMALLINT AS bin15,
                       r.VehicleType::SMALLINT AS vehicle_type,
                       count(*)::INTEGER AS trips,
                       sum(r.TripLength) AS sum_length,
                       sum(epoch(r.DetectionTime_D - r.DetectionTime_O)) AS sum_duration_sec
                FROM read_parquet('{sql_path(src)}') r
                JOIN gantries go ON go.gantry_id = r.GantryID_O
                JOIN gantries gd ON gd.gantry_id = r.GantryID_D
                JOIN interchanges io ON io.road_id = go.road_id AND io.ic_name = go.section_start
                JOIN interchanges id ON id.road_id = gd.road_id AND id.ic_name = gd.section_end
                GROUP BY ALL
            ) TO '{sql_path(tmp / f"{day:%Y%m%d}.parquet")}' (FORMAT parquet)
        """)
        n_days += 1
    con.execute(f"COPY (SELECT * FROM read_parquet('{sql_path(tmp)}/*.parquet') ORDER BY date, entry_ic, exit_ic, bin15) "
                f"TO '{sql_path(DATA_PROCESSED / 'did_od_bins.parquet')}' (FORMAT parquet, COMPRESSION zstd)")
    shutil.rmtree(tmp, ignore_errors=True)
    n = con.execute(f"SELECT count(*), sum(trips) FROM read_parquet('{sql_path(DATA_PROCESSED / 'did_od_bins.parquet')}')"
                    ).fetchall()[0]
    log.info("did_od_bins：%d 天、%d 列、%d 趟", n_days, n[0], n[1])


# ---------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------
def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser(description="模組 1：資料清洗與特徵工程")
    p.add_argument("--start", type=dt.date.fromisoformat,
                   default=dt.date.fromisoformat(cfg["study_period"]["start"]))
    p.add_argument("--end", type=dt.date.fromisoformat,
                   default=dt.date.fromisoformat(cfg["study_period"]["end"]))
    p.add_argument("--skip-trips", action="store_true", help="不重新解析 M06A（沿用既有 corridor_trips）")
    p.add_argument("--did-extension", action="store_true",
                   help="只建 did_od_bins（研究期間 + config did.extension 的擴充日期），供模組 05 使用")
    args = p.parse_args()
    days = date_range(args.start, args.end)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    con = duckdb.connect()
    con.execute(f"SET temp_directory = '{sql_path(DATA_PROCESSED / '_duckdb_tmp')}'")
    con.execute("SET preserve_insertion_order = false")
    log.info("處理期間：%s ~ %s（%d 天）", days[0], days[-1], len(days))

    build_gantries(con, cfg)
    build_interchanges(con)
    if args.did_extension:
        build_did_bins(con, sorted(set(days) | set(did_extension_days(cfg))))
        con.close()
        log.info("完成（%.0f 秒）", time.time() - t0)
        return
    build_calendar(con, cfg, days)
    if not args.skip_trips:
        build_trips(con, cfg, days)
    build_events(con)
    build_weather(con, cfg)
    build_bottleneck_ts(con, cfg, days)
    build_data_quality(con, cfg, days)
    con.close()
    shutil.rmtree(DATA_PROCESSED / "_duckdb_tmp", ignore_errors=True)
    log.info("完成（%.0f 秒）", time.time() - t0)


if __name__ == "__main__":
    main()
