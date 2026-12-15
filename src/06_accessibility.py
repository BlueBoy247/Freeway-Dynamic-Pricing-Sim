"""模組 6：替代運具可及性。

以交流道推估位置為中心、半徑 buffer_km 的緩衝區，計算每個 OD 對的替代可及性 A_od ∈ [0, 1]：
- 公路客運 n_bus：有多少條路線（RouteUID，去除重複子路線）在 O、D 緩衝區內都有站牌，且站序 O 在 D 之前
- 鐵路 rail：O、D 緩衝區內是否都有同一系統（臺鐵或高鐵）的車站，且不是同一站
- A_od = 1 − exp(−λ · (w_bus · n_bus + w_rail · rail))

限制：未納入班距、票價與轉乘時間（L5）；交流道位置為推估值（L7）。
輸入：data/processed/{interchanges, od_matrix}.parquet、data/external/tdx/*.json
輸出：od_accessibility.parquet、ic_transit.parquet
用法：python src/06_accessibility.py
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from common import DATA_EXTERNAL, DATA_PROCESSED, load_config, setup_logging

log = setup_logging("accessibility", DATA_PROCESSED / "accessibility.log")
TDX = DATA_EXTERNAL / "tdx"


def haversine_km(lon1: np.ndarray, lat1: np.ndarray, lon2: np.ndarray, lat2: np.ndarray) -> np.ndarray:
    """兩組座標的大圓距離矩陣（km）。"""
    lon1, lat1, lon2, lat2 = (np.radians(np.asarray(x, dtype=float)) for x in (lon1, lat1, lon2, lat2))
    dlat = lat2[None, :] - lat1[:, None]
    dlon = lon2[None, :] - lon1[:, None]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1[:, None]) * np.cos(lat2[None, :]) * np.sin(dlon / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def _name(v: Any) -> str | None:
    """TDX 名稱欄位可能是 {'Zh_tw': ...} 或字串。"""
    if isinstance(v, dict):
        return v.get("Zh_tw") or v.get("En")
    return v


def load_bus_stops() -> pd.DataFrame:
    """公路客運各（子）路線、方向的站序與座標。"""
    data = json.loads((TDX / "bus_intercity_stop_of_route.json").read_text(encoding="utf-8"))
    rows = []
    for r in data:
        for s in r.get("Stops") or []:
            pos = s.get("StopPosition") or {}
            if pos.get("PositionLon") is None:
                continue
            rows.append({"route_uid": r.get("RouteUID"), "route_name": _name(r.get("RouteName")),
                         "subroute_uid": r.get("SubRouteUID"), "direction": r.get("Direction"),
                         "seq": s.get("StopSequence"), "stop_name": _name(s.get("StopName")),
                         "lon": pos["PositionLon"], "lat": pos["PositionLat"]})
    df = pd.DataFrame(rows)
    log.info("公路客運：%d 條子路線、%d 個站序", df.subroute_uid.nunique(), len(df))
    return df


def load_rail_stations() -> pd.DataFrame:
    """臺鐵（v3：Stations 鍵）與高鐵車站。"""
    rows = []
    for system, fname in (("TRA", "tra_station.json"), ("THSR", "thsr_station.json")):
        path = TDX / fname
        if not path.exists():
            log.warning("缺少 %s", path)
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        stations = data.get("Stations", data) if isinstance(data, dict) else data
        for s in stations:
            pos = s.get("StationPosition") or {}
            if pos.get("PositionLon") is None:
                continue
            rows.append({"system": system, "station_id": s.get("StationID"), "station_name": _name(s.get("StationName")),
                         "lon": pos["PositionLon"], "lat": pos["PositionLat"]})
    df = pd.DataFrame(rows)
    log.info("鐵路車站：%s", df.system.value_counts().to_dict())
    return df


def main() -> None:
    cfg = load_config()
    ac = cfg["accessibility"]
    buf = ac["buffer_km"]
    ics = pd.read_parquet(DATA_PROCESSED / "interchanges.parquet").dropna(subset=["lon", "lat"]).reset_index(drop=True)
    od = (pd.read_parquet(DATA_PROCESSED / "od_matrix.parquet").groupby(["entry_ic", "exit_ic"]).trips.sum()
          .reset_index())

    # 公路客運：每條子路線、方向在各交流道緩衝區內的站序範圍
    bus = load_bus_stops()
    d = haversine_km(ics.lon, ics.lat, bus.lon, bus.lat)                    # (IC, 站)
    ii, ss = np.nonzero(d <= buf)
    near = pd.DataFrame({"ic_id": ics.ic_id.values[ii], "route_uid": bus.route_uid.values[ss],
                         "subroute_uid": bus.subroute_uid.values[ss], "direction": bus.direction.values[ss],
                         "seq": bus.seq.values[ss]})
    rng = near.groupby(["ic_id", "route_uid", "subroute_uid", "direction"]).seq.agg(["min", "max"]).reset_index()
    pair = rng.merge(rng, on=["route_uid", "subroute_uid", "direction"], suffixes=("_o", "_d"))
    pair = pair[(pair.ic_id_o != pair.ic_id_d) & (pair.min_o < pair.max_d)]
    n_bus = (pair.groupby(["ic_id_o", "ic_id_d"]).route_uid.nunique().rename("n_bus").reset_index()
             .rename(columns={"ic_id_o": "entry_ic", "ic_id_d": "exit_ic"}))

    # 鐵路：各交流道緩衝區內的車站
    rail = load_rail_stations()
    dr = haversine_km(ics.lon, ics.lat, rail.lon, rail.lat)
    ii, ss = np.nonzero(dr <= buf)
    ic_rail = pd.DataFrame({"ic_id": ics.ic_id.values[ii], "system": rail.system.values[ss],
                            "station_id": rail.station_id.values[ss], "station_name": rail.station_name.values[ss]})

    stations = {(ic, sy): set(g.station_id) for (ic, sy), g in ic_rail.groupby(["ic_id", "system"])}

    def rail_link(o: str, dd: str) -> tuple[int, str | None]:
        """O、D 緩衝區都有同一系統的車站，且至少有一對不同的車站。"""
        for system in ("THSR", "TRA"):
            sa, sb = stations.get((o, system), set()), stations.get((dd, system), set())
            if sa and sb and not (sa == sb and len(sa) == 1):
                return 1, system
        return 0, None

    acc = od.merge(n_bus, on=["entry_ic", "exit_ic"], how="left")
    acc["n_bus"] = acc.n_bus.fillna(0).astype(int)
    links = [rail_link(o, dd) for o, dd in zip(acc.entry_ic, acc.exit_ic)]
    acc["rail"] = [x[0] for x in links]
    acc["rail_system"] = [x[1] for x in links]
    acc["A_od"] = 1 - np.exp(-ac["lambda"] * (ac["w_bus"] * acc.n_bus + ac["w_rail"] * acc.rail))
    acc.to_parquet(DATA_PROCESSED / "od_accessibility.parquet", index=False)

    ic_summary = (ics[["ic_id", "lon", "lat"]]
                  .merge(near.groupby("ic_id").route_uid.nunique().rename("n_bus_routes").reset_index(), how="left")
                  .merge(ic_rail.groupby("ic_id").station_name.apply(lambda s: "、".join(sorted(set(s))))
                         .rename("rail_stations").reset_index(), how="left"))
    ic_summary["n_bus_routes"] = ic_summary.n_bus_routes.fillna(0).astype(int)
    ic_summary.to_parquet(DATA_PROCESSED / "ic_transit.parquet", index=False)

    w = acc.trips / acc.trips.sum()
    thr = cfg["elasticity"]["transit_access_threshold"]
    log.info("OD %d 對；旅次加權平均 A_od = %.3f；A_od ≥ %.1f 的旅次占比 %.1f%%；有鐵路替代 %.1f%%；有客運替代 %.1f%%",
             len(acc), float((acc.A_od * w).sum()), thr, 100 * float(w[acc.A_od >= thr].sum()),
             100 * float(w[acc.rail == 1].sum()), 100 * float(w[acc.n_bus > 0].sum()))
    log.info("完成")


if __name__ == "__main__":
    main()
