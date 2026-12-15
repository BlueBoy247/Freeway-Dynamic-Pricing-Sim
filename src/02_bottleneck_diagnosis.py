"""模組 2：瓶頸診斷與速度–流量模型。

輸入：data/processed/{bottleneck_ts, gantries, corridor_trips, trip_passes}.parquet
輸出（data/processed/）：
- speed_heatmap.parquet：方向 × 日型 × 5 分鐘時段 × 門架的平均車速與壅塞占比（熱力圖用）
- bottleneck_ranking.parquet：國 1 主線各門架的壅塞排名
- peak_composition.parquet：廊道門架各時段的車流組成（短程／中程／長途／重型貨運）
- sankey_flows.parquet：最嚴重廊道瓶頸的「入口 → 門架 → 出口」流量
- speed_flow_points.parquet：BPR 擬合使用的 15 分鐘觀測點（v/c、t/t0）
- speed_flow_params.json：各廊道門架的 BPR 參數（t0、c、α、β、R²）
圖表：reports/figures/02_*.html

用法：python src/02_bottleneck_diagnosis.py
"""

from __future__ import annotations

import json
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

import figures
from common import DATA_PROCESSED, FIGURES, load_config, segment_sql, setup_logging, sql_path
from viz import DIRECTION_ZH, PERIOD_ZH, save_fig

log = setup_logging("diagnosis", DATA_PROCESSED / "diagnosis.log")
P = sql_path(DATA_PROCESSED)


def day_type_sql(period: str = "period") -> str:
    return (f"CASE WHEN {period} = 'holiday' THEN 'holiday' WHEN {period} = 'weekend' THEN 'weekend' "
            f"ELSE 'weekday' END")


def build_heatmap(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any]) -> pd.DataFrame:
    """全線熱力圖資料：每個門架、日型、5 分鐘時段的平均車速與壅塞占比。"""
    slow = cfg["diagnosis"]["slow_speed_kmh"]
    hm = con.execute(f"""
        SELECT direction, {day_type_sql()} AS day_type, hour(ts) * 60 + minute(ts) AS tod,
               gantry_id, any_value(km) AS km, avg(speed_median) AS speed_mean,
               avg((speed_median < {slow})::INT) AS slow_share, avg(pcu) * 12 AS flow_pcu_hr
        FROM read_parquet('{P}/bottleneck_ts.parquet')
        WHERE speed_median IS NOT NULL GROUP BY ALL ORDER BY direction, day_type, km, tod
    """).df()
    hm.to_parquet(DATA_PROCESSED / "speed_heatmap.parquet", index=False)
    return hm


def build_ranking(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any]) -> pd.DataFrame:
    """以「平日尖峰 5 分鐘時段中車速 < 門檻的占比」排名瓶頸門架。"""
    slow = cfg["diagnosis"]["slow_speed_kmh"]
    rank = con.execute(f"""
        SELECT b.gantry_id, b.direction, any_value(b.km) AS km,
               any_value(g.section_start || '→' || g.section_end) AS section,
               any_value(g.is_corridor) AS is_corridor,
               avg((speed_median < {slow})::INT) FILTER (WHERE period IN ('am_peak', 'pm_peak')) AS slow_share_peak,
               avg((speed_median < {slow})::INT) FILTER (WHERE period = 'am_peak') AS slow_share_am,
               avg((speed_median < {slow})::INT) FILTER (WHERE period = 'pm_peak') AS slow_share_pm,
               avg((speed_median < {slow})::INT) FILTER (WHERE period = 'weekend') AS slow_share_weekend,
               avg((speed_median < {slow})::INT) FILTER (WHERE period = 'holiday') AS slow_share_holiday,
               avg((speed_median < {slow})::INT) AS slow_share_all,
               avg(speed_median) FILTER (WHERE period IN ('am_peak', 'pm_peak')) AS speed_peak_mean,
               avg(pcu) FILTER (WHERE period IN ('am_peak', 'pm_peak')) * 12 AS flow_peak_pcu_hr
        FROM read_parquet('{P}/bottleneck_ts.parquet') b
        JOIN read_parquet('{P}/gantries.parquet') g USING (gantry_id)
        WHERE speed_median IS NOT NULL
        GROUP BY b.gantry_id, b.direction
    """).df()
    rank["rank"] = rank.slow_share_peak.rank(ascending=False, method="first").astype(int)
    rank = rank.sort_values("rank")
    rank.to_parquet(DATA_PROCESSED / "bottleneck_ranking.parquet", index=False)
    corr = rank[rank.is_corridor]
    log.info("瓶頸排名前 10：%s", rank.head(10)[["gantry_id", "section", "slow_share_peak"]].to_dict("records"))
    log.info("廊道門架排名：%s", corr[["gantry_id", "rank", "slow_share_peak"]].to_dict("records"))
    return rank


def build_composition(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any]) -> pd.DataFrame:
    """廊道門架各時段通過旅次的組成（依規則分群）。時段以通過該門架的時間判斷。"""
    comp = con.execute(f"""
        WITH cal AS (SELECT * FROM read_parquet('{P}/calendar.parquet')),
        p AS (
            SELECT p.gantry_id, {segment_sql(cfg, 't.trip_length', 't.vehicle_type')} AS segment,
                   {_period_from_ts('p.pass_ts', cfg)} AS period
            FROM read_parquet('{P}/trip_passes.parquet') p
            JOIN read_parquet('{P}/corridor_trips.parquet') t USING (trip_id)
            JOIN cal ON cal.date = CAST(p.pass_ts AS DATE)
        )
        SELECT gantry_id, period, segment, count(*) AS trips FROM p GROUP BY ALL
    """).df()
    g = pd.read_parquet(DATA_PROCESSED / "gantries.parquet").query("is_corridor")
    comp = comp.merge(g[["gantry_id", "direction", "corridor_order", "section_start", "section_end"]],
                      on="gantry_id")
    comp["label"] = (comp.direction.map(DIRECTION_ZH) + "　" + comp.section_start + "→"
                     + comp.section_end + "（" + comp.gantry_id + "）")
    comp["share"] = comp.trips / comp.groupby(["gantry_id", "period"]).trips.transform("sum")
    comp.to_parquet(DATA_PROCESSED / "peak_composition.parquet", index=False)
    return comp


def _period_from_ts(ts: str, cfg: dict[str, Any]) -> str:
    """與模組 01 相同的時段判斷（需 JOIN calendar AS cal）。"""
    def m(x: str) -> int:
        h, mm = x.split(":")
        return int(h) * 60 + int(mm)
    tw = cfg["time_windows"]
    mod = f"(hour({ts}) * 60 + minute({ts}))"
    return (f"CASE WHEN cal.is_holiday THEN 'holiday' WHEN cal.is_weekend THEN 'weekend' "
            f"WHEN {mod} >= {m(tw['morning_peak'][0])} AND {mod} < {m(tw['morning_peak'][1])} THEN 'am_peak' "
            f"WHEN {mod} >= {m(tw['evening_peak'][0])} AND {mod} < {m(tw['evening_peak'][1])} THEN 'pm_peak' "
            f"ELSE 'offpeak' END")


def build_sankey(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any], rank: pd.DataFrame,
                 top_n: int = 8) -> tuple[pd.DataFrame, str, str]:
    """最嚴重的廊道瓶頸門架，在其較壅塞的尖峰時段：入口交流道 → 門架 → 出口交流道。"""
    worst = rank[rank.is_corridor].iloc[0]
    period = "am_peak" if worst.slow_share_am >= worst.slow_share_pm else "pm_peak"
    gid = worst.gantry_id
    od = con.execute(f"""
        WITH cal AS (SELECT * FROM read_parquet('{P}/calendar.parquet'))
        SELECT t.entry_ic, t.exit_ic, count(*) AS trips
        FROM read_parquet('{P}/trip_passes.parquet') p
        JOIN read_parquet('{P}/corridor_trips.parquet') t USING (trip_id)
        JOIN cal ON cal.date = CAST(p.pass_ts AS DATE)
        WHERE p.gantry_id = '{gid}' AND {_period_from_ts('p.pass_ts', cfg)} = '{period}'
        GROUP BY ALL
    """).df()
    top_in = set(od.groupby("entry_ic").trips.sum().nlargest(top_n).index)
    top_out = set(od.groupby("exit_ic").trips.sum().nlargest(top_n).index)
    od["src"] = np.where(od.entry_ic.isin(top_in), od.entry_ic, "其他入口") + "（入）"
    od["dst"] = np.where(od.exit_ic.isin(top_out), od.exit_ic, "其他出口") + "（出）"
    node = f"{gid} 瓶頸"
    flows = pd.concat([
        od.groupby("src").trips.sum().reset_index().rename(columns={"src": "source", "trips": "value"})
          .assign(target=node),
        od.groupby("dst").trips.sum().reset_index().rename(columns={"dst": "target", "trips": "value"})
          .assign(source=node),
    ])[["source", "target", "value"]].assign(gantry_id=gid, period=period)
    flows.to_parquet(DATA_PROCESSED / "sankey_flows.parquet", index=False)
    return flows, gid, period


def bpr(x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """BPR 函數的 t/t0 = 1 + α (v/c)^β。"""
    return 1 + alpha * np.power(x, beta)


def fit_speed_flow(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any]) -> dict[str, dict[str, float]]:
    """對每個廊道門架擬合 BPR：t = t0 · [1 + α (v/c)^β]。

    - 以 agg_minutes（預設 15 分鐘）彙總：v = PCU/小時，車速取時段平均
    - 排除夜間（exclude_before_hour 之前）與有事故／施工的時段：這些時段的低車速並非容量造成
    - c：觀測流量的 capacity_quantile 分位數
    - t0：v/c < free_flow_max_vc 時段的車速中位數（自由流車速）換算的旅行時間（以門架代表長度計）
    - α、β：依 v/c 分組（bin_width_vc），以各組 t/t0 中位數做加權（√n）非線性最小平方擬合，
      描述「某流量下的典型旅行時間」，供模組 07 估計降載後的平均延滯變化
    - 同時報告兩種 R²：r2_binned（分組中位數）與 r2_obs（個別 15 分鐘觀測）。
      壅塞時觀測流量反而下降（速度–流量曲線向後彎），且車速受下游回堵影響（限制 L4），
      單調的 BPR 無法解釋個別時段的變異，因此 r2_obs 偏低，須於報告中說明。
    """
    sf = cfg["speed_flow"]
    agg = int(sf["agg_minutes"])
    pts = con.execute(f"""
        SELECT b.gantry_id, time_bucket(INTERVAL '{agg} minutes', ts) AS t,
               sum(pcu) * 60.0 / {agg} AS v, avg(speed_median) AS speed,
               any_value(period) AS period, any_value(g.seg_km) AS seg_km,
               bool_or(has_incident OR has_roadwork) AS has_event
        FROM read_parquet('{P}/bottleneck_ts.parquet') b
        JOIN read_parquet('{P}/gantries.parquet') g USING (gantry_id)
        WHERE g.is_corridor GROUP BY b.gantry_id, t
        HAVING count(speed_median) = {agg // 5}
    """).df()
    keep = pts.t.dt.hour >= sf["exclude_before_hour"]
    if sf["exclude_events"]:
        keep &= ~pts.has_event
    pts = pts[keep]
    params: dict[str, dict[str, float]] = {}
    out = []
    for gid, d in pts.groupby("gantry_id"):
        c = float(d.v.quantile(sf["capacity_quantile"]))
        d = d.assign(vc=d.v / c)
        v0 = float(d[d.vc < sf["free_flow_max_vc"]].speed.median())
        d = d.assign(t_ratio=v0 / d.speed)
        w = sf["bin_width_vc"]
        d["vc_bin"] = (d.vc / w).round() * w
        bins = d.groupby("vc_bin").agg(t_ratio=("t_ratio", "median"), n=("t_ratio", "size")).reset_index()
        bins = bins[bins.n >= sf["min_bin_n"]]
        (alpha, beta), _ = curve_fit(bpr, bins.vc_bin.values, bins.t_ratio.values, p0=[0.15, 4.0],
                                     sigma=1 / np.sqrt(bins.n.values), bounds=([0, 1], [20, 12]),
                                     maxfev=20000)

        def r2(y: pd.Series, x: pd.Series) -> float:
            pred = bpr(x.values, alpha, beta)
            ss_tot = float(((y - y.mean()) ** 2).sum())
            return round(1 - float(((y - pred) ** 2).sum()) / ss_tot, 4) if ss_tot > 0 else float("nan")

        seg_km = float(d.seg_km.iloc[0])
        params[gid] = {
            "free_speed_kmh": round(v0, 2), "seg_km": seg_km,
            "t0_sec": round(seg_km / v0 * 3600, 2), "capacity_pcu_hr": round(c, 1),
            "alpha": round(float(alpha), 4), "beta": round(float(beta), 4),
            "r2": r2(bins.t_ratio, bins.vc_bin), "r2_obs": r2(d.t_ratio, d.vc),
            "beta_at_bound": bool(beta > 11.99),
            "n_obs": int(len(d)), "n_bins": int(len(bins)), "agg_minutes": agg,
        }
        out.append(d.assign(t_ratio_fit=bpr(d.vc.values, alpha, beta)))
        log.info("BPR %s：v0=%.1f km/h, c=%.0f PCU/h, α=%.3f, β=%.2f, R²(分組)=%.3f, R²(觀測)=%.3f",
                 gid, v0, c, alpha, beta, params[gid]["r2"], params[gid]["r2_obs"])
    pd.concat(out).drop(columns=["seg_km"]).to_parquet(DATA_PROCESSED / "speed_flow_points.parquet", index=False)
    (DATA_PROCESSED / "speed_flow_params.json").write_text(
        json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    return params


def main() -> None:
    cfg = load_config()
    con = duckdb.connect()
    hm = build_heatmap(con, cfg)
    rank = build_ranking(con, cfg)
    comp = build_composition(con, cfg)
    flows, gid, period = build_sankey(con, cfg, rank)
    params = fit_speed_flow(con, cfg)

    # 圖表
    kms = [g["km"] for d in cfg["gantries"].values() for g in d]
    slow = cfg["diagnosis"]["slow_speed_kmh"]
    for d in ("N", "S"):
        save_fig(figures.speed_heatmap(hm, d, ("weekday", "weekend", "holiday"), slow,
                                       (min(kms), max(kms))),
                 FIGURES / f"02_speed_heatmap_{d}.html")
    save_fig(figures.bottleneck_rank_bar(rank), FIGURES / "02_bottleneck_ranking.html")
    for per in ("am_peak", "pm_peak"):
        save_fig(figures.composition_bar(comp, per), FIGURES / f"02_composition_{per}.html")
    save_fig(figures.sankey(flows, f"{gid}（{PERIOD_ZH[period]}）的入口與出口交流道"),
             FIGURES / "02_sankey.html")
    g = pd.read_parquet(DATA_PROCESSED / "gantries.parquet").query("is_corridor")
    order = g.sort_values(["direction", "corridor_order"]).gantry_id.tolist()
    pts = pd.read_parquet(DATA_PROCESSED / "speed_flow_points.parquet")
    save_fig(figures.bpr_fit_plot(pts, params, order, {}), FIGURES / "02_bpr_fit.html")

    # 摘要（RQ1）
    peak_short = comp[comp.period.isin(["am_peak", "pm_peak"])]
    short_share = (peak_short[peak_short.segment == "short"].groupby("gantry_id").trips.sum()
                   / peak_short.groupby("gantry_id").trips.sum()).round(4).to_dict()
    summary = {
        "top10": rank.head(10)[["gantry_id", "section", "slow_share_peak", "slow_share_am",
                                "slow_share_pm"]].round(4).to_dict("records"),
        "corridor_rank": rank[rank.is_corridor][["gantry_id", "rank", "slow_share_peak"]]
                         .round(4).to_dict("records"),
        "worst_corridor_gantry": gid, "worst_corridor_period": period,
        "peak_short_trip_share_by_gantry": short_share,
    }
    (DATA_PROCESSED / "diagnosis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("尖峰短程旅次占比：%s", short_share)
    log.info("完成")


if __name__ == "__main__":
    main()
