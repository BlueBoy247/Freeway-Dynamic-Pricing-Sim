"""模組 2：瓶頸診斷與速度–流量模型。

輸入：data/processed/{bottleneck_ts, gantries, corridor_trips, trip_passes}.parquet
輸出（data/processed/）：
- speed_heatmap.parquet：方向 × 日型 × 5 分鐘時段 × 門架的平均車速與壅塞占比（熱力圖用）
- bottleneck_ranking.parquet：國 1 主線各門架的壅塞排名
- peak_composition.parquet：廊道門架各時段的車流組成（短程／中程／長途／重型貨運）
- sankey_flows.parquet：各廊道門架 × 時段的「入口 → 門架 → 出口」每日平均旅次（is_default = 最嚴重瓶頸的較塞尖峰）
- speed_flow_points.parquet：BPR 擬合使用的 15 分鐘觀測點（v/c、t/t0）
- speed_flow_params.json：各廊道門架的 BPR 參數（t0、c、α、β、R²）
- queue_inputs.parquet、queue_params.json、queue_validation.parquet：瓶頸點排隊模型（config queue_model）
  的每平日 × 5 分鐘疏解量 D、排隊車輛 Q、到達量 λ，參數與 M06A 旅行時間驗證
圖表：reports/figures/02_*.html

用法：python src/02_bottleneck_diagnosis.py [--queue-only | --sankey-only]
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


SANKEY_PERIODS: tuple[str, ...] = ("am_peak", "pm_peak", "offpeak", "weekend", "holiday")


def build_sankey(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any], rank: pd.DataFrame,
                 top_n: int = 8) -> tuple[pd.DataFrame, str, str]:
    """各廊道門架 × 時段：入口交流道 → 門架 → 出口交流道（每日平均旅次）。

    - 時段同模組 01（平日早尖峰、晚尖峰、離峰、一般假日、連續假期），依通過該門架的時刻判斷
    - value = 研究期間累計旅次 ÷ 該日型的天數（平日、一般假日、連續假期各自計算）
    - 每個「門架 × 時段」各取旅次最多的 top_n 個入口與出口，其餘併為「其他入口／其他出口」
    - is_default 標示預設顯示的組合：最嚴重的廊道瓶頸門架，在其較壅塞的尖峰時段
    """
    worst = rank[rank.is_corridor].iloc[0]
    d_period = "am_peak" if worst.slow_share_am >= worst.slow_share_pm else "pm_peak"
    d_gid = worst.gantry_id
    od = con.execute(f"""
        WITH cal AS (SELECT * FROM read_parquet('{P}/calendar.parquet') WHERE in_study),
             ndays AS (SELECT count(*) FILTER (WHERE NOT is_weekend AND NOT is_holiday) AS n_weekday,
                              count(*) FILTER (WHERE is_weekend AND NOT is_holiday) AS n_weekend,
                              count(*) FILTER (WHERE is_holiday) AS n_holiday FROM cal),
             g AS (SELECT gantry_id FROM read_parquet('{P}/gantries.parquet') WHERE is_corridor),
             od AS (
                SELECT p.gantry_id, {_period_from_ts('p.pass_ts', cfg)} AS period, t.entry_ic, t.exit_ic,
                       count(*) AS trips
                FROM read_parquet('{P}/trip_passes.parquet') p
                JOIN g USING (gantry_id)
                JOIN read_parquet('{P}/corridor_trips.parquet') t USING (trip_id)
                JOIN cal ON cal.date = CAST(p.pass_ts AS DATE)
                GROUP BY ALL)
        SELECT od.*, trips / CASE WHEN period = 'weekend' THEN n_weekend WHEN period = 'holiday' THEN n_holiday
                                  ELSE n_weekday END AS daily
        FROM od, ndays
    """).df()
    out = []
    for (gid, period), d in od.groupby(["gantry_id", "period"]):
        top_in = set(d.groupby("entry_ic").daily.sum().nlargest(top_n).index)
        top_out = set(d.groupby("exit_ic").daily.sum().nlargest(top_n).index)
        src = np.where(d.entry_ic.isin(top_in), d.entry_ic, "其他入口") + "（入）"
        dst = np.where(d.exit_ic.isin(top_out), d.exit_ic, "其他出口") + "（出）"
        node = f"{gid} 門架"
        out += [d.assign(source=src).groupby("source").daily.sum().reset_index()
                 .rename(columns={"daily": "value"}).assign(target=node),
                d.assign(target=dst).groupby("target").daily.sum().reset_index()
                 .rename(columns={"daily": "value"}).assign(source=node)]
        out[-1]["gantry_id"] = out[-2]["gantry_id"] = gid
        out[-1]["period"] = out[-2]["period"] = period
    flows = pd.concat(out)[["source", "target", "value", "gantry_id", "period"]]
    flows = flows[flows.period.isin(SANKEY_PERIODS)].reset_index(drop=True)
    flows["is_default"] = (flows.gantry_id == d_gid) & (flows.period == d_period)
    flows.to_parquet(DATA_PROCESSED / "sankey_flows.parquet", index=False)
    return flows, d_gid, d_period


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


def build_queue_model(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any]) -> dict[str, Any]:
    """建立瓶頸的點排隊模型輸入（每個平日 × 5 分鐘），並以 M06A 單車旅行時間驗證延滯。

    - 每車延滯 w(t) = Σ_排隊路段 max(0, L/v − L/v_free)（小時）；v 為 M05A 路段中位數車速，
      v_free 為平日 06–21 時車速的 free_speed_quantile 分位數；w 小於 min_delay_sec 時視為 0
    - 疏解量 D：疏解門架（head_gantry）每 5 分鐘的 PCU
    - 排隊車輛 Q = D 流率 × w（點排隊：最後一輛車的等候時間 = Q / 疏解率）
    - 到達量 λ_k = D_k + Q_{k+1} − Q_k（Newell 累積曲線反推，同日內計算，日界 Q 視為 0）
    - 驗證：M06A 小客車（31）在 validation_od 兩門架間的旅行時間中位數，扣除自由流旅行時間後，
      與路段車速推算的延滯比較（平日 × 15 分鐘時段）

    輸出：queue_inputs.parquet（bottleneck, date, k, D, Q, lam, w_sec）、
          queue_validation.parquet、queue_params.json
    """
    qm = cfg["queue_model"]
    h0, h1 = qm["validation_hours"]
    rows, vals, params = [], [], {}
    days_sql = f"SELECT date FROM read_parquet('{P}/calendar.parquet') WHERE is_weekday AND in_study"
    for b in qm["bottlenecks"]:
        secs = pd.DataFrame(b["sections"])
        con.register("secs", secs)
        sp = con.execute(f"""
            SELECT gantry_id, CAST(ts AS DATE) AS date, (hour(ts) * 60 + minute(ts)) // 5 AS k, speed_median AS v
            FROM read_parquet('{P}/bottleneck_ts.parquet')
            WHERE gantry_id IN (SELECT gantry_id FROM secs) AND CAST(ts AS DATE) IN ({days_sql})
        """).df()
        hr = (sp.k // 12)
        vfree = sp[(hr >= h0) & (hr < h1)].groupby("gantry_id").v.quantile(qm["free_speed_quantile"])
        sp = sp.merge(secs, on="gantry_id")
        sp["vf"] = sp.gantry_id.map(vfree)
        sp["excess_h"] = np.maximum(0, sp.length_km / sp.v - sp.length_km / sp.vf).fillna(0.0)
        w = sp.pivot_table(index=["date", "k"], columns="gantry_id", values="excess_h", aggfunc="sum")
        # 補齊每日 288 個時段（缺值 = 無延滯）
        dates = sorted(sp.date.unique())
        full = pd.MultiIndex.from_product([dates, range(288)], names=["date", "k"])
        w = w.reindex(full).fillna(0.0)
        sec_cols = [s for s in secs.gantry_id]
        w_tot = w[sec_cols].sum(axis=1)
        flow = con.execute(f"""
            SELECT CAST(ts AS DATE) AS date, (hour(ts) * 60 + minute(ts)) // 5 AS k, CAST(pcu AS DOUBLE) AS D
            FROM read_parquet('{P}/bottleneck_ts.parquet')
            WHERE gantry_id = '{b["head_gantry"]}' AND CAST(ts AS DATE) IN ({days_sql})
        """).df().groupby(["date", "k"]).D.sum().reindex(full).fillna(0.0)
        df = pd.DataFrame({"D": flow, "w_h": w_tot}).reset_index()
        df.loc[df.w_h * 3600 < qm["min_delay_sec"], "w_h"] = 0.0
        df["Q"] = df.D * 12 * df.w_h                       # D（PCU/5 分）× 12 = 流率（PCU/hr）
        q_next = df.groupby("date").Q.shift(-1).fillna(0.0)
        df["lam"] = df.D + q_next - df.Q
        df["w_sec"] = df.w_h * 3600
        df.insert(0, "bottleneck", b["name"])
        rows.append(df[["bottleneck", "date", "k", "D", "Q", "lam", "w_sec"]])

        # --- 驗證：M06A 單車旅行時間 ---
        g_up, g_dn = b["validation_od"]
        L_val = float(secs.length_km.sum())
        vf_val = float((secs.length_km.sum()) / (secs.length_km / secs.gantry_id.map(vfree)).sum())
        tt0_min = L_val / vf_val * 60
        m06 = con.execute(f"""
            WITH u AS (SELECT trip_id, pass_ts FROM read_parquet('{P}/trip_passes.parquet') WHERE gantry_id = '{g_up}'),
                 d AS (SELECT trip_id, pass_ts FROM read_parquet('{P}/trip_passes.parquet') WHERE gantry_id = '{g_dn}')
            SELECT CAST(u.pass_ts AS DATE) AS date, (hour(u.pass_ts) * 60 + minute(u.pass_ts)) // 15 AS bin15,
                   greatest(median(epoch(d.pass_ts - u.pass_ts)) / 60.0 - {tt0_min}, 0) AS m06a_delay_min,
                   count(*) AS n
            FROM u JOIN d USING (trip_id)
            JOIN read_parquet('{P}/corridor_trips.parquet') t USING (trip_id)
            WHERE t.vehicle_type = 31 AND d.pass_ts > u.pass_ts AND epoch(d.pass_ts - u.pass_ts) < 3600
              AND CAST(u.pass_ts AS DATE) IN ({days_sql})
            GROUP BY ALL
        """).df()
        sec_delay = (w_tot.reset_index(name="w_h").assign(bin15=lambda x: x.k // 3)
                     .groupby(["date", "bin15"]).w_h.mean().mul(60).rename("section_delay_min").reset_index())
        v = m06.merge(sec_delay, on=["date", "bin15"])
        v = v[(v.bin15 >= h0 * 4) & (v.bin15 < h1 * 4) & (v.n >= 20)].assign(bottleneck=b["name"])
        vals.append(v)
        corr = float(np.corrcoef(v.m06a_delay_min, v.section_delay_min)[0, 1])
        mae = float((v.m06a_delay_min - v.section_delay_min).abs().mean())

        queued = df[df.Q > 0]
        params[b["name"]] = {
            "head_gantry": b["head_gantry"], "sections": b["sections"], "validation_od": b["validation_od"],
            "free_speed_kmh": {k: round(float(x), 2) for k, x in vfree.items()},
            "free_tt_min": round(tt0_min, 3),
            "n_days": len(dates),
            "discharge_pcu_hr_median": round(float(queued.D.median() * 12), 1),
            "discharge_pcu_hr_p90": round(float(queued.D.quantile(0.9) * 12), 1),
            "queue_share_of_bins": round(float((df.Q > 0).mean()), 4),
            "mean_daily_delay_pcu_hr": round(float(df.Q.sum() * 5 / 60 / len(dates)), 1),
            "max_queue_pcu_p50_daily": round(float(df.groupby("date").Q.max().median()), 1),
            "validation": {"corr": round(corr, 4), "mae_min": round(mae, 3), "n_bins": int(len(v)),
                           "m06a_mean_min": round(float(v.m06a_delay_min.mean()), 3),
                           "section_mean_min": round(float(v.section_delay_min.mean()), 3)},
        }
        log.info("排隊模型 %s：自由流 %s、疏解率中位數 %.0f PCU/hr、每平日延滯 %.0f PCU·hr、"
                 "驗證 corr=%.3f、MAE=%.2f 分", b["name"], params[b["name"]]["free_speed_kmh"],
                 params[b["name"]]["discharge_pcu_hr_median"], params[b["name"]]["mean_daily_delay_pcu_hr"],
                 corr, mae)
    pd.concat(rows).to_parquet(DATA_PROCESSED / "queue_inputs.parquet", index=False)
    pd.concat(vals).to_parquet(DATA_PROCESSED / "queue_validation.parquet", index=False)
    (DATA_PROCESSED / "queue_params.json").write_text(
        json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    return params


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--queue-only", action="store_true", help="只重建點排隊模型（queue_*.parquet）")
    ap.add_argument("--sankey-only", action="store_true", help="只重建桑基圖產物（sankey_flows.parquet）")
    args = ap.parse_args()
    cfg = load_config()
    con = duckdb.connect()
    if args.sankey_only:
        flows, gid, period = build_sankey(con, cfg, pd.read_parquet(DATA_PROCESSED / "bottleneck_ranking.parquet"))
        save_fig(figures.sankey(flows[flows.is_default], f"{gid}（{PERIOD_ZH[period]}）的入口與出口交流道"),
                 FIGURES / "02_sankey.html")
        return
    if cfg.get("queue_model", {}).get("enabled"):
        build_queue_model(con, cfg)
    if args.queue_only:
        return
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
    save_fig(figures.sankey(flows[flows.is_default], f"{gid}（{PERIOD_ZH[period]}）的入口與出口交流道"),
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
