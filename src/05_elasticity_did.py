"""模組 5：連假暫停 20km 優惠的彈性實證（劑量反應型 DID，選用）。

自然實驗：連續假期改採單一費率、取消 20km 優惠，短程旅次的通行費由 0 變為正值，
長途旅次反而因單一費率較低而略降，形成跨 OD 的「價格變動劑量」差異。

設計：
- 分析單位：OD 對 × 日（只取小型車 31、32；排除夜間 0–5 時出發的旅次，因連假夜間免費）
- 處理日：暫停優惠的連假，排除首尾日（返鄉、出遊潮集中）；對照日：研究期間的一般週末
- 劑量：%ΔGC_od = ΔToll_od / GC_od，GC = toll + 油耗成本 × L + VOT × T（T 為一般週末的中位旅行時間）
- 迴歸：log(trips_od,d) = α_od + γ_d + β · (%ΔGC_od × suspend_d) + ε，標準誤依 OD 群聚
  β 即一般化成本彈性的估計值
- 穩健性：
  (R1) 加入「距離帶 × 日」固定效果，只用同距離帶內的劑量差異識別（緩和連假長途旅次增加的組成偏誤）
  (R2) 只用短程（< 20 km）OD
  (R3) 安慰劑：把連假前一個週末當作假處理日（只用對照日樣本）；若顯著，代表平行趨勢假設可疑
  (R4) 鄰近對照：只用連假前後 near_control_days 天內的一般週末作為對照，降低季節差異

輸出：elasticity_estimates.json、did_panel.parquet、reports/figures/05_*.html
用法：python src/05_elasticity_did.py
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

import figures
from common import DATA_PROCESSED, FIGURES, load_config, setup_logging, sql_path
from viz import save_fig

log = setup_logging("did", DATA_PROCESSED / "did.log")
P = sql_path(DATA_PROCESSED)


def build_panel(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any]) -> tuple[pd.DataFrame, list[dt.date], list[dt.date]]:
    """建立 OD × 日 面板與劑量。"""
    cal = pd.read_parquet(DATA_PROCESSED / "calendar.parquet")
    cal["date"] = pd.to_datetime(cal.date).dt.date
    # 處理日：暫停優惠的連假，排除首尾日
    treated: list[dt.date] = []
    for h in cfg.get("holidays") or []:
        if not h.get("suspend_free_km"):
            continue
        s, e = dt.date.fromisoformat(h["start"]), dt.date.fromisoformat(h["end"])
        treated += [s + dt.timedelta(days=i) for i in range(1, (e - s).days)]
    treated = [d for d in treated if d in set(cal.date)]
    control = [d for d in cal[cal.is_weekend & ~cal.is_holiday].date]
    days = sorted(treated + control)
    days_sql = ", ".join(f"DATE '{d}'" for d in days)

    pb, gc = cfg["pricing_baseline"], cfg["generalized_cost"]
    rate, long_rate = pb["rates"]["small"]["standard"], pb["rates"]["small"]["long"]
    hol_rate = (cfg.get("holiday_rate_override") or {}).get("small", rate)
    fuel, vot = gc["fuel_cost_ntd_per_km"]["small"], gc["value_of_time_ntd_per_hr"]["small"]
    free_km, long_km = pb["free_km"], pb["long_distance_threshold_km"]

    panel = con.execute(f"""
        SELECT entry_ic, exit_ic, CAST(t_origin AS DATE) AS date, count(*) AS trips,
               median(trip_length) AS L, median(epoch(t_dest - t_origin)) AS T_sec
        FROM read_parquet('{P}/corridor_trips.parquet')
        WHERE vehicle_type IN (31, 32) AND hour(t_origin) >= 5
          AND CAST(t_origin AS DATE) IN ({days_sql})
        GROUP BY ALL
    """).df()
    panel["date"] = pd.to_datetime(panel.date).dt.date
    panel["suspend"] = panel.date.isin(set(treated)).astype(int)
    # OD 層級的劑量：以一般週末的中位長度與旅行時間計算
    base = (panel[panel.suspend == 0].groupby(["entry_ic", "exit_ic"])
            .agg(L=("L", "median"), T_sec=("T_sec", "median"), base_trips=("trips", "mean"), n_days=("trips", "size"))
            .reset_index())
    min_trips = cfg.get("did", {}).get("min_mean_daily_trips", 20)
    base = base[(base.base_trips >= min_trips) & (base.n_days >= len(control) * 0.8)]
    toll_norm = rate * np.maximum(0, np.minimum(base.L, long_km) - free_km) + long_rate * np.maximum(0, base.L - long_km)
    toll_hol = hol_rate * base.L
    base["gc_base"] = toll_norm + fuel * base.L + vot * base.T_sec / 3600
    base["d_toll"] = toll_hol - toll_norm
    base["pct_dgc"] = base.d_toll / base.gc_base
    base["dist_band"] = pd.cut(base.L, [0, 10, 20, 30, 50, 100, 1000], labels=False)
    panel = panel.drop(columns=["L", "T_sec"]).merge(
        base[["entry_ic", "exit_ic", "L", "gc_base", "d_toll", "pct_dgc", "dist_band"]], on=["entry_ic", "exit_ic"])
    # 補齊 OD × 日（沒有旅次的日子記為 0，取 log 時加 1）
    full = pd.MultiIndex.from_product([base.set_index(["entry_ic", "exit_ic"]).index, days],
                                      names=["od", "date"])
    panel["od"] = list(zip(panel.entry_ic, panel.exit_ic))
    panel = panel.set_index(["od", "date"]).reindex(full).reset_index()
    for c in ("L", "gc_base", "d_toll", "pct_dgc", "dist_band"):
        panel[c] = panel.groupby("od")[c].transform("first")
    panel["trips"] = panel.trips.fillna(0)
    panel["suspend"] = panel.date.isin(set(treated)).astype(int)
    panel["log_trips"] = np.log1p(panel.trips)
    panel["dose"] = panel.pct_dgc * panel.suspend
    panel["od_id"] = panel.od.astype(str)
    return panel, treated, control


def fit(panel: pd.DataFrame, extra_fe: str | None = None) -> dict[str, Any]:
    """PanelOLS：OD 與日期固定效果，標準誤依 OD 群聚。extra_fe 為額外的「群 × 日」固定效果欄位。"""
    d = panel.copy()
    d["date_ts"] = pd.to_datetime(d.date)
    if extra_fe:
        # 以「群 × 日」取代日期固定效果：在 other_effects 放入交互類別
        d["grp_day"] = d[extra_fe].astype(str) + "_" + d.date.astype(str)
        d = d.set_index(["od_id", "date_ts"])
        mod = PanelOLS(d.log_trips, d[["dose"]], entity_effects=True, other_effects=d[["grp_day"]])
    else:
        d = d.set_index(["od_id", "date_ts"])
        mod = PanelOLS(d.log_trips, d[["dose"]], entity_effects=True, time_effects=True)
    res = mod.fit(cov_type="clustered", cluster_entity=True)
    b, se = float(res.params["dose"]), float(res.std_errors["dose"])
    return {"beta": b, "se": se, "ci95": [b - 1.96 * se, b + 1.96 * se], "pvalue": float(res.pvalues["dose"]),
            "n_obs": int(res.nobs), "n_od": int(d.index.get_level_values(0).nunique()),
            "r2_within": float(res.rsquared_within)}


def main() -> None:
    cfg = load_config()
    con = duckdb.connect()
    panel, treated, control = build_panel(con, cfg)
    log.info("處理日 %s；對照日 %d 天；OD %d 個", treated, len(control), panel.od_id.nunique())
    if not treated:
        log.warning("研究期間沒有暫停優惠的連假（扣除首尾日後），無法估計")
        return
    panel.drop(columns=["od"]).to_parquet(DATA_PROCESSED / "did_panel.parquet", index=False)

    results = {"main": fit(panel), "R1_distband_x_day_fe": fit(panel, "dist_band"),
               "R2_short_only": fit(panel[panel.L < cfg["segments"]["short_km"]])}
    # R3 安慰劑：每個連假前一個週末（且不在連假內）作為假處理日，只用對照日樣本
    placebo_days = set()
    for h in cfg.get("holidays") or []:
        s = dt.date.fromisoformat(h["start"])
        for back in range(1, 8):
            d = s - dt.timedelta(days=back)
            if d in set(control):
                placebo_days.add(d)
    pl = panel[panel.suspend == 0].copy()
    pl["dose"] = pl.pct_dgc * pl.date.isin(placebo_days).astype(int)
    if placebo_days:
        results["R3_placebo_prior_weekend"] = {**fit(pl), "placebo_days": sorted(str(d) for d in placebo_days)}
    # R4 鄰近對照：只用每個連假前後 near_control_days 天內的一般週末，降低季節差異
    near = int(cfg.get("did", {}).get("near_control_days", 14))
    hol_ranges = [(dt.date.fromisoformat(h["start"]), dt.date.fromisoformat(h["end"]))
                  for h in cfg.get("holidays") or [] if h.get("suspend_free_km")]
    near_ctrl = {d for d in control
                 if any(s - dt.timedelta(days=near) <= d <= e + dt.timedelta(days=near) for s, e in hol_ranges)}
    sub = panel[(panel.suspend == 1) | panel.date.isin(near_ctrl)]
    results["R4_near_controls"] = {**fit(sub), "control_days": sorted(str(d) for d in near_ctrl)}
    for k, r in results.items():
        log.info("%s：β = %.3f（SE %.3f，95%% CI [%.3f, %.3f]，p=%.3g，N=%d）", k, r["beta"], r["se"],
                 r["ci95"][0], r["ci95"][1], r["pvalue"], r["n_obs"])

    # 建議值：安慰劑檢定顯著（p < 0.05）代表平行趨勢可疑，不建議用 DID 估計值覆寫文獻值
    placebo = results.get("R3_placebo_prior_weekend")
    if placebo and placebo["pvalue"] < 0.05:
        recommended = {"beta": None, "ci95": None, "use_did": False,
                       "note": (f"安慰劑檢定顯著（β = {placebo['beta']:.3f}，p = {placebo['pvalue']:.2g}），平行趨勢假設可疑；"
                                "連假的旅次組成改變（返鄉、出遊增加、通勤消失）很可能使估計值高估價格反應的幅度。"
                                "建議維持文獻彈性，DID 結果僅作為彈性幅度的上界參考（限制 L8）。")}
    else:
        recommended = {"beta": results["R1_distband_x_day_fe"]["beta"], "ci95": results["R1_distband_x_day_fe"]["ci95"],
                       "use_did": True, "note": "採 R1（距離帶 × 日固定效果）為建議值；僅作為彈性合理區間的參考（限制 L8）"}
    log.info("建議：%s", recommended["note"])
    dose = panel.drop_duplicates("od_id")[["od_id", "L", "pct_dgc", "d_toll"]]
    out = {
        "description": "一般化成本彈性（log 旅次量對 %ΔGC 的係數）；連假暫停 20km 優惠之劑量反應 DID",
        "treated_days": [str(d) for d in treated], "control_days": [str(d) for d in control],
        "dose_summary": dose.pct_dgc.describe().round(4).to_dict(),
        "results": results,
        "recommended": recommended,
    }
    (DATA_PROCESSED / "elasticity_estimates.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    save_fig(figures.dose_response_fig(panel), FIGURES / "05_dose_response.html")
    log.info("完成")




if __name__ == "__main__":
    main()
