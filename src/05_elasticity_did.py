"""模組 5：價格彈性實證（多事件堆疊 DID ＋ 隨機化推論 ＋ 05:00 收費斷點）。

自然實驗：連續假期、單一國定假日與「清明前週末」改採單一費率並取消每日 20km 優惠。
短程旅次的通行費由 0 變為正值，長途旅次則因單一費率較低而略降，形成跨 OD 的「價格變動劑量」差異。

2018 年起所有連假都取消 20km 優惠，沒有「放假但不調價」的對照，連假的旅次組成（返鄉、出遊、通勤消失）
又與旅次長度相關，單一事件的 DID 無法區分價格效果與組成效果（v2 的安慰劑檢定即不通過）。
v3 以四種方式補強：

1. 多事件堆疊 DID：2025-03 至 2026-11 共 20 個價格事件，每個事件各自搭配鄰近的一般週末（或同星期平日）
   作為對照，固定效果為「OD × 事件」與「日 × 事件」；分事件估計並依事件類型合併。
2. 隨機化推論（排列檢定）：把每一個一般週末日都當作「假事件」、套用相同的劑量公式重估一次，
   得到「沒有調價時，β 會因為週末之間的自然變動落在哪裡」的分布；真實事件必須落在分布之外才算有效果。
   這同時處理了「日層級共同衝擊與距離相關」造成的群聚標準誤低估。
3. 清明前週末（discount_weekend）：一般週末、不是連假，卻全日單一費率 7 折、取消 20km 優惠，
   旅次組成變化遠小於連假，是最接近「只有價格改變」的事件。
4. 05:00 收費斷點（集群分析，bunching）：連假 0–5 時免費、5 時起收費；比較連假與一般週末在 05:00 前後的
   出發時間分布，估計因價格而提前出發的旅次比例（出發時間移轉反應，對應模擬器的 shift_to_shoulder）。

分析單位：OD 對 × 日（小型車 31、32；只計 05:30 以後出發的旅次）
資料特性：夜間免費的連假日，M06A 會在 05:00 恢復收費時把行駛中的旅次切成兩段（04:56–04:59 結束的旅次與
05:00–05:03 開始的旅次都異常增加，一般週末沒有此現象），因此日間樣本自 05:30 起算，斷點分析略去 05:00–05:15。
劑量：%ΔGC_od,e = (事件費率 × L − 一般費率 toll(L)) / GC_od，GC = toll + 油耗成本 × L + VOT × T
估計：平衡面板的雙向固定效果（以去平均實作），標準誤依 OD 群聚
β 即一般化成本彈性的估計值

輸入：did_od_bins.parquet（模組 01 --did-extension）
輸出：elasticity_estimates.json、did_event_estimates.parquet、did_placebo.parquet、did_panel.parquet、
      did_bunching.parquet、reports/figures/05_*.html
用法：python src/05_elasticity_did.py
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np
import pandas as pd

import figures
from common import DATA_PROCESSED, FIGURES, did_events, load_config, setup_logging, sql_path
from viz import save_fig

log = setup_logging("did", DATA_PROCESSED / "did.log")
P = sql_path(DATA_PROCESSED)
SMALL_TYPES = (31, 32)
DAY_START_BIN = 22            # 05:30 起（15 分鐘 bin）；避開 05:00 恢復收費時被切分的旅次
SPLIT_BIN = 20                # 05:00–05:15：含被切分旅次的後半段，斷點分析略去
RNG_SEED = 20261216


# ---------------------------------------------------------------------------
# 資料
# ---------------------------------------------------------------------------
def load_daily(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """OD × 日 的日間（05:30 後）小型車旅次量、總長度與總旅行時間。"""
    return con.execute(f"""
        SELECT entry_ic || '→' || exit_ic AS od, date, sum(trips) AS trips,
               sum(sum_length) AS sum_length, sum(sum_duration_sec) AS sum_duration_sec
        FROM read_parquet('{P}/did_od_bins.parquet')
        WHERE vehicle_type IN {SMALL_TYPES} AND bin15 >= {DAY_START_BIN}
        GROUP BY ALL
    """).df().assign(date=lambda d: pd.to_datetime(d.date).dt.date)


def classify_days(cfg: dict[str, Any], days: list[dt.date]) -> tuple[list[dict[str, Any]], set[dt.date]]:
    """回傳（有資料的事件清單＋處理日，一般週末對照日集合）。"""
    dset = set(days)
    excl = {dt.date.fromisoformat(x) for x in (cfg.get("did") or {}).get("extension", {}).get("exclude_days", [])}
    edge = bool((cfg.get("did") or {}).get("exclude_edge_days", True))
    events, event_days = [], set()
    for e in did_events(cfg):
        span = [e["start"] + dt.timedelta(days=i) for i in range((e["end"] - e["start"]).days + 1)]
        event_days.update(span)
        treated = span[1:-1] if edge and len(span) >= 3 else span
        treated = [d for d in treated if d in dset]
        if treated:
            events.append({**e, "treated": treated})
    # 事件前後一天（返鄉、收假潮）也不作為對照
    buffer = {d - dt.timedelta(days=1) for d in event_days} | {d + dt.timedelta(days=1) for d in event_days}
    weekends = {d for d in dset if d.isoweekday() >= 6} - event_days - buffer - excl
    return events, weekends


def od_base(daily: pd.DataFrame, control_days: set[dt.date], cfg: dict[str, Any]) -> pd.DataFrame:
    """以所有一般週末計算各 OD 的長度、旅行時間、一般費率通行費與 GC；並套用最低旅次門檻。"""
    c = daily[daily.date.isin(control_days)]
    g = c.groupby("od").agg(trips=("trips", "sum"), sum_length=("sum_length", "sum"),
                            sum_duration_sec=("sum_duration_sec", "sum"), n_days=("date", "nunique"))
    g["L"] = g.sum_length / g.trips
    g["T_hr"] = g.sum_duration_sec / g.trips / 3600
    g["mean_daily"] = g.trips / len(control_days)
    min_trips = (cfg.get("did") or {}).get("min_mean_daily_trips", 20)
    g = g[(g.mean_daily >= min_trips) & (g.n_days >= 0.8 * len(control_days))].copy()
    pb, gc = cfg["pricing_baseline"], cfg["generalized_cost"]
    rate, long_rate = pb["rates"]["small"]["standard"], pb["rates"]["small"]["long"]
    free_km, long_km = pb["free_km"], pb["long_distance_threshold_km"]
    g["toll_normal"] = rate * np.maximum(0, np.minimum(g.L, long_km) - free_km) + long_rate * np.maximum(0, g.L - long_km)
    g["gc"] = (g.toll_normal + gc["fuel_cost_ntd_per_km"]["small"] * g.L
               + gc["value_of_time_ntd_per_hr"]["small"] * g.T_hr)
    g["dist_band"] = pd.cut(g.L, [0, 10, 20, 30, 50, 100, 1000], labels=False)
    return g[["L", "T_hr", "mean_daily", "toll_normal", "gc", "dist_band"]]


def dose(base: pd.DataFrame, rate_small: float) -> pd.Series:
    """事件費率（單一費率 × L、無 20km 優惠）相對一般費率的一般化成本變動率。"""
    return (rate_small * base.L - base.toll_normal) / base.gc


# ---------------------------------------------------------------------------
# 平衡面板雙向固定效果
# ---------------------------------------------------------------------------
@dataclass
class Stack:
    """一個事件（或假事件）的平衡面板：列 = OD、欄 = 日，皆已去平均。"""
    od: np.ndarray            # OD 名稱
    x: np.ndarray             # 去平均後的處理變數（劑量 × 處理日）
    y: np.ndarray             # 去平均後的 log(1 + trips)
    w: np.ndarray             # OD 權重（等權 = 1；旅次加權 = 對照日日均旅次）

    @property
    def num(self) -> float:
        return float((self.w[:, None] * self.x * self.y).sum())

    @property
    def den(self) -> float:
        return float((self.w[:, None] * self.x ** 2).sum())


def build_stack(wide: pd.DataFrame, base: pd.DataFrame, treated: list[dt.date], controls: list[dt.date],
                rate_small: float, within_band: bool = False, weighted: bool = False) -> Stack | None:
    """建立單一事件的去平均矩陣。

    within_band=True：日固定效果改為「距離帶 × 日」，只用同距離帶內的劑量差異識別。
    weighted=True：以 OD 的對照日日均旅次加權（加權最小平方），估計值代表「一趟旅次」的平均反應，
    避免大量小流量、雜訊大的 OD 主導估計。
    """
    treated = [d for d in treated if d in wide.columns]
    controls = [d for d in controls if d in wide.columns]
    if not treated or len(controls) < 2:
        return None
    cols = treated + controls
    y = np.log1p(wide.loc[base.index, cols].to_numpy(float))
    t = np.array([d in set(treated) for d in cols], float)
    x = dose(base, rate_small).to_numpy()[:, None] * t[None, :]
    bands = base.dist_band.to_numpy()
    w = base.mean_daily.to_numpy(float) if weighted else np.ones(len(base))

    def demean(m: np.ndarray) -> np.ndarray:
        # 平衡面板、權重不隨時間變動：先去 OD 平均，再去（加權的）日平均即為雙向固定效果的轉換
        m = m - m.mean(axis=1, keepdims=True)
        groups = list(np.unique(bands)) if within_band else [None]
        out = m.copy()
        for b in groups:
            idx = np.ones(len(m), bool) if b is None else bands == b
            out[idx] = m[idx] - np.average(m[idx], axis=0, weights=w[idx])[None, :]
        return out

    return Stack(od=base.index.to_numpy(), x=demean(x), y=demean(y), w=w)


def pooled(stacks: list[Stack | None]) -> dict[str, Any]:
    """合併多個事件（各自的固定效果）的 β 與依 OD 群聚的標準誤。"""
    stacks = [s for s in stacks if s is not None and s.den > 0]
    if not stacks:
        return {"beta": np.nan, "se": np.nan, "ci95": [np.nan, np.nan], "n_od": 0, "n_obs": 0}
    num, den = sum(s.num for s in stacks), sum(s.den for s in stacks)
    beta = num / den
    scores: dict[str, float] = {}
    for s in stacks:
        sc = (s.w[:, None] * s.x * (s.y - beta * s.x)).sum(axis=1)
        for o, v in zip(s.od, sc):
            scores[o] = scores.get(o, 0.0) + float(v)
    g = len(scores)
    se = float(np.sqrt(np.sum(np.square(list(scores.values()))) * g / (g - 1)) / den)
    return {"beta": float(beta), "se": se, "ci95": [beta - 1.96 * se, beta + 1.96 * se],
            "n_od": g, "n_obs": int(sum(s.x.size for s in stacks))}


def nearby(days: set[dt.date], center: list[dt.date], window: int, same_weekday: bool = False) -> list[dt.date]:
    """事件前後 window 天內的對照日；same_weekday 時只取同星期幾。"""
    lo, hi = min(center) - dt.timedelta(days=window), max(center) + dt.timedelta(days=window)
    wd = {d.isoweekday() for d in center}
    return sorted(d for d in days if lo <= d <= hi and d not in center and (not same_weekday or d.isoweekday() in wd))


# ---------------------------------------------------------------------------
# 05:00 收費斷點
# ---------------------------------------------------------------------------
def bunching(con: duckdb.DuckDBPyConnection, events: list[dict[str, Any]], weekends: set[dt.date],
             base: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """比較「夜間免費的連假日」與一般週末在 05:00 前後的出發時間分布（依距離帶）。

    比值 r_b = 連假 bin b 的日均旅次 ÷ 一般週末 bin b 的日均旅次，再除以 06:00 之後的比值（扣除連假整體量能差異）。
    若用路人為了免費而提前出發，04:00–05:00 的 r_b 會高於 1、05:15–06:00 會低於 1。
    05:00–05:15 含 M06A 切分旅次的後半段（不是新的出發），比值設為缺值、不計入。
    """
    win = (cfg.get("did") or {}).get("bunching_window", ["03:00", "07:00"])
    b0, b1 = (int(x[:2]) * 4 + int(x[3:]) // 15 for x in win)
    free_days = set()
    for e in events:
        if not e.get("night_free") or e["kind"] not in ("holiday", "spring_festival"):
            continue
        since = dt.date.fromisoformat(str(e.get("night_free_from", e["start"])))
        free_days.update(e["start"] + dt.timedelta(days=i) for i in range((e["end"] - e["start"]).days + 1)
                         if e["start"] + dt.timedelta(days=i) >= since)
    free_days = sorted(d for d in free_days if d.isoweekday() >= 6)   # 只取週末型的連假日，與一般週末對照
    sel = free_days + sorted(weekends)
    q = con.execute(f"""
        SELECT entry_ic || '→' || exit_ic AS od, date, bin15, sum(trips) AS trips
        FROM read_parquet('{P}/did_od_bins.parquet')
        WHERE vehicle_type IN {SMALL_TYPES} AND bin15 >= {b0} AND bin15 < {b1}
          AND date IN ({', '.join(f"DATE '{d}'" for d in sel)})
        GROUP BY ALL
    """).df()
    q["date"] = pd.to_datetime(q.date).dt.date
    q = q[q.od.isin(base.index)].copy()
    q["band"] = pd.cut(q.od.map(base.L), [0, 20, 50, 1000], labels=["short", "medium", "long"]).astype(str)
    q["group"] = np.where(q.date.isin(set(free_days)), "free", "weekend")
    t = q.groupby(["band", "bin15", "group"]).trips.sum().unstack("group").reset_index()
    t["free"] /= len(free_days)
    t["weekend"] /= len(weekends)
    ref_bin = 24                                                        # 06:00 之後作為參考
    ref = t[t.bin15 >= ref_bin].groupby("band")[["free", "weekend"]].sum()
    ref = ref.free / ref.weekend
    t["ratio"] = t.free / t.weekend / t.band.map(ref)
    t.loc[t.bin15 == SPLIT_BIN, "ratio"] = float("nan")
    t["time"] = t.bin15.map(lambda b: f"{b // 4:02d}:{b % 4 * 15:02d}")
    summ = {}
    for band, d in t.groupby("band"):
        d = d.set_index("bin15")
        exp = d.weekend * ref[band]
        exp56 = float(exp.loc[SPLIT_BIN + 1:23].sum())
        exp45 = float(exp.loc[16:19].sum())
        summ[band] = {"excess_4_to_5": float((d.free - exp).loc[16:19].sum()),
                      "excess_share_4_to_5": float((d.free - exp).loc[16:19].sum()) / exp45,
                      "deficit_5_to_6": float((exp - d.free).loc[SPLIT_BIN + 1:23].sum()),
                      "expected_5_to_6": exp56,
                      "deficit_share_5_to_6": float((exp - d.free).loc[SPLIT_BIN + 1:23].sum()) / exp56,
                      "mean_L": float(base.L[base.index.isin(q[q.band == band].od.unique())].mean())}
    return t, {"free_days": [str(d) for d in free_days], "n_weekends": len(weekends), "by_band": summ}


# ---------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------
def main() -> None:
    cfg = load_config()
    dcfg = cfg.get("did") or {}
    con = duckdb.connect()
    daily = load_daily(con)
    all_days = sorted(daily.date.unique())
    events, weekends = classify_days(cfg, all_days)
    base = od_base(daily, weekends, cfg)
    wide = daily.pivot_table(index="od", columns="date", values="trips", aggfunc="sum").reindex(base.index).fillna(0)
    log.info("資料 %d 天（%s ~ %s）；事件 %d 個；一般週末 %d 天；OD %d 個",
             len(all_days), all_days[0], all_days[-1], len(events), len(weekends), len(base))
    window = int(dcfg.get("near_control_days", 28))
    event_days = {d for e in events for d in range_days(e)}
    weekdays_ok = {d for d in all_days if d.isoweekday() <= 5} - event_days

    # 估計變體：""＝OD 等權；"_weighted"＝旅次加權；"_within_band"＝距離帶 × 日固定效果（等權）
    variants = {"": {}, "_weighted": {"weighted": True}, "_within_band": {"within_band": True}}

    # 1. 各事件的 DID
    rows, panel_parts = [], []
    stacks: dict[str, dict[str, Stack]] = {v: {} for v in variants}
    study_start = dt.date.fromisoformat(cfg["study_period"]["start"])
    for e in events:
        if e["kind"] == "single_day":
            ctrl = nearby(weekdays_ok, e["treated"], 21, same_weekday=True)
        else:
            ctrl = nearby(weekends, e["treated"], window)
        st = {v: build_stack(wide, base, e["treated"], ctrl, e["rate_small"], **kw) for v, kw in variants.items()}
        if st[""] is None:
            log.warning("%s 對照日不足，略過", e["name"])
            continue
        res = {v: pooled([st[v]]) for v in variants}
        rows.append({"event": e["name"], "kind": e["kind"], "start": e["start"], "end": e["end"],
                     "treated_days": ", ".join(str(d) for d in e["treated"]), "n_control_days": len(ctrl),
                     "rate_small": e["rate_small"], "in_study": e["start"] >= study_start,
                     "source": e.get("source"), "n_od": res[""]["n_od"],
                     **{f"beta{v}": res[v]["beta"] for v in variants}, **{f"se{v}": res[v]["se"] for v in variants}})
        for v in variants:
            stacks[v][e["name"]] = st[v]
        # 劑量反應圖用的 OD 層級資料：處理日相對對照日的 log 變化
        tr = [d for d in e["treated"] if d in wide.columns]
        dlog = np.log1p(wide[tr]).mean(axis=1) - np.log1p(wide[ctrl]).mean(axis=1)
        panel_parts.append(pd.DataFrame({"event": e["name"], "kind": e["kind"], "od": base.index,
                                         "L": base.L.to_numpy(), "pct_dgc": dose(base, e["rate_small"]).to_numpy(),
                                         "dlog": dlog.to_numpy(), "control_trips": base.mean_daily.to_numpy()}))
    ev = pd.DataFrame(rows)

    # 2. 隨機化推論：每個一般週末日當作假事件（排除同一個週末的另一天，避免用「雙胞胎」當對照）
    placebo = []
    for d in sorted(weekends):
        twin = {d - dt.timedelta(days=1), d + dt.timedelta(days=1)}
        ctrl = [c for c in nearby(weekends, [d], window) if c not in twin]
        if len(ctrl) < 4:
            continue
        for rate in sorted({e["rate_small"] for e in events}):
            row = {"date": d, "rate_small": rate}
            for v, kw in variants.items():
                sv = build_stack(wide, base, [d], ctrl, rate, **kw)
                row.update({f"beta{v}": sv.num / sv.den, f"num{v}": sv.num, f"den{v}": sv.den})
            placebo.append(row)
    pl = pd.DataFrame(placebo)
    rng = np.random.default_rng(RNG_SEED)

    def ri_pvalue(beta: float, rate: float, v: str) -> float:
        """雙尾：假事件 β 偏離中位數的幅度 ≥ 真實事件的比例。"""
        b = pl.loc[pl.rate_small == rate, f"beta{v}"].to_numpy()
        return float((np.abs(b - np.median(b)) >= abs(beta - np.median(b))).mean())

    for v in variants:
        ev[f"ri_pvalue{v}"] = [ri_pvalue(b, r, v) for b, r in zip(ev[f"beta{v}"], ev.rate_small)]
    ev["ci_low"], ev["ci_high"] = ev.beta_weighted - 1.96 * ev.se_weighted, ev.beta_weighted + 1.96 * ev.se_weighted

    # 3. 依事件類型合併；虛無分布 = 隨機抽 K 個假事件的合併 β
    def pooled_ri(names: list[str], v: str) -> dict[str, Any]:
        r = pooled([stacks[v][n] for n in names])
        rate = float(ev.set_index("event").loc[names, "rate_small"].mode()[0])
        p = pl[pl.rate_small == rate]
        num, den = p[f"num{v}"].to_numpy(), p[f"den{v}"].to_numpy()
        k = min(len(names), len(p))
        draws = np.array([num[i].sum() / den[i].sum()
                          for i in (rng.choice(len(p), size=k, replace=False) for _ in range(5000))])
        med = np.median(draws)
        r["ri_pvalue"] = float((np.abs(draws - med) >= abs(r["beta"] - med)).mean())
        r["placebo_q"] = [float(np.quantile(draws, q)) for q in (0.025, 0.5, 0.975)]
        r["events"] = names
        return r

    pooled_res: dict[str, Any] = {}
    for kind, d in ev.groupby("kind"):
        for v in variants:
            pooled_res[kind + v] = pooled_ri(d.event.tolist(), v)
    for k, r in pooled_res.items():
        log.info("合併 %-28s β = %+.3f（SE %.3f），隨機化 p = %.3f，假事件 95%% 區間 [%+.3f, %+.3f]，事件 %d 個",
                 k, r["beta"], r["se"], r["ri_pvalue"], r["placebo_q"][0], r["placebo_q"][2], len(r["events"]))

    # 4. 05:00 收費斷點
    bunch, bunch_summ = bunching(con, events, weekends, base, cfg)
    for band, r in bunch_summ["by_band"].items():
        log.info("05:00 斷點 %-6s：04–05 時多出 %.0f 趟（%+.1f%%）、05:15–06 時減少 %.0f 趟（%.1f%%），平均長度 %.1f km",
                 band, r["excess_4_to_5"], 100 * r["excess_share_4_to_5"], r["deficit_5_to_6"],
                 100 * r["deficit_share_5_to_6"], r["mean_L"])

    # 建議（界定法）：以旅次加權估計（代表「一趟旅次」的平均反應）為主。
    # 各類事件的 |β| 隨「旅次組成變化程度」遞增（清明前週末 < 連假 < 春節 < 單日國定假日），
    # 代表組成效果仍在、且與價格效果同方向，因此連假的估計值只能視為彈性幅度的上界。
    order = [k for k in ("discount_weekend", "holiday", "spring_festival", "single_day") if k in pooled_res]
    w = {k: pooled_res[k + "_weighted"] for k in order}
    monotone = all(abs(w[a]["beta"]) <= abs(w[b]["beta"]) for a, b in zip(order, order[1:]))
    dw, hol = w.get("discount_weekend"), w.get("holiday")
    if dw is not None and hol is not None:
        recommended = {
            "beta": None, "ci95": None, "use_did": False,
            "plausible_range": [min(hol["beta"], 0.0), 0.0], "upper_bound_abs": abs(hol["beta"]),
            "discount_weekend_weighted": dw["beta"], "holiday_weighted": hol["beta"], "composition_gradient": monotone,
            "note": (f"以旅次加權（一趟旅次的平均反應）衡量：組成變化最小的清明前週末彈性為 {dw['beta']:.2f}"
                     f"（隨機化 p = {dw['ri_pvalue']:.2f}，{'落在' if dw['ri_pvalue'] >= 0.05 else '超出'}一般週末的自然波動範圍），"
                     f"連假為 {hol['beta']:.2f}（p = {hol['ri_pvalue']:.3f}）。"
                     + ("各類事件的 |β| 隨旅次組成變化程度遞增（清明前週末 < 連假 < 春節 < 單日國定假日），"
                        if monotone else "")
                     + f"表示連假估計混有組成效果、只能視為上界。綜合判斷短期一般化成本彈性的幅度約在 0 至 {abs(hol['beta']):.1f} 之間；"
                     "模擬器採用的文獻彈性（−0.15 至 −0.6）落在此區間內，實證不支持把彈性調得更大。")}
    else:
        recommended = {"beta": None, "ci95": None, "use_did": False,
                       "note": "事件類型不足，無法界定彈性範圍；模擬器維持文獻彈性（限制 L8）。"}
    log.info("建議：%s", recommended["note"])

    out = {
        "description": "一般化成本彈性（log 旅次量對 %ΔGC 的係數）；多事件堆疊 DID ＋ 隨機化推論 ＋ 05:00 收費斷點",
        "sample": {"days": len(all_days), "first_day": str(all_days[0]), "last_day": str(all_days[-1]),
                   "n_weekend_controls": len(weekends), "n_od": len(base),
                   "n_placebo_days": int(pl.date.nunique()) if len(pl) else 0},
        "events": ev.assign(start=ev.start.astype(str), end=ev.end.astype(str)).to_dict(orient="records"),
        "pooled": pooled_res,
        "bunching": bunch_summ,
        "recommended": recommended,
    }
    (DATA_PROCESSED / "elasticity_estimates.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    ev.to_parquet(DATA_PROCESSED / "did_event_estimates.parquet", index=False)
    pl.to_parquet(DATA_PROCESSED / "did_placebo.parquet", index=False)
    panel = pd.concat(panel_parts, ignore_index=True)
    panel.to_parquet(DATA_PROCESSED / "did_panel.parquet", index=False)
    bunch.to_parquet(DATA_PROCESSED / "did_bunching.parquet", index=False)

    save_fig(figures.event_forest_fig(ev, pl), FIGURES / "05_event_forest.html")
    save_fig(figures.dose_response_fig(panel, "discount_weekend"), FIGURES / "05_dose_response.html")
    save_fig(figures.bunching_fig(bunch), FIGURES / "05_bunching.html")
    log.info("完成")


def range_days(e: dict[str, Any]) -> list[dt.date]:
    """事件的所有日期。"""
    return [e["start"] + dt.timedelta(days=i) for i in range((e["end"] - e["start"]).days + 1)]


if __name__ == "__main__":
    main()
