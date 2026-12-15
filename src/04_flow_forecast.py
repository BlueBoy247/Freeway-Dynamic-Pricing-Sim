"""模組 4：尖峰瓶頸車流與車速短期預測（LightGBM，direct 策略）。

- 對象：所有廊道門架（另外標記瓶頸門架，分開報告）
- 目標：t+h 分鐘（h ∈ horizons_min）的 PCU 流量（每 5 分鐘）與中位數車速；每個「目標 × 時距」各一個模型，跨門架共用
- 時點定義：t 為最新一個「已完整觀測」的 5 分鐘時段；預測 t+h 那個 5 分鐘時段
- 特徵（只用 t 時已知的資訊）：
  - 目標與另一變數的滯後期（lag 0 = t 時段本身，另加 config 的 lags）、滾動平均與標準差
  - 時間：預測目標時刻的時刻與星期 sin/cos、是否週末、是否連假（日曆事先可知）
  - 天候：上一個「已結束」小時的雨量（rain_mm_lag1h），避免用到尚未結束的小時
  - 事故：t 時段內已發布的事故（has_incident）與施工（has_roadwork）
  - 空間：上游門架的流量與車速滯後
- 切分：依時間先後 70% 訓練、15% 驗證（early stopping 與少量調參）、15% 測試；
  另在訓練集上以 TimeSeriesSplit 做 3 折交叉驗證報告穩定度；全程不打亂順序
- Baseline：naive（t 時值）、歷史同時段平均（訓練期間同日型、同 5 分鐘時段）、季節性 naive（上週同時）
- 解釋：gain importance + SHAP（測試集抽樣），並依特徵群（近期車流、時間、天候、事故、上游）彙總

輸出：forecast_eval.parquet、forecast_metrics.json、forecast_importance.parquet、models/*.txt、
      reports/figures/04_*.html
用法：python src/04_flow_forecast.py
"""

from __future__ import annotations

import json
import time
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import TimeSeriesSplit

import figures
from common import DATA_PROCESSED, FIGURES, MODELS, load_config, setup_logging, sql_path
from viz import save_fig

log = setup_logging("forecast", DATA_PROCESSED / "forecast.log")
P = sql_path(DATA_PROCESSED)
TARGETS = {"pcu": "PCU 流量（每 5 分鐘）", "speed_median": "中位數車速（km/h）"}


def load_panel(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """讀取廊道門架的 5 分鐘時空表，補齊缺漏時段，並附上上游門架。"""
    df = con.execute(f"""
        SELECT b.gantry_id, b.direction, b.ts, b.pcu, b.speed_median, b.rain_mm_lag1h,
               b.has_incident, b.has_roadwork, b.period
        FROM read_parquet('{P}/bottleneck_ts.parquet') b
        JOIN read_parquet('{P}/gantries.parquet') g USING (gantry_id)
        WHERE g.is_corridor ORDER BY gantry_id, ts
    """).df()
    # 補齊每個門架完整的 5 分鐘時間軸（缺漏時段保留為 NaN，使滯後期位置正確）
    full = pd.MultiIndex.from_product(
        [df.gantry_id.unique(), pd.date_range(df.ts.min(), df.ts.max(), freq="5min")], names=["gantry_id", "ts"])
    df = df.set_index(["gantry_id", "ts"]).reindex(full).reset_index()
    df["direction"] = df.groupby("gantry_id").direction.transform(lambda s: s.ffill().bfill())
    # 上游門架：同方向、行車方向的前一個廊道門架（北上為里程較大者）
    g = pd.read_parquet(DATA_PROCESSED / "gantries.parquet").query("is_corridor")
    up = {}
    for _, grp in g.groupby("direction"):
        grp = grp.sort_values("corridor_order")
        ids = grp.gantry_id.tolist()
        for i, gid in enumerate(ids):
            up[gid] = ids[i - 1] if i > 0 else None
    df["upstream_id"] = df.gantry_id.map(up)
    return df


def build_features(df: pd.DataFrame, cfg: dict[str, Any], horizon_steps: int) -> tuple[pd.DataFrame, list[str]]:
    """建立 t 時點的特徵與 t+h 的目標。"""
    fc = cfg["forecast"]
    df = df.sort_values(["gantry_id", "ts"]).copy()
    g = df.groupby("gantry_id", sort=False)
    feats: list[str] = []
    for var in ("pcu", "speed_median"):
        df[f"{var}_lag0"] = df[var]
        feats.append(f"{var}_lag0")
        for L in fc["lags"]:
            df[f"{var}_lag{L}"] = g[var].shift(L)
            feats.append(f"{var}_lag{L}")
        for w in fc["rolling_windows"]:
            r = g[var].rolling(w, min_periods=max(1, w // 2))
            df[f"{var}_rmean{w}"] = r.mean().reset_index(level=0, drop=True)
            df[f"{var}_rstd{w}"] = r.std().reset_index(level=0, drop=True)
            feats += [f"{var}_rmean{w}", f"{var}_rstd{w}"]
        df[f"{var}_diff1"] = df[var] - df[f"{var}_lag1"]
        feats.append(f"{var}_diff1")
        # 季節性：目標時刻的「昨日同時」與「上週同時」
        df[f"{var}_target_lastday"] = g[var].shift(288 - horizon_steps)
        df[f"{var}_target_lastweek"] = g[var].shift(2016 - horizon_steps)
        feats += [f"{var}_target_lastday", f"{var}_target_lastweek"]

    # 上游門架（同一時間點的值與 1、3 期滯後）
    upcols = df[["gantry_id", "ts", "pcu", "speed_median"]].rename(
        columns={"gantry_id": "upstream_id", "pcu": "up_pcu", "speed_median": "up_speed"})
    df = df.merge(upcols, on=["upstream_id", "ts"], how="left")
    g = df.groupby("gantry_id", sort=False)
    for var in ("up_pcu", "up_speed"):
        df[f"{var}_lag0"] = df[var]
        df[f"{var}_lag1"] = g[var].shift(1)
        df[f"{var}_lag3"] = g[var].shift(3)
        feats += [f"{var}_lag0", f"{var}_lag1", f"{var}_lag3"]

    # 目標時刻的時間特徵
    cal = pd.read_parquet(DATA_PROCESSED / "calendar.parquet")
    df["ts_target"] = df.ts + pd.Timedelta(minutes=5 * horizon_steps)
    tod = df.ts_target.dt.hour * 60 + df.ts_target.dt.minute
    dow = df.ts_target.dt.day_of_week
    df["tod_sin"], df["tod_cos"] = np.sin(2 * np.pi * tod / 1440), np.cos(2 * np.pi * tod / 1440)
    df["dow_sin"], df["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    dmap = cal.set_index(pd.to_datetime(cal.date))
    d = df.ts_target.dt.normalize()
    df["is_weekend"] = d.map(dmap.is_weekend).fillna(dow >= 5).astype(int)
    df["is_holiday"] = d.map(dmap.is_holiday).fillna(False).astype(int)
    feats += ["tod_sin", "tod_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday"]
    # 天候、事故
    df["rain_mm_lag1h"] = df.rain_mm_lag1h
    df["has_incident_t"] = df.has_incident.astype(float)
    df["has_roadwork_t"] = df.has_roadwork.astype(float)
    feats += ["rain_mm_lag1h", "has_incident_t", "has_roadwork_t"]
    # 門架別
    df["gantry_cat"] = df.gantry_id.astype("category")
    feats.append("gantry_cat")
    # 目標
    for var in TARGETS:
        df[f"y_{var}"] = g[var].shift(-horizon_steps)
    df["period_target"] = g.period.shift(-horizon_steps)
    return df, feats


def feature_group(name: str) -> str:
    if name.startswith("up_"):
        return "upstream"
    if name.startswith(("tod_", "dow_", "is_weekend", "is_holiday")):
        return "time"
    if name.startswith("rain"):
        return "weather"
    if name.startswith("has_"):
        return "incident"
    if name == "gantry_cat":
        return "gantry"
    return "recent"


def time_split(ts: pd.Series, cfg: dict[str, Any]) -> tuple[pd.Timestamp, pd.Timestamp]:
    """回傳（驗證集起點, 測試集起點），依唯一時間點的比例切分。"""
    sp = cfg["forecast"]["split"]
    u = np.sort(ts.unique())
    return pd.Timestamp(u[int(len(u) * sp["train"])]), pd.Timestamp(u[int(len(u) * (sp["train"] + sp["valid"]))])


def metrics(y: np.ndarray, p: np.ndarray, mape_min: float | None) -> dict[str, float]:
    m = ~(np.isnan(y) | np.isnan(p))
    y, p = y[m], p[m]
    if len(y) == 0:
        return {"n": 0}
    out = {"n": int(len(y)), "rmse": float(np.sqrt(np.mean((y - p) ** 2))), "mae": float(np.mean(np.abs(y - p))),
           "smape": float(np.mean(2 * np.abs(y - p) / np.maximum(np.abs(y) + np.abs(p), 1e-9)))}
    mm = y >= (mape_min if mape_min is not None else 1e-9)
    out["mape"] = float(np.mean(np.abs(y[mm] - p[mm]) / y[mm])) if mm.any() else float("nan")
    return out


PARAM_GRID = [
    {"num_leaves": 31, "min_data_in_leaf": 50, "learning_rate": 0.05},
    {"num_leaves": 63, "min_data_in_leaf": 100, "learning_rate": 0.05},
    {"num_leaves": 127, "min_data_in_leaf": 200, "learning_rate": 0.05},
]


def train_one(X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray,
              seed: int) -> tuple[lgb.Booster, dict[str, Any], float]:
    """在驗證集上挑選參數（early stopping），回傳最佳模型、參數與驗證 RMSE。"""
    best = None
    for prm in PARAM_GRID:
        params = {"objective": "regression", "metric": "rmse", "feature_fraction": 0.8,
                  "bagging_fraction": 0.8, "bagging_freq": 1, "seed": seed, "verbose": -1, **prm}
        dtr = lgb.Dataset(X_tr, y_tr)
        dva = lgb.Dataset(X_va, y_va, reference=dtr)
        bst = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
        rmse = bst.best_score["valid_0"]["rmse"]
        if best is None or rmse < best[2]:
            best = (bst, {**params, "best_iteration": bst.best_iteration}, rmse)
    return best


def main() -> None:
    cfg = load_config()
    fc = cfg["forecast"]
    seed = cfg["clustering"]["random_state"]
    MODELS.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    t0 = time.time()
    panel = load_panel(con)
    rank = pd.read_parquet(DATA_PROCESSED / "bottleneck_ranking.parquet")
    thr = cfg["clustering"].get("bottleneck_min_slow_share", 0.1)
    bottlenecks = set(rank[rank.is_corridor & (rank.slow_share_peak >= thr)].gantry_id)
    log.info("瓶頸門架：%s", sorted(bottlenecks))

    evals, metric_rows, imp_rows, event_rows = [], [], [], []
    for h in fc["horizons_min"]:
        steps = h // 5
        df, feats = build_features(panel, cfg, steps)
        va_start, te_start = time_split(df.ts, cfg)
        # 歷史同時段平均：只用訓練期間，依（門架、日型、目標 5 分鐘時段）計算
        tr_mask = df.ts < va_start
        df["daytype"] = np.where(df.is_holiday == 1, "holiday", np.where(df.is_weekend == 1, "weekend", "weekday"))
        df["tod_target"] = df.ts_target.dt.hour * 60 + df.ts_target.dt.minute
        for var in TARGETS:
            hist = (df[tr_mask].assign(y=df.loc[tr_mask, f"y_{var}"])
                    .groupby(["gantry_id", "daytype", "tod_target"]).y.mean().rename(f"hist_{var}"))
            df = df.drop(columns=[f"hist_{var}"], errors="ignore").merge(
                hist, left_on=["gantry_id", "daytype", "tod_target"], right_index=True, how="left")

        for var, var_zh in TARGETS.items():
            y = f"y_{var}"
            data = df[df[y].notna()]
            tr, va, te = data[data.ts < va_start], data[(data.ts >= va_start) & (data.ts < te_start)], data[data.ts >= te_start]
            bst, params, va_rmse = train_one(tr[feats], tr[y].values, va[feats], va[y].values, seed)

            # 訓練集上的 TimeSeriesSplit（固定最佳參數與迭代數，報告各折 RMSE）
            cv = []
            u = np.sort(tr.ts.unique())
            for k, (a, b) in enumerate(TimeSeriesSplit(n_splits=3).split(u)):
                ta, tb = tr[tr.ts.isin(u[a])], tr[tr.ts.isin(u[b])]
                m = lgb.train({k2: v for k2, v in params.items() if k2 != "best_iteration"},
                              lgb.Dataset(ta[feats], ta[y].values), num_boost_round=params["best_iteration"])
                cv.append(float(np.sqrt(np.mean((m.predict(tb[feats]) - tb[y].values) ** 2))))

            # 以「訓練 + 驗證」重新訓練最終模型（迭代數沿用 early stopping 結果），在測試集評估
            trva = pd.concat([tr, va])
            final = lgb.train({k2: v for k2, v in params.items() if k2 != "best_iteration"},
                              lgb.Dataset(trva[feats], trva[y].values), num_boost_round=params["best_iteration"])
            final.save_model(str(MODELS / f"lgbm_{var}_h{h}.txt"))
            pred = final.predict(te[feats])
            ev = pd.DataFrame({
                "gantry_id": te.gantry_id.values, "ts": te.ts.values, "ts_target": te.ts_target.values,
                "horizon_min": h, "target": var, "y_true": te[y].values, "y_pred": pred,
                "naive": te[f"{var}_lag0"].values, "hist_mean": te[f"hist_{var}"].values,
                "seasonal_naive": te[f"{var}_target_lastweek"].values,
                "period": te.period_target.values,
                "is_bottleneck": te.gantry_id.isin(bottlenecks).values,
            })
            evals.append(ev)
            mape_min = fc["mape_min_volume"] if var == "pcu" else None
            for subset, mask in (("all", np.ones(len(ev), bool)),
                                 ("peak", ev.period.isin(["am_peak", "pm_peak"]).values),
                                 ("offpeak", ~ev.period.isin(["am_peak", "pm_peak"]).values),
                                 ("bottleneck_peak", (ev.is_bottleneck & ev.period.isin(["am_peak", "pm_peak"])).values)):
                # 各模型在相同樣本上比較：排除任一 baseline 缺值的列
                e = ev[mask].dropna(subset=["naive", "hist_mean", "seasonal_naive"])
                for model in ("y_pred", "naive", "hist_mean", "seasonal_naive"):
                    metric_rows.append({"target": var, "horizon_min": h, "subset": subset,
                                        "model": "lightgbm" if model == "y_pred" else model,
                                        **metrics(e.y_true.values, e[model].values, mape_min)})
            # 特徵重要度：gain + SHAP（測試集抽樣）
            gain = pd.Series(final.feature_importance("gain"), index=feats)
            smp = te[feats].sample(min(5000, len(te)), random_state=seed)
            sv = shap.TreeExplainer(final).shap_values(smp)
            mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=feats)
            for f in feats:
                imp_rows.append({"target": var, "horizon_min": h, "feature": f, "group": feature_group(f),
                                 "gain": float(gain[f]), "gain_share": float(gain[f] / gain.sum()),
                                 "mean_abs_shap": float(mean_abs[f])})
            # 事故／降雨的條件效果（描述性）：只在「事件發生」的時段計算該特徵的平均 SHAP 值
            # （全體平均 |SHAP| 會被大量無事件時段稀釋，無法回答「發生時影響多大」）
            explainer = shap.TreeExplainer(final)
            thr_rain = cfg["etl"]["rain_threshold_mm"]
            for cond, feat, mask in (("incident", "has_incident_t", te.has_incident_t == 1),
                                     ("roadwork", "has_roadwork_t", te.has_roadwork_t == 1),
                                     ("rain", "rain_mm_lag1h", te.rain_mm_lag1h >= thr_rain),
                                     ("rain_peak", "rain_mm_lag1h", (te.rain_mm_lag1h >= thr_rain)
                                      & te.period_target.isin(["am_peak", "pm_peak"]))):
                sub = te.loc[mask, feats]
                if len(sub) < 20:
                    continue
                sub = sub.sample(min(3000, len(sub)), random_state=seed)
                svc = explainer.shap_values(sub)
                j = feats.index(feat)
                event_rows.append({"target": var, "horizon_min": h, "condition": cond, "feature": feat,
                                   "n": int(len(sub)), "mean_shap": float(svc[:, j].mean()),
                                   "mean_abs_shap": float(np.abs(svc[:, j]).mean()),
                                   "mean_abs_shap_recent": float(np.abs(svc[:, [feature_group(f) == "recent" for f in feats]]).sum(axis=1).mean())})
            lgb_rmse = next(r["rmse"] for r in metric_rows[::-1] if r["model"] == "lightgbm" and r["subset"] == "all")
            log.info("%s h=%d：驗證 RMSE %.3f；測試 RMSE %.3f；CV %s；參數 %s",
                     var, h, va_rmse, lgb_rmse, [round(c, 3) for c in cv],
                     {k2: params[k2] for k2 in ("num_leaves", "min_data_in_leaf", "best_iteration")})
            metric_rows.append({"target": var, "horizon_min": h, "subset": "train_cv", "model": "lightgbm",
                                "rmse_folds": cv, "rmse": float(np.mean(cv))})

    ev_all = pd.concat(evals, ignore_index=True)
    ev_all.to_parquet(DATA_PROCESSED / "forecast_eval.parquet", index=False)
    met = pd.DataFrame(metric_rows)
    imp = pd.DataFrame(imp_rows)
    imp.to_parquet(DATA_PROCESSED / "forecast_importance.parquet", index=False)
    # 是否勝出 baseline
    comp = []
    for (var, h, subset), g in met[met.subset != "train_cv"].groupby(["target", "horizon_min", "subset"]):
        r = g.set_index("model").rmse
        best_base = r.drop("lightgbm").idxmin()
        comp.append({"target": var, "horizon_min": int(h), "subset": subset, "lightgbm_rmse": float(r["lightgbm"]),
                     "best_baseline": best_base, "best_baseline_rmse": float(r[best_base]),
                     "improvement": float(1 - r["lightgbm"] / r[best_base]),
                     "lightgbm_wins": bool(r["lightgbm"] < r[best_base])})
    group_imp = (imp.groupby(["target", "horizon_min", "group"]).mean_abs_shap.sum()
                 / imp.groupby(["target", "horizon_min"]).mean_abs_shap.sum()).rename("shap_share").reset_index()
    out = {
        "split": {"valid_start": str(va_start), "test_start": str(te_start)},
        "bottleneck_gantries": sorted(bottlenecks),
        "metrics": json.loads(met.to_json(orient="records")),
        "vs_baseline": comp,
        "shap_group_share": json.loads(group_imp.to_json(orient="records")),
        "event_conditional_shap": event_rows,
    }
    (DATA_PROCESSED / "forecast_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for c in comp:
        if c["subset"] in ("all", "bottleneck_peak"):
            log.info("%s h=%d [%s]：LightGBM RMSE %.3f vs %s %.3f（改善 %.1f%%）", c["target"], c["horizon_min"],
                     c["subset"], c["lightgbm_rmse"], c["best_baseline"], c["best_baseline_rmse"], 100 * c["improvement"])

    # 圖表
    for var, var_zh in TARGETS.items():
        save_fig(figures.forecast_example_fig(ev_all, var, var_zh, sorted(bottlenecks)), FIGURES / f"04_forecast_{var}.html")
        save_fig(figures.shap_group_fig(group_imp, var, var_zh), FIGURES / f"04_shap_group_{var}.html")
    log.info("完成（%.0f 秒）", time.time() - t0)






if __name__ == "__main__":
    main()
