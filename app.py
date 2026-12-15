"""國道都會通勤瓶頸治理與動態收費策略模擬：Streamlit 互動式儀表板。

只讀取 data/processed/ 的產物（重運算皆在 src/01–07 完成）；政策實驗室即時呼叫模組 07 的 simulate()。
執行：streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import figures  # noqa: E402
from common import DATA_PROCESSED, import_module_file, load_config  # noqa: E402
from viz import DIRECTION_ZH, PERIOD_ZH, SEGMENT_ZH  # noqa: E402

st.set_page_config(page_title="國道動態收費模擬", page_icon="🛣️", layout="wide")
CFG = load_config()
PLOTLY_CFG = {"displaylogo": False}


# ---------------------------------------------------------------------------
# 讀取資料（快取）
# ---------------------------------------------------------------------------
@st.cache_data
def read_parquet(name: str) -> pd.DataFrame | None:
    path = DATA_PROCESSED / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else None


@st.cache_data
def read_json(name: str) -> dict[str, Any] | None:
    path = DATA_PROCESSED / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_resource
def sim_module() -> Any:
    m = import_module_file("07_pricing_sim.py")
    return m, m.load_sim_data()


@st.cache_data(max_entries=64, show_spinner="模擬中…")
def run_sim(params_items: tuple) -> dict[str, Any]:
    m, sd = sim_module()
    r = m.simulate(m.PolicyParams(**dict(params_items)), sd)
    return {k: r[k] for k in ("summary", "by_segment", "ccb_od", "gantry_bins")}


def missing(*names: str) -> bool:
    """缺少產物時顯示提示並回傳 True。"""
    lack = [n for n in names if not ((DATA_PROCESSED / f"{n}.parquet").exists()
                                     or (DATA_PROCESSED / f"{n}.json").exists())]
    if lack:
        st.warning(f"尚未產生：{', '.join(lack)}。請先依序執行 src/00–07。")
    return bool(lack)


def corridor_label(gid: str) -> str:
    g = read_parquet("gantries")
    r = g[g.gantry_id == gid].iloc[0]
    return f"{DIRECTION_ZH[r.direction]}　{r.section_start}→{r.section_end}（{gid}）"


def pct(x: float) -> str:
    return f"{x:+.1%}"


# ---------------------------------------------------------------------------
# 頁面 1：瓶頸診斷
# ---------------------------------------------------------------------------
def page_bottleneck() -> None:
    st.title("瓶頸診斷")
    if missing("speed_heatmap", "bottleneck_ranking", "peak_composition", "sankey_flows", "speed_flow_params"):
        return
    summ = read_json("diagnosis_summary") or {}
    rank = read_parquet("bottleneck_ranking")
    worst = rank[rank.is_corridor].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("廊道最嚴重瓶頸", worst.gantry_id, help=worst.section)
    c2.metric("該門架平日尖峰壅塞時段占比", f"{worst.slow_share_peak:.0%}",
              help=f"車速 < {CFG['diagnosis']['slow_speed_kmh']} km/h 的 5 分鐘時段占比")
    c3.metric("在國道 1 號全線排名", f"第 {int(worst['rank'])} 名 / {len(rank)}")
    if int(worst["rank"]) > 1:
        st.info(f"國 1 全線有 {int(worst['rank']) - 1} 個門架的尖峰壅塞比研究廊道更嚴重（多在臺北—桃園都會區）。"
                "本研究選擇新竹廊道，是因為它是典型的「短程通勤 + 長途過境」混合瓶頸；全線排名見下方。")

    st.subheader("全線車速時空熱力圖")
    col1, col2 = st.columns([1, 3])
    direction = col1.radio("方向", ["N", "S"], format_func=DIRECTION_ZH.get, horizontal=True)
    day_types = col2.multiselect("日型", ["weekday", "weekend", "holiday"], default=["weekday", "weekend"],
                                 format_func=figures.DAY_TYPE_ZH.get)
    kms = [g["km"] for d in CFG["gantries"].values() for g in d]
    if day_types:
        st.plotly_chart(figures.speed_heatmap(read_parquet("speed_heatmap"), direction, tuple(day_types),
                                              CFG["diagnosis"]["slow_speed_kmh"], (min(kms), max(kms))),
                        width="stretch", config=PLOTLY_CFG)
        st.caption("虛線之間為研究廊道（湖口—新竹系統）。")

    st.subheader("瓶頸排名")
    top = st.slider("顯示前幾名", 10, 40, 15)
    st.plotly_chart(figures.bottleneck_rank_bar(rank, top), width="stretch", config=PLOTLY_CFG)

    st.subheader("尖峰車流組成")
    comp = read_parquet("peak_composition")
    per = st.radio("時段", ["am_peak", "pm_peak", "offpeak", "weekend"], format_func=PERIOD_ZH.get, horizontal=True)
    st.plotly_chart(figures.composition_bar(comp, per), width="stretch", config=PLOTLY_CFG)
    short = summ.get("peak_short_trip_share_by_gantry", {})
    if short:
        st.caption("平日尖峰短程（< 20 km）旅次占比：" +
                   "、".join(f"{g} {v:.0%}" for g, v in sorted(short.items(), key=lambda x: -x[1])))

    flows = read_parquet("sankey_flows")
    st.subheader("瓶頸車流從哪裡來、往哪裡去")
    st.plotly_chart(figures.sankey(flows, f"{flows.gantry_id.iloc[0]}（{PERIOD_ZH[flows.period.iloc[0]]}）"),
                    width="stretch", config=PLOTLY_CFG)

    st.subheader("速度–流量（BPR）模型")
    params = read_json("speed_flow_params")
    pts = read_parquet("speed_flow_points")
    g = read_parquet("gantries").query("is_corridor").sort_values(["direction", "corridor_order"])
    st.plotly_chart(figures.bpr_fit_plot(pts, params, g.gantry_id.tolist(), {}), width="stretch",
                    config=PLOTLY_CFG)
    tbl = pd.DataFrame(params).T[["free_speed_kmh", "capacity_pcu_hr", "alpha", "beta", "r2", "r2_obs", "n_obs"]]
    tbl.columns = ["自由流車速", "容量 c（PCU/時）", "α", "β", "R²（分組中位數）", "R²（個別觀測）", "觀測數"]
    st.dataframe(tbl, width="stretch")
    st.caption("BPR 以 v/c 分組的中位數擬合，描述「某流量下的典型旅行時間」。壅塞時流量反而下降、且車速受下游回堵影響，"
               "單調的 BPR 無法解釋個別時段的變異，因此個別觀測的 R² 偏低（限制 L4）。")


# ---------------------------------------------------------------------------
# 頁面 2：用路人結構
# ---------------------------------------------------------------------------
def page_users() -> None:
    st.title("用路人結構")
    if missing("group_burden", "cluster_summary", "od_profiles"):
        return
    burden = read_parquet("group_burden")
    summ = read_json("cluster_summary")
    st.markdown("**研究問題 2**：各族群「造成的瓶頸壅塞」（平日尖峰瓶頸車公里占比）與「享有的補貼」"
                "（20km 優惠受益金額占比）是否相稱？比值 > 1 代表受益多於貢獻的壅塞。")
    tab1, tab2 = st.tabs(["規則分群", "K-Prototypes 群集"])
    with tab1:
        b = burden[burden.group_type == "rule_segment"]
        st.plotly_chart(figures.burden_figure(b, {}, "規則分群：造成的尖峰瓶頸壅塞 vs 享有的 20km 補貼"),
                        width="stretch", config=PLOTLY_CFG)
        show_burden_table(b)
    with tab2:
        b = burden[burden.group_type == "cluster_id"]
        st.plotly_chart(figures.burden_figure(b, {}, "K-Prototypes 群集：造成的尖峰瓶頸壅塞 vs 享有的 20km 補貼"),
                        width="stretch", config=PLOTLY_CFG)
        show_burden_table(b)
        prof = pd.DataFrame(summ["clusters"])
        st.markdown("**群集輪廓**")
        st.dataframe(prof[["name_zh", "trips", "median_length", "peak_share", "am_share", "pm_share",
                           "weekday_share", "freight_share"]].rename(columns={
            "name_zh": "群集", "trips": "旅次數", "median_length": "旅次長度中位數（km）", "peak_share": "尖峰占比",
            "am_share": "早尖峰", "pm_share": "晚尖峰", "weekday_share": "平日占比", "freight_share": "重型貨運占比"}),
            width="stretch", hide_index=True)
        c1, c2 = st.columns(2)
        c1.plotly_chart(figures.k_selection_figure(read_parquet("cluster_k_selection")), width="stretch",
                        config=PLOTLY_CFG)
        c2.metric("規則分群 vs K-Prototypes 的 ARI", f"{summ['ari_rule_vs_cluster']:.3f}",
                  help="接近 0 表示資料驅動的群集與「依里程切分」的規則分群差異很大")

    st.subheader("OD 時間樣態")
    od = read_parquet("od_profiles")
    st.plotly_chart(figures.profile_figure(od), width="stretch", config=PLOTLY_CFG)
    if "pair_shape_label" in od:
        n_comm = od[od.pair_shape_label == "commute_bimodal"]
        st.caption(f"單一方向的 OD 多半是單峰（去程早峰、回程晚峰）；將 OD 與反向 OD 合併後呈早晚雙峰者視為「通勤型 OD」："
                   f"{len(n_comm)} 個 OD，占門檻以上平日旅次的 {n_comm.n_trips.sum() / od.n_trips.sum():.0%}。")


def show_burden_table(b: pd.DataFrame) -> None:
    t = b[["label", "trips_share", "peak_bottleneck_vkm_share", "subsidy_share", "benefit_contribution_ratio",
           "mean_length"]].sort_values("benefit_contribution_ratio", ascending=False)
    t.columns = ["族群", "旅次占比", "尖峰瓶頸車公里占比", "20km 補貼占比", "受益–貢獻比", "平均旅次長度（km）"]
    st.dataframe(t.style.format({"旅次占比": "{:.1%}", "尖峰瓶頸車公里占比": "{:.1%}", "20km 補貼占比": "{:.1%}",
                                 "受益–貢獻比": "{:.2f}", "平均旅次長度（km）": "{:.1f}"}),
                 width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# 頁面 3：AI 車流預測與歸因
# ---------------------------------------------------------------------------
def page_forecast() -> None:
    st.title("AI 車流預測與歸因")
    if missing("forecast_eval", "forecast_metrics", "forecast_importance"):
        return
    met = read_json("forecast_metrics")
    ev = read_parquet("forecast_eval")
    targets = {"pcu": "PCU 流量（每 5 分鐘）", "speed_median": "中位數車速（km/h）"}
    c1, c2 = st.columns(2)
    var = c1.radio("預測目標", list(targets), format_func=targets.get, horizontal=True)
    h = c2.radio("預測時距", CFG["forecast"]["horizons_min"], format_func=lambda x: f"t+{x} 分鐘", horizontal=True)

    vs = pd.DataFrame(met["vs_baseline"])
    vs = vs[(vs.target == var) & (vs.horizon_min == h)]
    cols = st.columns(len(vs))
    subset_zh = {"all": "全部時段", "peak": "尖峰", "offpeak": "離峰", "bottleneck_peak": "瓶頸門架尖峰"}
    for col, (_, r) in zip(cols, vs.iterrows()):
        col.metric(f"{subset_zh.get(r.subset, r.subset)} RMSE", f"{r.lightgbm_rmse:.2f}",
                   delta=f"{-r.improvement:+.1%} vs {r.best_baseline}", delta_color="inverse")
    m = pd.DataFrame(met["metrics"])
    m = m[(m.target == var) & (m.horizon_min == h) & (m.subset != "train_cv")]
    model_zh = {"lightgbm": "LightGBM", "naive": "Naive（t 時值）", "hist_mean": "歷史同時段平均",
                "seasonal_naive": "季節性 naive（上週同時）"}
    tbl = m.assign(model=m.model.map(model_zh), subset=m.subset.map(subset_zh)).pivot_table(
        index="model", columns="subset", values=["rmse", "mae", "smape"])
    st.dataframe(tbl.style.format("{:.3f}"), width="stretch")
    st.caption(f"測試期間：{met['split']['test_start']} 起（依時間切分，前 70% 訓練、15% 驗證、15% 測試）。"
               "MAPE 只在流量高於門檻時計算，另附 sMAPE。")

    e = ev[(ev.target == var) & (ev.horizon_min == h)]
    c1, c2 = st.columns(2)
    gids = sorted(e.gantry_id.unique())
    default = met["bottleneck_gantries"][0] if met["bottleneck_gantries"] else gids[0]
    gid = c1.selectbox("門架", gids, index=gids.index(default), format_func=corridor_label)
    days = sorted(e.ts_target.dt.date.unique())
    day = c2.selectbox("日期", days)
    st.plotly_chart(figures.forecast_example_fig(ev, var, targets[var], met["bottleneck_gantries"], gid, day, h),
                    width="stretch", config=PLOTLY_CFG)

    st.subheader("哪些因素與預測最相關？")
    gi = pd.DataFrame(met["shap_group_share"])
    st.plotly_chart(figures.shap_group_fig(gi, var, targets[var]), width="stretch", config=PLOTLY_CFG)
    ev_shap = pd.DataFrame(met.get("event_conditional_shap", []))
    if len(ev_shap):
        ev_shap = ev_shap[(ev_shap.target == var) & (ev_shap.horizon_min == h)]
        cond_zh = {"incident": "有事故時", "roadwork": "有施工時", "rain": "降雨時（上一小時 ≥ 0.5 mm）",
                   "rain_peak": "尖峰且降雨時"}
        st.markdown("**事件發生時的影響**：全體平均會被大量「沒有事件」的時段稀釋，因此另外只在事件發生的時段計算該特徵的 SHAP 值。")
        st.dataframe(ev_shap.assign(condition=ev_shap.condition.map(cond_zh))[
            ["condition", "n", "mean_shap", "mean_abs_shap", "mean_abs_shap_recent"]].rename(columns={
                "condition": "情況", "n": "樣本數", "mean_shap": "該特徵平均 SHAP（帶正負號）",
                "mean_abs_shap": "該特徵平均 |SHAP|", "mean_abs_shap_recent": "近期車流特徵合計 |SHAP|（對照）"})
            .style.format({"該特徵平均 SHAP（帶正負號）": "{:+.3f}", "該特徵平均 |SHAP|": "{:.3f}",
                           "近期車流特徵合計 |SHAP|（對照）": "{:.3f}"}), width="stretch", hide_index=True)
    imp = read_parquet("forecast_importance")
    imp = imp[(imp.target == var) & (imp.horizon_min == h)].nlargest(15, "mean_abs_shap")
    st.dataframe(imp[["feature", "group", "mean_abs_shap", "gain_share"]].rename(columns={
        "feature": "特徵", "group": "特徵群", "mean_abs_shap": "平均 |SHAP|", "gain_share": "Gain 占比"})
        .style.format({"平均 |SHAP|": "{:.3f}", "Gain 占比": "{:.1%}"}), width="stretch", hide_index=True)
    st.caption("SHAP 描述的是模型中的「關聯／貢獻」，不代表因果效果。")


# ---------------------------------------------------------------------------
# 頁面 4：以價制量政策實驗室
# ---------------------------------------------------------------------------
def page_lab() -> None:
    st.title("以價制量政策實驗室")
    if missing("sim_cells", "speed_flow_params"):
        return
    m, sd = sim_module()
    tw = CFG["time_windows"]
    with st.sidebar:
        st.header("政策參數")
        free_km = st.slider("每日免費里程（km）", 0.0, 20.0, float(CFG["pricing_baseline"]["free_km"]), 1.0)
        peak_mult = st.slider("尖峰費率倍數", 1.0, 2.0, 1.0, 0.1)
        off_disc = st.slider("離峰費率折扣", 0.5, 1.0, 1.0, 0.05)
        with st.expander("尖峰時段"):
            am = st.slider("早尖峰", value=(_t(tw["morning_peak"][0]), _t(tw["morning_peak"][1])),
                           min_value=_t("05:00"), max_value=_t("12:00"), step=pd.Timedelta(minutes=15).to_pytimedelta(),
                           format="HH:mm")
            pm = st.slider("晚尖峰", value=(_t(tw["evening_peak"][0]), _t(tw["evening_peak"][1])),
                           min_value=_t("14:00"), max_value=_t("22:00"), step=pd.Timedelta(minutes=15).to_pytimedelta(),
                           format="HH:mm")
        vc_zh = {"small": "小型車", "large": "大型車", "trailer": "聯結車"}
        classes = st.multiselect("適用車種", list(vc_zh), default=list(vc_zh), format_func=vc_zh.get)
        st.header("行為參數")
        el_scale = st.slider("價格彈性倍數", 0.5, 1.5, 1.0, 0.1, help="1.0 = config 的文獻值（或 DID 估計值）")
        vot_scale = st.slider("時間價值倍數", 0.7, 1.3, 1.0, 0.1)
        with st.expander("各族群彈性"):
            overrides = tuple((k, st.slider(k, -1.5, 0.0, float(v), 0.05))
                              for k, v in CFG["elasticity"]["by_segment"].items())
    params = dict(free_km_threshold=free_km, peak_multiplier=peak_mult, offpeak_discount=off_disc,
                  peak_windows=((am[0].strftime("%H:%M"), am[1].strftime("%H:%M")),
                                (pm[0].strftime("%H:%M"), pm[1].strftime("%H:%M"))),
                  apply_vehicle_classes=tuple(classes), elasticity_scale=el_scale, vot_scale=vot_scale,
                  elasticity_overrides=overrides)
    r = run_sim(tuple(params.items()))
    s = r["summary"]

    st.caption("所有數字皆為「平均一個平日」、經過研究廊道的旅次。")
    c = st.columns(5)
    c[0].metric("尖峰廊道旅次", f"{s['peak_trips1']:,.0f}", pct(s["peak_trip_change"]), delta_color="inverse")
    c[1].metric("尖峰延滯節省", f"{s['peak_delay_saving_veh_hr']:,.0f} 車·時")
    c[2].metric(f"瓶頸 {s['worst_gantry']} 尖峰車速", f"{s['worst_peak_speed1']:.1f} km/h",
                f"{s['worst_peak_speed1'] - s['worst_peak_speed0']:+.1f} km/h")
    c[3].metric("CO₂ 淨變化", f"{s['co2_net_change_kg'] / 1000:+,.1f} 公噸", delta_color="off",
                help="含廊道內車速改善、離開國道的旅次，以及改走平面道路增加的排放")
    c[4].metric("通行費收入變化", f"{s['revenue_change'] / 1e4:+,.1f} 萬元")

    c1, c2 = st.columns([3, 2])
    with c1:
        gb = r["gantry_bins"]
        gids = gb["gantry_ids"]
        gid = st.selectbox("門架", gids, index=gids.index(s["worst_gantry"]), format_func=corridor_label)
        i = gids.index(gid)
        times = [f"{b * 15 // 60:02d}:{b * 15 % 60:02d}" for b in range(96)]
        st.plotly_chart(figures.speed_profile(times, gb["speed0"][i], gb["speed1"][i],
                                              f"{corridor_label(gid)}：平日車速剖面",
                                              [(params["peak_windows"][0][0], params["peak_windows"][0][1]),
                                               (params["peak_windows"][1][0], params["peak_windows"][1][1])]),
                        width="stretch", config=PLOTLY_CFG)
    with c2:
        st.markdown("**減少的尖峰旅次去向**")
        flow = pd.DataFrame({"去向": ["轉移至肩峰", "改搭大眾運輸", "改走平面道路", "取消旅次", "離峰誘發（新增）"],
                             "每平日旅次": [s["shifted"], s["to_transit"], s["to_surface"], s["cancelled"], s["induced"]]})
        st.dataframe(flow.style.format({"每平日旅次": "{:,.0f}"}), hide_index=True, width="stretch")
        st.markdown("**減碳拆解（公噸 CO₂／平日）**")
        co2 = pd.DataFrame({"項目": ["廊道內", "廊道外國道里程", "改走平面道路（增加）", "合計"],
                            "變化": [(s["co2_corridor1_kg"] - s["co2_corridor0_kg"]) / 1000,
                                     s["co2_freeway_outside_change_kg"] / 1000, s["co2_surface_added_kg"] / 1000,
                                     s["co2_net_change_kg"] / 1000]})
        st.dataframe(co2.style.format({"變化": "{:+,.2f}"}), hide_index=True, width="stretch")

    st.subheader("公平性：各族群負擔")
    seg = r["by_segment"].copy()
    seg["族群"] = seg.segment.map(SEGMENT_ZH)
    st.dataframe(seg[["族群", "trips0", "trips1", "trip_change", "d_toll_per_trip", "burden"]].rename(columns={
        "trips0": "現行旅次", "trips1": "新政策旅次", "trip_change": "旅次變化", "d_toll_per_trip": "每趟通行費增加（元）",
        "burden": "族群總負擔增加（元）"}).style.format({"現行旅次": "{:,.0f}", "新政策旅次": "{:,.0f}", "旅次變化": "{:+.1%}",
                                                 "每趟通行費增加（元）": "{:+.1f}", "族群總負擔增加（元）": "{:+,.0f}"}),
                 hide_index=True, width="stretch")
    st.subheader("受困通勤族熱區（高負擔、低替代）")
    st.caption("CCB = Σ 通行費增加 × (1 − 替代可及性)，只計通勤型 OD 的尖峰旅次。")
    ccb = r["ccb_od"].head(15)
    if len(ccb) and ccb.ccb.sum() > 0:
        st.dataframe(ccb.rename(columns={"entry_ic": "入口", "exit_ic": "出口", "trips": "尖峰旅次", "ccb": "受困負擔（元/平日）",
                                         "A_od": "替代可及性", "mean_d_toll": "每趟增加（元）", "L": "長度（km）"})
                     .style.format({"尖峰旅次": "{:,.0f}", "受困負擔（元/平日）": "{:,.0f}", "替代可及性": "{:.2f}",
                                    "每趟增加（元）": "{:.1f}", "長度（km）": "{:.1f}"}),
                     hide_index=True, width="stretch")
    else:
        st.write("此情境下通勤型旅次沒有增加負擔。")

    st.subheader("預設情境比較")
    sc = read_parquet("scenarios")
    if sc is not None:
        t = sc[["scenario", "peak_trip_change", "peak_delay_saving_veh_hr", "worst_peak_speed1", "co2_net_change_kg",
                "revenue_change", "ccb_total"]].copy()
        t["co2_net_change_kg"] /= 1000
        t["revenue_change"] /= 1e4
        t.columns = ["情境", "尖峰旅次變化", "尖峰延滯節省（車·時）", "瓶頸尖峰車速（km/h）", "CO₂ 淨變化（公噸）",
                     "收入變化（萬元）", "受困通勤負擔（元）"]
        st.dataframe(t.style.format({"尖峰旅次變化": "{:+.1%}", "尖峰延滯節省（車·時）": "{:,.0f}",
                                     "瓶頸尖峰車速（km/h）": "{:.1f}", "CO₂ 淨變化（公噸）": "{:+,.1f}",
                                     "收入變化（萬元）": "{:+,.1f}", "受困通勤負擔（元）": "{:,.0f}"}),
                     hide_index=True, width="stretch")
    sens = read_parquet("sensitivity")
    if sens is not None:
        st.subheader("敏感度分析（中心情境：尖峰 1.5 倍＋離峰 0.7 倍）")
        c1, c2 = st.columns(2)
        c1.plotly_chart(figures.tornado(sens, "peak_delay_saving_veh_hr", "尖峰延滯節省（車·時）"),
                        width="stretch", config=PLOTLY_CFG)
        c2.plotly_chart(figures.tornado(sens, "revenue_change", "收入變化（元）"), width="stretch",
                        config=PLOTLY_CFG)


def _t(hhmm: str) -> Any:
    return pd.Timestamp(f"2000-01-01 {hhmm}").to_pydatetime().time()


# ---------------------------------------------------------------------------
# 頁面 5：研究方法與限制
# ---------------------------------------------------------------------------
def page_method() -> None:
    st.title("研究方法與限制")
    st.markdown(f"""
**研究廊道**：{CFG['project']['target_corridor']}　**研究期間**：{CFG['study_period']['start']} 至 {CFG['study_period']['end']}

**資料來源**：高速公路局 TDCS（M03A 流量、M05A 車速、M06A 旅次軌跡、M08A OD 旅次量）、一分鐘即時事件、ETC 門架靜態資料；
中央氣象署 CODiS 測站逐時觀測；交通部 TDX 公路客運站牌與臺鐵、高鐵車站；遠通電收連續假期收費計畫公告。

**方法**
1. DuckDB 處理 M06A 旅次軌跡，推得出入口交流道、廊道通行時間與現行通行費（模組 01）
2. 全線車速熱力圖與壅塞排名、BPR 速度–流量模型（模組 02）
3. 規則分群、K-Prototypes 旅次分群（Gower 距離 Silhouette）、OD 時間樣態 K-Means／階層式分群（模組 03）
4. LightGBM 短期預測（direct 策略、時間切分），與三種 baseline 比較，以 SHAP 解釋（模組 04）
5. 連假暫停 20km 優惠的劑量反應 DID，估計一般化成本彈性（模組 05）
6. 交流道緩衝區內的客運路線與鐵路車站，建立替代可及性指數（模組 06）
7. 一般化成本 × 固定彈性需求模型，增量 BPR 估計車速，並計算減碳、收入與受困通勤族負擔（模組 07）
""")
    st.subheader("研究限制")
    st.markdown("""
- **L1**：20km 優惠是每車每日累計，但 M06A 沒有車輛識別碼，只能以單趟近似（來回各 15 km 的通勤者實際要付 10 km）。
- **L2**：M06A 只記錄國道內的路徑，起訖點是交流道，不是真實的出發地與目的地。
- **L3**：價格彈性具不確定性，以敏感度分析與 DID 區間交叉檢驗。
- **L4**：速度–流量模型是路段層級，沒有模擬網路均衡與上下游回堵；瓶頸車速受下游回堵影響時，BPR 會低估改善幅度。
- **L5**：替代可及性沒有納入班距、票價與轉乘時間。
- **L6**：氣象測站只代表測站附近的天候。
- **L7**：交流道位置是由門架座標推估的。
- **L8**：連假自然實驗的旅次組成與平日不同，彈性估計可能有偏誤。
""")
    dq = read_json("data_quality")
    if dq:
        st.subheader("資料品質")
        r = dq["m06a_vs_m03a"]
        c = st.columns(3)
        c[0].metric("M06A ÷ M03A 門架通過量", f"{r['overall_ratio']:.3f}")
        c[1].metric("5 分鐘時空表完整率", f"{dq['bottleneck_ts']['row_completeness']:.1%}")
        c[2].metric("車速缺值率", f"{dq['bottleneck_ts']['speed_missing_rate']:.1%}")
        st.dataframe(pd.DataFrame(r["by_gantry"]).rename(columns={"gantry_id": "門架", "m03a_volume": "M03A 流量",
                                                                  "m06a_passes": "M06A 通過量", "ratio": "比值"}),
                     hide_index=True, width="stretch")
    est = read_json("elasticity_estimates")
    if est:
        st.subheader("彈性實證（DID）")
        res = pd.DataFrame(est["results"]).T[["beta", "se", "pvalue", "n_obs", "n_od"]]
        res.index = res.index.map({"main": "主模型", "R1_distband_x_day_fe": "R1 距離帶 × 日固定效果",
                                   "R2_short_only": "R2 只用短程 OD", "R3_placebo_prior_weekend": "R3 安慰劑（連假前週末）",
                                   "R4_near_controls": "R4 鄰近週末對照"}.get)
        st.dataframe(res.rename(columns={"beta": "β（彈性）", "se": "標準誤", "pvalue": "p 值", "n_obs": "觀測數",
                                         "n_od": "OD 數"}).style.format({"β（彈性）": "{:.3f}", "標準誤": "{:.3f}",
                                                                        "p 值": "{:.3g}"}), width="stretch")
        st.info(est["recommended"]["note"])
        st.plotly_chart(figures.dose_response_fig(read_parquet("did_panel")), width="stretch", config=PLOTLY_CFG)


PAGES = {"1 瓶頸診斷": page_bottleneck, "2 用路人結構": page_users, "3 AI 車流預測與歸因": page_forecast,
         "4 以價制量政策實驗室": page_lab, "5 研究方法與限制": page_method}

with st.sidebar:
    st.markdown(f"### {CFG['project']['name']}")
    page = st.radio("頁面", list(PAGES), label_visibility="collapsed")
PAGES[page]()
