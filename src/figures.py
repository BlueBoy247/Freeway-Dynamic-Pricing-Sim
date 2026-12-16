"""圖表產生函式：模組 02–07 輸出 HTML 與 app.py 共用，輸入皆為 data/processed 的彙總表。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from viz import (DIRECTION_ZH, FEATURE_GROUP_ZH, PROFILE_ZH, DIVERGING_RED_BLUE, GRAY, INK_2, PERIOD_ZH, SEGMENT_ORDER,
                 SEGMENT_ZH, SERIES)

DAY_TYPE_ZH = {"weekday": "平日", "weekend": "一般假日", "holiday": "連續假期"}


def _tod_label(minutes: pd.Series | np.ndarray) -> list[str]:
    return [f"{int(m) // 60:02d}:{int(m) % 60:02d}" for m in minutes]


def speed_heatmap(hm: pd.DataFrame, direction: str, day_types: tuple[str, ...] = ("weekday", "weekend"),
                  slow_kmh: float = 60, corridor_km: tuple[float, float] | None = None) -> go.Figure:
    """時段 × 里程的平均車速熱力圖（雙極色階：以壅塞門檻為中點，紅＝慢、藍＝快）。

    hm 欄位：direction, day_type, tod, km, gantry_id, speed_mean
    """
    sub = hm[(hm.direction == direction) & hm.day_type.isin(day_types)]
    fig = make_subplots(rows=1, cols=len(day_types), shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=[DAY_TYPE_ZH[d] for d in day_types])
    zmin, zmax = 20.0, 2 * slow_kmh - 20.0   # 讓 slow_kmh 落在色階正中央
    for i, d in enumerate(day_types, start=1):
        p = sub[sub.day_type == d].pivot_table(index="km", columns="tod", values="speed_mean")
        fig.add_trace(go.Heatmap(
            z=p.values, x=_tod_label(p.columns), y=p.index, zmin=zmin, zmax=zmax,
            colorscale=DIVERGING_RED_BLUE, showscale=(i == len(day_types)),
            colorbar=dict(title="車速<br>km/h", tickvals=[20, 40, slow_kmh, 80, zmax]),
            hovertemplate="里程 %{y:.1f} K<br>時段 %{x}<br>平均車速 %{z:.0f} km/h<extra></extra>",
        ), row=1, col=i)
        if corridor_km:
            for y in corridor_km:
                fig.add_hline(y=y, line=dict(color=INK_2, width=1, dash="dot"), row=1, col=i)
    fig.update_yaxes(title_text="里程（K，上方為北端）", row=1, col=1)
    fig.update_yaxes(autorange="reversed")   # 與地圖一致：里程 0（北端）在上
    ticks = [f"{h:02d}:00" for h in range(0, 24, 3)]
    fig.update_xaxes(tickmode="array", tickvals=ticks, ticktext=ticks)
    fig.update_layout(title=f"國道 1 號{DIRECTION_ZH[direction]}：平均車速時空熱力圖"
                            f"（紅色 < {slow_kmh:.0f} km/h）", height=620, margin=dict(l=70, t=90))
    return fig


def bottleneck_rank_bar(rank: pd.DataFrame, top: int = 15) -> go.Figure:
    """瓶頸排名：平日尖峰車速 < 門檻的時段占比（前 top 名，廊道門架以主色、其他以灰色）。"""
    r = rank.nsmallest(top, "rank").iloc[::-1]
    labels = [f"{g}　{s}" for g, s in zip(r.gantry_id, r.section)]
    colors = [SERIES[0] if c else GRAY for c in r.is_corridor]
    fig = go.Figure(go.Bar(
        x=r.slow_share_peak, y=labels, orientation="h", marker=dict(color=colors, cornerradius=4),
        customdata=np.stack([r.slow_share_am, r.slow_share_pm, r.speed_peak_mean], axis=1),
        hovertemplate=("%{y}<br>尖峰壅塞占比 %{x:.1%}<br>早尖峰 %{customdata[0]:.1%}　"
                       "晚尖峰 %{customdata[1]:.1%}<br>尖峰平均車速 %{customdata[2]:.0f} km/h<extra></extra>"),
        text=[f"{v:.0%}" for v in r.slow_share_peak], textposition="outside",
    ))
    fig.update_layout(title=f"國道 1 號瓶頸排名（平日尖峰車速過低的時段占比，前 {top} 名；藍色為研究廊道）",
                      xaxis=dict(title="平日尖峰 5 分鐘時段中車速過低的占比", tickformat=".0%"),
                      yaxis=dict(automargin=True), height=max(420, 28 * top + 120), margin=dict(l=20))
    return fig


def composition_bar(comp: pd.DataFrame, period: str) -> go.Figure:
    """各廊道門架某時段的車流組成（100% 堆疊橫條；值為占比）。

    comp 欄位：gantry_id, label, period, segment, trips, share
    """
    sub = comp[comp.period == period]
    order = sub.drop_duplicates("gantry_id").sort_values(["direction", "corridor_order"])
    fig = go.Figure()
    for i, seg in enumerate(SEGMENT_ORDER):
        s = sub[sub.segment == seg].set_index("gantry_id").reindex(order.gantry_id)
        fig.add_trace(go.Bar(
            y=order.label, x=s.share, name=SEGMENT_ZH[seg], orientation="h",
            marker=dict(color=SERIES[i], line=dict(color="#ffffff", width=2)),
            customdata=s.trips, hovertemplate=f"{SEGMENT_ZH[seg]}<br>%{{y}}<br>占比 %{{x:.1%}}"
                                              f"（%{{customdata:,.0f}} 趟）<extra></extra>",
        ))
    fig.update_layout(barmode="stack", title=f"廊道門架車流組成：{PERIOD_ZH.get(period, period)}",
                      xaxis=dict(tickformat=".0%", title="占該門架通過旅次的比例"),
                      yaxis=dict(automargin=True), legend=dict(traceorder="normal"), height=440, margin=dict(l=20))
    return fig


def sankey(flows: pd.DataFrame, title: str) -> go.Figure:
    """入口交流道 → 門架 → 出口交流道（flows 欄位：source, target, value；value 為每日平均旅次）。"""
    nodes = list(dict.fromkeys(list(flows.source) + list(flows.target)))
    idx = {n: i for i, n in enumerate(nodes)}
    fig = go.Figure(go.Sankey(
        node=dict(label=nodes, pad=14, thickness=14, color=SERIES[0], line=dict(width=0)),
        link=dict(source=[idx[s] for s in flows.source], target=[idx[t] for t in flows.target],
                  value=flows.value, color="rgba(37,125,224,0.25)",
                  hovertemplate="%{source.label} → %{target.label}<br>每日平均 %{value:,.0f} 趟<extra></extra>"),
    ))
    fig.update_layout(title=title, height=560)
    return fig


def bpr_fit_plot(points: pd.DataFrame, params: dict[str, dict], gantry_ids: list[str],
                 labels: dict[str, str]) -> go.Figure:
    """速度–流量（BPR）擬合：x = v/c，y = t/t0；點為 15 分鐘觀測，線為擬合曲線（小多圖）。"""
    n = len(gantry_ids)
    cols = min(n, 5)
    rows = int(np.ceil(n / cols))
    fig = make_subplots(rows=rows, cols=cols, shared_yaxes=True, vertical_spacing=0.16,
                        subplot_titles=[f"{labels.get(g, g)}<br><span style='font-size:11px'>R² 分組 {params[g]['r2']:.2f}"
                                        f"｜觀測 {params[g]['r2_obs']:.2f}</span>" for g in gantry_ids])
    xs = np.linspace(0, 1.2, 100)
    for k, g in enumerate(gantry_ids):
        r, c = k // cols + 1, k % cols + 1
        p = points[points.gantry_id == g]
        if len(p) > 3000:
            p = p.sample(3000, random_state=0)
        fig.add_trace(go.Scattergl(x=p.vc, y=p.t_ratio, mode="markers", showlegend=k == 0,
                                   name="15 分鐘觀測", marker=dict(size=4, color=SERIES[0], opacity=0.25),
                                   hovertemplate="v/c %{x:.2f}<br>t/t0 %{y:.2f}<extra></extra>"),
                      row=r, col=c)
        prm = params[g]
        fig.add_trace(go.Scatter(x=xs, y=1 + prm["alpha"] * xs ** prm["beta"], mode="lines",
                                 showlegend=k == 0, name="BPR 擬合", line=dict(color=SERIES[1], width=2),
                                 hovertemplate="v/c %{x:.2f}<br>擬合 t/t0 %{y:.2f}<extra></extra>"),
                      row=r, col=c)
    fig.update_yaxes(range=[0.8, 4], title_text="t / t0", col=1)
    fig.update_xaxes(title_text="v / c")
    fig.update_annotations(font_size=12)
    fig.update_layout(title=dict(text="廊道門架速度–流量（BPR）擬合", y=0.99, yanchor="top"),
                      height=340 * rows + 120, margin=dict(t=130),
                      legend=dict(orientation="h", x=1, xanchor="right", y=1.1, yanchor="bottom"))
    return fig


def speed_profile(times: list[str], speed0: np.ndarray, speed1: np.ndarray, title: str,
                  peak_spans: list[tuple[str, str]] | None = None) -> go.Figure:
    """單一門架的平日車速時間剖面：現行 vs 新政策（兩條線，直接標註於線尾）。"""
    fig = go.Figure()
    for y, name, color, dash in ((speed0, "現行政策", GRAY, "dot"), (speed1, "新政策", SERIES[0], None)):
        fig.add_trace(go.Scatter(x=times, y=y, name=name, mode="lines", line=dict(color=color, width=2, dash=dash),
                                 hovertemplate="%{x}　%{y:.1f} km/h<extra>" + name + "</extra>"))
    for a, b in peak_spans or []:
        fig.add_vrect(x0=a, x1=b, fillcolor="#efefef", opacity=0.6, line_width=0, layer="below")
    fig.update_layout(title=title, yaxis=dict(title="平均車速（km/h）"), xaxis=dict(nticks=13),
                      hovermode="x unified", height=380)
    return fig


def tornado(sens: pd.DataFrame, metric: str, metric_zh: str, fmt: str = ",.0f") -> go.Figure:
    """敏感度分析的 tornado 圖：各參數變動下，指標相對中心情境的變化（單一軸）。"""
    center = float(sens[f"{metric}_center"].iloc[0])
    d = sens.assign(delta=sens[metric] - center)
    d["param"] = d.variation.str.replace(r" [×−+].*", "", regex=True)
    order = d.groupby("param").delta.apply(lambda s: s.abs().max()).sort_values().index.tolist()
    fig = go.Figure()
    for i, (side, m) in enumerate((("下修", d.variation.str.contains("×0.5|−")),
                                   ("上修", d.variation.str.contains("×1.5|\\+")))):
        sub = d[m].set_index("param").reindex(order)
        fig.add_trace(go.Bar(y=order, x=sub.delta, orientation="h", name=side,
                             marker=dict(color=SERIES[i], cornerradius=4), customdata=sub.variation,
                             hovertemplate="%{customdata}<br>相對中心情境：%{x:" + fmt + "}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=INK_2, width=1))
    fig.update_layout(barmode="overlay", title=f"敏感度分析：{metric_zh}（中心值 {center:{fmt}}）",
                      xaxis=dict(title=f"{metric_zh}的變化", tickformat=fmt), height=300, margin=dict(l=140))
    return fig


def burden_figure(df: pd.DataFrame, labels: dict[str, str], title: str) -> go.Figure:
    """貢獻 vs 受益：各族群的尖峰瓶頸車公里占比與 20km 補貼占比（並列橫條，同一軸）。"""
    d = df.copy()
    if "label" not in d or d["label"].isna().any():
        d["label"] = d.grp.astype(str).map(labels).fillna(d.grp.astype(str))
    d = d.sort_values("subsidy_share")
    fig = go.Figure()
    for col, name, color in (("peak_bottleneck_vkm_share", "尖峰瓶頸車公里占比（造成的壅塞）", SERIES[1]),
                             ("subsidy_share", "20km 優惠補貼占比（享有的補貼）", SERIES[0])):
        fig.add_trace(go.Bar(y=d.label, x=d[col], name=name, orientation="h",
                             marker=dict(color=color, cornerradius=4),
                             text=[f"{v:.0%}" for v in d[col]], textposition="outside",
                             hovertemplate="%{y}<br>" + name + "：%{x:.1%}<extra></extra>"))
    fig.update_layout(barmode="group", title=title, xaxis=dict(tickformat=".0%", title="占全體的比例"),
                      yaxis=dict(automargin=True), height=max(380, 70 * len(d) + 140), margin=dict(l=20), bargap=0.3)
    return fig


def profile_figure(od: pd.DataFrame) -> go.Figure:
    """各 OD 時間樣態的平均 24 小時旅次比例（折線，直接標註）。"""
    hcols = [f"h{h:02d}" for h in range(24)]
    fig = go.Figure()
    order = ["commute_bimodal", "am_peak", "pm_peak", "flat"]
    for i, lab in enumerate([l for l in order if l in set(od.profile_label)]):
        sub = od[od.profile_label == lab]
        w = sub.n_trips.to_numpy()[:, None]
        mean = (sub[hcols].to_numpy() * w).sum(axis=0) / w.sum()
        fig.add_trace(go.Scatter(x=list(range(24)), y=mean, mode="lines", line=dict(width=2, color=SERIES[i]),
                                 name=f"{PROFILE_ZH[lab]}（{len(sub)} 個 OD）",
                                 hovertemplate="%{x} 時<br>旅次比例 %{y:.1%}<extra>" + PROFILE_ZH[lab] + "</extra>"))
    fig.update_layout(title="平日 OD 時間樣態（各群旅次量加權的 24 小時分布）",
                      xaxis=dict(title="進入廊道的小時", dtick=2), yaxis=dict(title="旅次比例", tickformat=".0%"),
                      height=440, hovermode="x unified")
    return fig


def k_selection_figure(ksel: pd.DataFrame) -> go.Figure:
    """k 的選擇：Silhouette（Gower）；成本另見表格，避免雙軸。"""
    fig = go.Figure(go.Scatter(x=ksel.k, y=ksel.silhouette_gower, mode="lines+markers",
                               line=dict(width=2, color=SERIES[0]), marker=dict(size=8),
                               hovertemplate="k=%{x}<br>Silhouette %{y:.3f}<extra></extra>"))
    chosen = ksel[ksel.chosen]
    fig.add_trace(go.Scatter(x=chosen.k, y=chosen.silhouette_gower, mode="markers+text", text=["選定"],
                             textposition="top center", marker=dict(size=12, color=SERIES[1]), showlegend=False))
    fig.update_layout(title="K-Prototypes 群數選擇（Gower 距離 Silhouette，抽樣計算）",
                      xaxis=dict(title="k", dtick=1), yaxis=dict(title="Silhouette"), showlegend=False, height=380)
    return fig


def forecast_example_fig(ev: pd.DataFrame, var: str, var_zh: str, bottlenecks: list[str],
                         gantry_id: str | None = None, day: Any = None, horizon: int | None = None) -> go.Figure:
    """測試期間某門架、某日的實際值 vs LightGBM 預測與季節性 naive（預設：第一個瓶頸門架、第一個有早尖峰的日子）。"""
    h = horizon or int(ev.horizon_min.min())
    e = ev[(ev.target == var) & (ev.horizon_min == h)]
    gid = gantry_id or (bottlenecks[0] if bottlenecks else e.gantry_id.iloc[0])
    e = e[e.gantry_id == gid]
    if day is None:
        days = e[e.period == "am_peak"].ts_target.dt.normalize().unique()
        day = days[0] if len(days) else e.ts_target.dt.normalize().iloc[0]
    day = pd.Timestamp(day).normalize()
    e = e[e.ts_target.dt.normalize() == day].sort_values("ts_target")
    fig = go.Figure()
    for col, name, color, dash in (("y_true", "實際值", INK_2, None), ("y_pred", "LightGBM 預測", SERIES[0], None),
                                   ("seasonal_naive", "上週同時（季節性 naive）", SERIES[1], "dot")):
        fig.add_trace(go.Scatter(x=e.ts_target, y=e[col], name=name, mode="lines",
                                 line=dict(color=color, width=2, dash=dash)))
    fig.update_layout(title=f"{gid}　{day:%Y-%m-%d}：{var_zh}（t+{h} 分鐘預測）",
                      yaxis_title=var_zh, hovermode="x unified", height=420)
    return fig


def shap_group_fig(group_imp: pd.DataFrame, var: str, var_zh: str) -> go.Figure:
    """各特徵群的 SHAP 貢獻占比（不同預測時距並列）。"""
    g = group_imp[group_imp.target == var]
    fig = go.Figure()
    for i, (h, sub) in enumerate(g.groupby("horizon_min")):
        sub = sub.set_index("group").reindex(list(FEATURE_GROUP_ZH)).fillna(0)
        fig.add_trace(go.Bar(y=[FEATURE_GROUP_ZH[x] for x in sub.index], x=sub.shap_share, orientation="h",
                             name=f"t+{h} 分鐘", marker=dict(color=SERIES[i], cornerradius=4),
                             hovertemplate="%{y}：%{x:.1%}<extra>t+" + str(h) + " 分鐘</extra>"))
    fig.update_layout(title=f"預測{var_zh}的特徵群貢獻（平均 |SHAP| 占比；屬關聯而非因果）",
                      xaxis=dict(tickformat=".0%"), yaxis=dict(automargin=True), barmode="group", height=400,
                      margin=dict(l=20))
    return fig


KIND_ZH = {"holiday": "連續假期", "discount_weekend": "清明前週末（7 折）", "single_day": "單日國定假日",
           "spring_festival": "春節"}
BAND_ZH = {"short": "短程（< 20 km）", "medium": "中程（20–50 km）", "long": "長途（≥ 50 km）"}


def dose_response_fig(panel: pd.DataFrame, kind: str | None = None) -> go.Figure:
    """各 OD：事件日相對對照日的旅次量 log 變化 vs 一般化成本變動率（可限定事件類型，同一 OD 取平均）。

    panel 欄位：event, kind, od, L, pct_dgc, dlog, control_trips（模組 05 的 did_panel）
    """
    d = panel if kind is None else panel[panel.kind == kind]
    g = d.groupby("od").agg(pct_dgc=("pct_dgc", "mean"), dlog=("dlog", "mean"), L=("L", "first"),
                            w=("control_trips", "first"))
    g["dlog_adj"] = g.dlog - np.average(g.dlog, weights=g.w)        # 扣除共同的事件效果
    slope = np.polyfit(g.pct_dgc, g.dlog_adj, 1, w=np.sqrt(g.w))
    xs = np.linspace(g.pct_dgc.min(), g.pct_dgc.max(), 50)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=g.pct_dgc, y=g.dlog_adj, mode="markers", name="OD 對",
        marker=dict(size=np.clip(np.sqrt(g.w) / 2, 4, 30), color=SERIES[0], opacity=0.55,
                    line=dict(color="#ffffff", width=1)),
        customdata=np.stack([g.index, g.L, g.w], axis=1),
        hovertemplate=("%{customdata[0]}<br>長度 %{customdata[1]:.1f} km<br>對照日均 %{customdata[2]:.0f} 趟<br>"
                       "ΔGC %{x:.1%}<br>旅次 log 變化（扣除共同效果）%{y:.3f}<extra></extra>")))
    fig.add_trace(go.Scatter(x=xs, y=np.polyval(slope, xs), mode="lines", name=f"加權迴歸線（斜率 {slope[0]:.2f}）",
                             line=dict(color=SERIES[1], width=2)))
    fig.add_hline(y=0, line=dict(color=GRAY, width=1))
    fig.add_vline(x=0, line=dict(color=GRAY, width=1))
    fig.update_layout(title=f"劑量反應：一般化成本變動 vs 旅次量變化（{KIND_ZH.get(kind, '全部事件')}）",
                      xaxis=dict(title="一般化成本變動率 %ΔGC（短程漲、長途降）", tickformat=".0%"),
                      yaxis=dict(title="旅次量 log 變化（相對對照日，已扣除平均）"), height=480,
                      legend=dict(orientation="h", y=-0.2))
    return fig


def event_forest_fig(ev: pd.DataFrame, placebo: pd.DataFrame, v: str = "_weighted") -> go.Figure:
    """各價格事件的 β 與 95% 信賴區間；灰色帶為假事件（一般週末）β 的 2.5–97.5 百分位。

    v：估計變體欄位後綴（"_weighted" 旅次加權、"" OD 等權、"_within_band" 距離帶內）。
    """
    ev = ev.sort_values("start").copy()
    ev["b"], ev["s"], ev["p"] = ev[f"beta{v}"], ev[f"se{v}"], ev[f"ri_pvalue{v}"]
    fig = go.Figure()
    for rate in (0.9, 0.63):
        b = placebo.loc[placebo.rate_small == rate, f"beta{v}"]
        if len(b):
            lo, hi = np.quantile(b, [0.025, 0.975])
            fig.add_vrect(x0=lo, x1=hi, fillcolor=GRAY, opacity=0.18 if rate == 0.9 else 0.10, line_width=0)
    for i, (kind, d) in enumerate(ev.groupby("kind", sort=False)):
        fig.add_trace(go.Scatter(
            x=d.b, y=d.event, mode="markers", name=KIND_ZH.get(kind, kind),
            marker=dict(size=10, color=SERIES[i % len(SERIES)], line=dict(color="#ffffff", width=2)),
            error_x=dict(type="data", array=1.96 * d.s, color=SERIES[i % len(SERIES)], thickness=2, width=0),
            customdata=np.stack([d.treated_days, d.n_control_days, d.p], axis=1),
            hovertemplate=("%{y}<br>β = %{x:.2f}<br>處理日 %{customdata[0]}<br>對照日 %{customdata[1]} 天<br>"
                           "隨機化 p = %{customdata[2]:.3f}<extra></extra>")))
    fig.add_vline(x=0, line=dict(color=INK_2, width=1))
    vz = {"_weighted": "旅次加權", "": "OD 等權", "_within_band": "距離帶內"}.get(v, v)
    fig.update_layout(title=f"各價格事件的彈性估計（{vz}；灰帶：一般週末假事件的 95% 範圍）",
                      xaxis=dict(title="β（一般化成本彈性）"), yaxis=dict(autorange="reversed", title=None, automargin=True),
                      height=max(440, 30 * len(ev) + 180), legend=dict(orientation="h", y=-0.18), margin=dict(l=20))
    return fig


def bunching_fig(b: pd.DataFrame) -> go.Figure:
    """05:00 收費斷點：夜間免費連假日相對一般週末的出發量比值（已用 06:00 後標準化），依距離帶。"""
    fig = go.Figure()
    for i, band in enumerate(["short", "medium", "long"]):
        d = b[b.band == band].sort_values("bin15")
        fig.add_trace(go.Scatter(x=d.time, y=d.ratio, mode="lines+markers", name=BAND_ZH[band], connectgaps=False,
                                 line=dict(color=SERIES[i], width=2), marker=dict(size=8),
                                 hovertemplate=f"{BAND_ZH[band]}<br>%{{x}}<br>比值 %{{y:.2f}}<extra></extra>"))
    fig.add_hline(y=1, line=dict(color=GRAY, width=1, dash="dot"))
    fig.add_vline(x="05:00", line=dict(color=INK_2, width=1, dash="dash"))
    fig.add_annotation(x="05:00", y=1, yref="paper", text="05:00 開始收費", showarrow=False, xanchor="left",
                       yanchor="top", xshift=4)
    fig.add_annotation(x="05:00", y=0, yref="paper", text="05:00–05:15 略去（M06A 在恢復收費時切分旅次）",
                       showarrow=False, xanchor="left", yanchor="bottom", xshift=4, font=dict(size=11, color=INK_2))
    fig.update_layout(title="連假 05:00 收費斷點：出發時間是否提前？",
                      xaxis=dict(title="出發時間（15 分鐘）"), yaxis=dict(title="連假 ÷ 一般週末（06:00 後 = 1）"),
                      height=440, legend=dict(orientation="h", y=-0.2))
    return fig


def queue_validation_fig(v: pd.DataFrame) -> go.Figure:
    """排隊模型的延滯驗證：M06A 小客車旅行時間的延滯 vs 路段車速推算的延滯（平日各時段平均，單一軸）。"""
    d = v.assign(t=v.bin15 * 15).groupby("t")[["m06a_delay_min", "section_delay_min"]].mean().reset_index()
    times = _tod_label(d.t)
    fig = go.Figure()
    for col, name, color, dash in (("m06a_delay_min", "ETC 實測（M06A 小客車）", SERIES[0], None),
                                   ("section_delay_min", "路段車速推算（排隊模型使用）", SERIES[1], "dash")):
        fig.add_trace(go.Scatter(x=times, y=d[col], name=name, mode="lines", line=dict(color=color, width=2, dash=dash),
                                 hovertemplate="%{x}　%{y:.2f} 分鐘<extra>" + name + "</extra>"))
    fig.update_layout(title="每車延滯：ETC 實測 vs 路段車速推算（平日平均）", yaxis=dict(title="每車延滯（分鐘）"),
                      xaxis=dict(nticks=16), hovermode="x unified", height=360,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    return fig


def queue_profile_fig(q: dict[str, np.ndarray], title: str, peak_spans: list[tuple[str, str]] | None = None
                      ) -> go.Figure:
    """瓶頸排隊車輛數的平日剖面（5 分鐘）：現行 vs 新政策。"""
    times = _tod_label(np.arange(len(q["Q0"])) * 5)
    fig = go.Figure()
    for y, name, color, dash in ((q["Q0"], "現行政策", GRAY, "dot"), (q["Q1"], "新政策", SERIES[0], None)):
        fig.add_trace(go.Scatter(x=times, y=y, name=name, mode="lines", line=dict(color=color, width=2, dash=dash),
                                 hovertemplate="%{x}　%{y:,.0f} PCU<extra>" + name + "</extra>"))
    for a, b in peak_spans or []:
        fig.add_vrect(x0=a, x1=b, fillcolor="#efefef", opacity=0.6, line_width=0, layer="below")
    fig.update_layout(title=title, yaxis=dict(title="排隊車輛數（PCU，平日平均）", rangemode="tozero"),
                      xaxis=dict(nticks=13), hovermode="x unified", height=360,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    return fig


def cumulative_curve_fig(q: pd.DataFrame, day: str, h0: int = 12, h1: int = 22) -> go.Figure:
    """單日的 Newell 累積曲線（斜座標）：累積到達 A(t) 與累積疏解 D(t)，皆扣除參考流率 q₀·t。

    累積量動輒數萬輛，排隊只有數百輛，直接畫會看不出差距；扣除同一條參考線（q₀ = 該時段平均疏解率）後，
    兩線的垂直距離仍 = 排隊車輛數，斜率變化則顯示到達或疏解高於／低於平均。
    """
    d = q[(q.k >= h0 * 12) & (q.k < h1 * 12)].sort_values("k")
    q0 = float(d.D.mean())                  # 每 5 分鐘的平均疏解量
    times = _tod_label(d.k * 5 + 5)        # 每個 5 分鐘區間結束時的累積量
    ref = q0 * np.arange(1, len(d) + 1)
    A = (d.lam.cumsum() + d.Q.iloc[0]).to_numpy() - ref
    D = d.D.cumsum().to_numpy() - ref
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=times, y=D, name="累積疏解 D(t)", mode="lines", line=dict(color=SERIES[1], width=2),
                             hovertemplate="%{x}　%{y:+,.0f}<extra>累積疏解（扣參考線）</extra>"))
    fig.add_trace(go.Scatter(x=times, y=A, name="累積到達 A(t)", mode="lines", line=dict(color=SERIES[0], width=2),
                             fill="tonexty", fillcolor="rgba(160,160,160,0.3)",
                             hovertemplate="%{x}　%{y:+,.0f}<extra>累積到達（扣參考線）</extra>"))
    hours = [f"{h:02d}:00" for h in range(h0 + 1, h1 + 1)]
    fig.update_layout(title=f"累積曲線（{day}）：灰色面積 = 總排隊延滯",
                      yaxis=dict(title=f"累積車輛數 − {q0 * 12:,.0f} PCU/時 × t"),
                      xaxis=dict(tickvals=hours), hovermode="x unified", height=380,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    return fig
