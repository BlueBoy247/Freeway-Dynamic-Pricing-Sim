"""共用的 Plotly 視覺化樣式：已驗證色盲安全的類別色票、單色階、雙極色階與圖表外框。

規則（所有模組與 app.py 共用）：
- 類別色依固定順序指派，不循環；超過 8 類合併為「其他」
- 數量用單色（藍）由淺到深；有意義的中點（如車速 60 km/h）才用雙極色階（紅—灰—藍）
- 只用一個 y 軸；格線淡、文字用中性墨色，不用系列色
"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio

# 類別色（固定順序，淺色模式）
SERIES: list[str] = ["#257de0", "#f47230", "#00b894", "#f2a600",
                     "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY = "#9c9c9c"   # 「其他」或基準線
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"

# 單色階（藍，淺 → 深）
SEQ_BLUE: list[str] = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
# 雙極色階：紅（低）— 灰 — 藍（高）；藍端只到中淺色，讓「正常」退到背景、壅塞（紅）跳出來
DIVERGING_RED_BLUE: list[list[float | str]] = [
    [0.0, "#a82a2b"], [0.25, "#ec4647"], [0.5, "#efefef"], [0.75, "#b6d5f8"], [1.0, "#6aabf1"],
]

FONT = 'system-ui, -apple-system, "Segoe UI", "Microsoft JhengHei", "Noto Sans TC", sans-serif'

pio.templates["freeway"] = go.layout.Template(layout=go.Layout(
    font=dict(family=FONT, color=INK, size=13),
    paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
    colorway=SERIES,
    title=dict(font=dict(size=16, color=INK), x=0, xanchor="left"),
    xaxis=dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=INK_2),
               title=dict(font=dict(color=INK_2))),
    yaxis=dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=INK_2),
               title=dict(font=dict(color=INK_2))),
    legend=dict(font=dict(color=INK_2), orientation="h", yanchor="bottom", y=1.02, x=0),
    hoverlabel=dict(bgcolor=SURFACE, font=dict(family=FONT, color=INK), bordercolor=AXIS),
    margin=dict(l=60, r=20, t=70, b=50),
    bargap=0.25,
))
pio.templates.default = "freeway"

# 共用的中文標籤
PERIOD_ZH: dict[str, str] = {
    "am_peak": "平日早尖峰", "pm_peak": "平日晚尖峰", "offpeak": "平日離峰",
    "weekend": "一般假日", "holiday": "連續假期",
}
DIRECTION_ZH: dict[str, str] = {"N": "北上", "S": "南下"}
SEGMENT_ZH: dict[str, str] = {
    "short": "短程（<20 km）", "medium": "中程（20–50 km）",
    "long": "長途（>50 km）", "freight": "重型貨運",
}
SEGMENT_ORDER: list[str] = ["short", "medium", "long", "freight"]

PROFILE_ZH = {"commute_bimodal": "早晚雙峰（通勤型）", "am_peak": "早峰單峰型",
              "pm_peak": "晚峰單峰型", "flat": "平坦型"}

FEATURE_GROUP_ZH = {"recent": "近期車流（滯後／滾動）", "time": "時段與日曆", "weather": "天候",
                    "incident": "事故與施工", "upstream": "上游門架", "gantry": "門架別"}


def save_fig(fig: go.Figure, path: Path) -> None:
    """輸出互動式 HTML（plotly.js 由 CDN 載入，檔案較小）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(path, include_plotlyjs="cdn", config={"displaylogo": False})
