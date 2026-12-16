"""國道都會通勤瓶頸治理與動態收費策略模擬：Streamlit 互動式儀表板。

只讀取 data/processed/ 的產物（重運算皆在 src/01–07 完成）；政策實驗室即時呼叫模組 07 的 simulate()。
每一頁開頭標示對應的研究問題，每張圖附「如何解讀」說明，最後一頁列出資料來源與參考文獻連結。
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
from common import DATA_PROCESSED, did_events, import_module_file, load_config  # noqa: E402
from viz import DIRECTION_ZH, PERIOD_ZH, SEGMENT_ZH  # noqa: E402

st.set_page_config(page_title="國道動態收費模擬", page_icon="🛣️", layout="wide")
CFG = load_config()
PLOTLY_CFG = {"displaylogo": False}
SLOW = CFG["diagnosis"]["slow_speed_kmh"]

RQ = {
    1: "瓶頸發生在哪些路段與時段？嚴重程度為何？尖峰瓶頸車流中，短程（< 20 km）旅次占多少？",
    2: "用路人可分為哪些旅次型態？各族群「造成的瓶頸壅塞」與「享有的 20km 補貼」是否相稱？",
    3: "瓶頸車流與車速能否準確做短期預測？時段、天候、事故的相對影響為何？",
    4: "取消 20km 優惠（調價）時，旅次量如何反應？價格彈性的實證區間為何？",
    5: "不同費率方案下，效率（降載、車速、減碳）與公平（受困通勤族的負擔）之間如何取捨？",
}


# ---------------------------------------------------------------------------
# 讀取資料（快取）
# ---------------------------------------------------------------------------
def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def read_parquet(name: str) -> pd.DataFrame | None:
    """讀取產物；快取以檔案修改時間為鍵，重新產生產物後不必重啟儀表板。"""
    path = DATA_PROCESSED / f"{name}.parquet"
    return _read_parquet(path, _mtime(path))


@st.cache_data
def _read_parquet(path: Path, mtime: float) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def read_json(name: str) -> dict[str, Any] | None:
    path = DATA_PROCESSED / f"{name}.json"
    return _read_json(path, _mtime(path))


@st.cache_data
def _read_json(path: Path, mtime: float) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_resource
def sim_module() -> Any:
    m = import_module_file("07_pricing_sim.py")
    return m, m.load_sim_data()


@st.cache_data(max_entries=64, show_spinner="模擬中…")
def run_sim(params_items: tuple) -> dict[str, Any]:
    m, sd = sim_module()
    r = m.simulate(m.PolicyParams(**dict(params_items)), sd)
    return {k: r[k] for k in ("summary", "by_segment", "ccb_od", "gantry_bins", "queues")}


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


def rq_banner(*nums: int) -> None:
    """頁首：本頁回答的研究問題。"""
    st.info("\n\n".join(f"**研究問題 {n}（RQ{n}）**：{RQ[n]}" for n in nums))


# ---------------------------------------------------------------------------
# 名詞解釋：集中管理，研究總覽列出全部，各頁另列「本頁名詞」
# ---------------------------------------------------------------------------
_SH = CFG["time_windows"]["shoulder_minutes"]
GLOSSARY: dict[str, tuple[str, str]] = {  # 名詞 → （分類, 說明）
    # ── 基本名詞 ──
    "門架代碼": ("基本名詞", "ETC 收費門架的編號，例如 `01F0956N` = 國道 **01** 號、**F**（主線）、**095.6** 公里、**N** 北上（S 為南下）。"
             "門架代表「它到下一個門架」的這段路"),
    "研究廊道": ("基本名詞", "國道 1 號湖口—新竹系統（75.0K–98.0K），南北向各 5 個門架"),
    "尖峰／離峰": ("基本名詞", "尖峰 = 平日早上 06:30–09:30、傍晚 16:30–19:30（可在 RQ5 調整）；其餘時段與假日為離峰"),
    "肩峰": ("基本名詞", f"交通上指**緊鄰尖峰前後的時段**（英文 shoulder period，像肩膀在頭的兩側）。本研究定義為每個尖峰開始前、"
           f"結束後各 {_SH} 分鐘，例如早尖峰 06:30–09:30 的肩峰是 05:30–06:30 與 09:30–10:30。"
           "「轉移至肩峰」= 用路人為了避開尖峰費率，改成提早或延後出發，但仍走國道"),
    "壅塞": ("基本名詞", f"5 分鐘平均車速低於 {SLOW} km/h"),
    "短程／中程／長途": ("基本名詞", "整趟國道旅程長度 < 20 km／20–50 km／≥ 50 km；20 km 以內的旅次在現行政策下完全免費"),
    "OD（起訖對）": ("基本名詞", "一趟旅程的上國道交流道（Origin）與下國道交流道（Destination）"),
    "PCU（小客車當量）": ("基本名詞", "把不同車種換算成小客車的數量：小客車、小貨車 = 1，大客車、大貨車 = 2，聯結車 = 3"),
    "車·時／PCU·時": ("基本名詞", "延滯的單位：1 輛車多花 1 小時 = 1 車·時；1,000 車·時 ≈ 每天 1 萬輛車各多花 6 分鐘。"
                   "PCU·時是先把大車換算成小客車再計算"),
    "車公里": ("基本名詞", "車輛數 × 行駛距離；1 輛車走 10 公里 = 10 車公里，用來衡量「占用道路的量」"),
    "百分位數": ("基本名詞", "把資料由小到大排列後的位置：第 95 百分位 = 有 95% 的資料小於這個值；第 50 百分位就是中位數"),
    "M03A／M05A／M06A": ("基本名詞", "高速公路局交通資料庫的資料集代碼：門架車流量（每 5 分鐘）、路段車速（每 5 分鐘）、"
                       "單車旅次軌跡（每一趟車經過哪些門架、什麼時間）"),
    # ── 交通工程 ──
    "自由流車速": ("交通工程", "路上車很少、駕駛可以照自己想開的速度行駛時的車速，代表「完全不塞」的基準。"
              "BPR 模型取該門架車流量很低（v/c < 0.4）時段的車速中位數；排隊模型取平日 06–21 時車速的第 85 百分位"
              "（85% 的時段車速低於此值）"),
    "容量（c）與 v/c": ("交通工程", "容量 = 一段道路每小時最多能通過的車輛數，本研究取各門架流量的第 95 百分位。"
                    "v/c = 流量 ÷ 容量，0.5 代表用掉一半容量，接近 1 代表快滿了"),
    "BPR 模型": ("交通工程", "美國公路局（Bureau of Public Roads）1964 年提出的經驗公式：旅行時間 = 自由流旅行時間 × [1 + α(v/c)^β]。"
               "意思是「車越多、開得越慢」，而且車接近容量時會急遽變慢（β 越大越陡）。是交通規劃最常用的速度–流量函數"),
    "容量下降": ("交通工程", "瓶頸一旦開始排隊，車輛走走停停、起步較慢，實際通過量反而比暢通時的最高流量低。本研究最嚴重瓶頸暢通時最高約 4,000 PCU/時，排隊時只剩約 3,360 PCU/時（低約 15%）"),
    "疏解率": ("交通工程", "瓶頸正在排隊時，每小時實際「放行」通過瓶頸的車輛數"),
    "點排隊模型": ("交通工程", "把瓶頸想成一個收費亭：到達的車多於能放行的車，多出來的就排隊等候；"
              "到達量 < 放行量時排隊才會消化。用來計算「排隊有多長、每輛車要等多久」"),
    "累積曲線": ("交通工程", "把「到某個時間為止，總共到達幾輛車」和「總共通過幾輛車」各畫成一條線（Newell 方法）；"
             "兩線的垂直距離 = 正在排隊的車數，水平距離 = 每輛車等了多久"),
    "延滯": ("交通工程", "實際旅行時間 − 自由流旅行時間，也就是「因為塞車多花的時間」"),
    # ── 資料探勘與機器學習 ──
    "K-Prototypes": ("資料探勘與機器學習", "一種分群演算法，可同時處理數值（例如旅次長度、出發時刻）與類別（例如車種、平日／假日）資料，"
                     "把相似的旅次分在同一群。是 K-Means 的延伸"),
    "K-Means": ("資料探勘與機器學習", "最常見的分群演算法：先指定要分 k 群，反覆把每筆資料分到最近的群中心、再更新群中心，直到穩定"),
    "Gower 距離": ("資料探勘與機器學習", "衡量兩筆「混合數值與類別欄位」資料有多不像的距離，0 = 完全一樣、1 = 完全不同"),
    "Silhouette 係數": ("資料探勘與機器學習", "評估分群好壞的指標，介於 −1 到 1：越接近 1 代表群內很像、群間很分開；"
                        "接近 0 代表各群有重疊；用來挑選群數 k"),
    "ARI（調整蘭德指數）": ("資料探勘與機器學習", "比較兩種分群結果有多一致：1 = 完全相同，0 = 和隨機亂分差不多"),
    "LightGBM": ("資料探勘與機器學習", "微軟於 2017 年發表的機器學習模型（梯度提升決策樹）。它由數百棵小型決策樹組成，"
                 "每棵樹都在修正前面所有樹的預測誤差，最後把所有樹的結果加總；擅長處理表格資料，訓練快、準確度高"),
    "決策樹": ("資料探勘與機器學習", "用一連串「是／否」問題做預測的模型，例如「現在車速 < 60？」→「是尖峰？」→ 預測值。"
            "LightGBM 把很多棵決策樹組合起來"),
    "基準模型（baseline）": ("資料探勘與機器學習", "簡單、不用訓練的預測方法，用來檢驗複雜模型是否真的比較好。本研究用三種：Naive（直接用「現在的值」當未來的值）、"
                         "季節性 naive（用「上週同一時刻」的值）、歷史同時段平均（訓練期間同日型、同時刻的平均）"),
    "預測時距": ("資料探勘與機器學習", "提前多久預測。t+15 分鐘 = 在現在（t）這個時刻，用現在以前的資料預測 15 分鐘後的值"),
    "時間切分": ("資料探勘與機器學習", "依時間先後把資料分成訓練、驗證、測試三段（不打亂順序），模型只能從過去學、在「未來」檢驗，"
             "避免偷看答案"),
    "RMSE（均方根誤差）": ("資料探勘與機器學習", "把每次預測誤差平方、取平均、再開根號；單位和預測目標相同（例如 km/h），越小越好。"
                       "因為先平方，**大誤差的懲罰比較重**"),
    "MAE（平均絕對誤差）": ("資料探勘與機器學習", "每次預測誤差取絕對值後的平均，「平均差多少」，單位和預測目標相同，越小越好；"
                        "例如車速 MAE = 5 代表平均差 5 km/h"),
    "sMAPE（對稱平均百分比誤差）": ("資料探勘與機器學習", "誤差 ÷ 實際值與預測值的平均，再取平均，以百分比表示（0–200%）；"
                                "可跨不同單位比較，但在數值很小時（例如深夜流量）容易偏大"),
    "R²（決定係數）": ("資料探勘與機器學習", "模型能解釋多少資料的變動：1 = 完全解釋；0 = 和「每次都猜平均值」一樣；"
                     "負值 = 比猜平均值還差"),
    "SHAP": ("資料探勘與機器學習", "解釋機器學習模型的方法（源自賽局理論的 Shapley 值）。把一次預測「比平均預測高或低多少」，"
             "公平地分配給每個特徵。例如平均預測車速 80，這次預測 50：近期車速 −25、尖峰時段 −6、下雨 +1，合計 −30。"
             "SHAP 值的正負代表方向、絕對值代表影響大小；描述的是**模型中的關聯，不是因果**"),
    "Gain（增益）": ("資料探勘與機器學習", "LightGBM 內建的特徵重要度：某特徵在所有決策樹中被拿來分岔時，總共降低多少預測誤差"),
    # ── 統計與經濟 ──
    "一般化成本": ("統計與經濟", "用路人感受到的總成本 = 通行費 + 油錢 + 時間成本（旅行時間 × 時間價值）"),
    "時間價值": ("統計與經濟", f"用路人願意為節省 1 小時付多少錢；本研究小客車 {CFG['generalized_cost']['value_of_time_ntd_per_hr']['small']} 元/車·時"
             "（平均時薪 × 60% × 平均乘載 1.7 人）"),
    "價格彈性": ("統計與經濟", "成本上升 1% 時旅次量變化的百分比；−0.4 代表成本漲 10%、旅次少 4%。絕對值越大代表越「敏感」"),
    "固定彈性需求模型": ("統計與經濟", "新旅次量 = 原旅次量 × (新成本 ÷ 原成本)^彈性；假設不論漲多少，彈性都相同"),
    "DID（差異中的差異）": ("統計與經濟", "比較「受政策影響的組」與「沒受影響的組」在政策前後的變化差異，扣除兩組共同的變化（例如季節、景氣），"
                       "留下政策本身的效果"),
    "95% 信賴區間（CI）": ("統計與經濟", "估計值的不確定範圍；若重複抽樣很多次，約 95% 的區間會包含真實值"),
    "p 值": ("統計與經濟", "假設「其實沒有效果」時，觀察到這麼極端結果的機率；< 0.05 通常視為顯著（不太可能只是巧合）"),
    "隨機化推論": ("統計與經濟", "把沒有發生政策的日子當成「假事件」重複估計很多次，得到「沒有效果時估計值會落在哪裡」的分布，"
              "再看真實事件是否落在分布外。事件很少時比一般 p 值可靠"),
    "劑量反應": ("統計與經濟", "「劑量」越大（價格變動越多）、「反應」是否越大（旅次變化越多）；兩者呈一致關係是因果的佐證之一"),
    "誘發需求": ("統計與經濟", "因為變便宜或變順暢而**新產生**的旅次（原本不會上國道的車）"),
    "受益–貢獻比": ("統計與經濟", "某族群享有的 20 km 補貼占比 ÷ 它造成的尖峰瓶頸車公里占比；> 1 代表受益多於造成的壅塞"),
    "替代可及性": ("統計與經濟", "0–1 的指數，衡量起訖交流道附近是否有同時連接兩端的客運或鐵路；越接近 1 越容易改搭大眾運輸"),
    "受困通勤族負擔（CCB）": ("統計與經濟", "通勤型 OD 的尖峰旅次多付的通行費 × (1 − 替代可及性)；衡量「必須通勤、又沒替代運具」的人多付多少"),
    "敏感度分析": ("統計與經濟", "把不確定的參數調高、調低，看結論會不會改變；結論不變代表穩健"),
}
GLOSSARY_GROUPS = ["基本名詞", "交通工程", "資料探勘與機器學習", "統計與經濟"]


def glossary_table(names: list[str]) -> str:
    rows = "\n".join(f"| **{n}** | {GLOSSARY[n][1]} |" for n in names)
    return "| 名詞 | 意思 |\n|---|---|\n" + rows


def terms(*names: str) -> None:
    """頁首：本頁用到的名詞解釋（預設收合）。"""
    with st.expander("📘 本頁名詞解釋"):
        st.markdown(glossary_table(list(names)))
        st.caption("完整名詞表見「研究總覽」頁。")


def guide(md: str, title: str = "如何解讀這張圖") -> None:
    """圖表下方的解讀說明（預設收合，報告時可展開）。"""
    with st.expander(f"📖 {title}"):
        st.markdown(md)


def chart(fig: Any) -> None:
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CFG)


# ---------------------------------------------------------------------------
# 頁面 0：研究總覽
# ---------------------------------------------------------------------------
def page_overview() -> None:
    st.title(CFG["project"]["name"])
    st.markdown(f"""
**研究廊道**：國道 1 號湖口—新竹系統（75.0K–98.0K）　**研究期間**：{CFG['study_period']['start']} 至 {CFG['study_period']['end']}
（彈性實證另擴充至 2025-03 起的價格事件）

**背景**：國道計程收費自 2013 年起提供「每車每日 20 公里免費」。這項優惠對所有用路人一視同仁，但在新竹科學園區周邊的
通勤瓶頸，大量短程通勤旅次在尖峰時段免費使用國道，可能加劇壅塞。本研究結合**交通資料探勘**（ETC 門架旅次軌跡、
車速、天候、事故）與**公共政策的分配正義觀點**，回答「誰造成壅塞、誰享有補貼」，並建置可互動的「以價制量」政策模擬器。
""")
    st.subheader("研究問題與主要發現")
    st.dataframe(pd.DataFrame(overview_findings()), hide_index=True, width="stretch",
                 column_config={"研究問題": st.column_config.TextColumn(width="large"),
                                "主要發現": st.column_config.TextColumn(width="large")})
    st.subheader("怎麼使用這個儀表板")
    st.markdown("""
- 左側選單依研究問題排列；每一頁開頭的藍色框標示該頁回答的研究問題。
- 每張圖下方都有 **📖 如何解讀這張圖**，點開可看到座標、顏色的意義與重點。
- 圖表可以縮放、滑鼠移到資料點上會顯示數值；圖例可以點選隱藏或顯示某個系列。
- **RQ5 政策實驗室**的左側欄可以拉動費率參數，所有數字會即時重算。
- 最後一頁 **資料來源與參考文獻** 附有每個資料集與參數出處的連結；**研究方法與限制** 頁列出所有模型參數的依據與假設。
""")
    st.subheader("📘 名詞解釋")
    st.caption("第一次看可以先讀這裡；各頁開頭的「本頁名詞解釋」也會列出該頁用到的名詞。")
    for tab, grp in zip(st.tabs(GLOSSARY_GROUPS), GLOSSARY_GROUPS):
        with tab:
            st.markdown(glossary_table([n for n, (g, _) in GLOSSARY.items() if g == grp]))


def overview_findings() -> list[dict[str, str]]:
    """由各模組的輸出組出「研究問題 × 主要發現」表（缺少產物時顯示提示）。"""
    rows = []
    rank = read_parquet("bottleneck_ranking")
    summ = read_json("diagnosis_summary") or {}
    if rank is not None:
        w = rank[rank.is_corridor].iloc[0]
        short = summ.get("peak_short_trip_share_by_gantry", {})
        rows.append({"研究問題": f"RQ1 {RQ[1]}", "主要發現":
                     f"廊道最嚴重瓶頸為 {w.section}（{w.gantry_id}），平日尖峰 {w.slow_share_peak:.0%} 的時段車速低於 "
                     f"{SLOW} km/h，在國 1 全線排第 {int(w['rank'])} 名。壅塞是新竹交流道一帶匯入造成的局部排隊，"
                     f"下午排隊形成期間到達量只比瓶頸的疏解能力多約 1.6%。該瓶頸尖峰車流中短程（< 20 km）旅次占 "
                     f"{short.get(w.gantry_id, float('nan')):.0%}（廊道各門架介於 {min(short.values()):.0%}–{max(short.values()):.0%}）。"
                     if short else ""})
    burden = read_parquet("group_burden")
    if burden is not None:
        b = burden[burden.group_type == "cluster_id"]
        rule = burden[burden.group_type == "rule_segment"].set_index("label").benefit_contribution_ratio
        loc = b[b.label.str.contains("局部")].benefit_contribution_ratio
        far = b[b.label.str.contains("跨廊道")].benefit_contribution_ratio
        r_short = rule[rule.index.str.startswith("短程")]
        rows.append({"研究問題": f"RQ2 {RQ[2]}", "主要發現":
                     f"K-Prototypes 分出 {len(b)} 群：只在廊道內短距離進出的「局部」族群，受益–貢獻比為 "
                     f"{loc.min():.2f}–{loc.max():.2f}（享有的補貼多於造成的瓶頸壅塞）；長途跨廊道族群為 "
                     f"{far.min():.2f}–{far.max():.2f}。但若只依旅次長度切分，短程（< 20 km）旅次的比值為 "
                     f"{r_short.iloc[0]:.2f}：短程旅次每趟能扣抵的金額本來就少，差別在於「是否通過瓶頸」，而不只是長短。"
                     if len(loc) and len(far) and len(r_short) else ""})
    met = read_json("forecast_metrics")
    if met:
        vs = pd.DataFrame(met["vs_baseline"])
        a = vs[(vs.subset == "all") & (vs.horizon_min == 15)].set_index("target").improvement
        rows.append({"研究問題": f"RQ3 {RQ[3]}", "主要發現":
                     f"LightGBM 在 15 分鐘後的流量、車速預測上，RMSE 比最佳基準模型低 {a.get('pcu', 0):.0%}、"
                     f"{a.get('speed_median', 0):.0%}；預測主要依賴近期車流，降雨與施工發生時對應較低的流量與車速。"})
    est = read_json("elasticity_estimates")
    if est and "pooled" in est:
        dw = est["pooled"].get("discount_weekend_weighted", {})
        hol = est["pooled"].get("holiday_weighted", {})
        rows.append({"研究問題": f"RQ4 {RQ[4]}", "主要發現":
                     f"整合 {len(est['events'])} 個價格事件（旅次加權）。清明前週末（非連假、組成變化最小）的彈性 {dw.get('beta', float('nan')):.2f}"
                     f"（隨機化 p = {dw.get('ri_pvalue', float('nan')):.3f}），連假 {hol.get('beta', float('nan')):.2f}"
                     f"（p = {hol.get('ri_pvalue', float('nan')):.3f}）。"
                     + (f"|β| 隨旅次組成變化程度遞增，連假估計只能作為上界；彈性幅度約在 0 至 "
                        f"{est['recommended']['upper_bound_abs']:.1f} 之間，模擬器採用的文獻彈性落在其內。05:00 收費斷點未見明顯的提前出發。"
                        if est["recommended"].get("upper_bound_abs") else "無法排除旅次組成的影響，模擬器維持文獻彈性。")})
    sc = read_parquet("scenarios")
    if sc is not None:
        s = sc.set_index("scenario")
        r1, r2 = s.loc["取消免費里程"], s.loc["尖峰 1.5 倍"]
        rows.append({"研究問題": f"RQ5 {RQ[5]}", "主要發現":
                     f"取消免費里程：尖峰旅次 {r1.peak_trip_change:+.1%}、尖峰延滯節省 {r1.peak_delay_saving_veh_hr:,.0f} 車·時／平日"
                     + (f"（瓶頸用 BPR 則為 {r1.peak_delay_saving_veh_hr_bpr:,.0f}；排隊模型顯示瓶頸到達量只比疏解能力多約 1.6%，"
                        "小幅減量即可大幅縮短排隊）" if "peak_delay_saving_veh_hr_bpr" in s.columns else "") + "；"
                     f"只把尖峰費率提高 1.5 倍：尖峰旅次僅 {r2.peak_trip_change:+.1%}，因為 20 km 內仍免費。"})
    return rows


# ---------------------------------------------------------------------------
# 頁面 1：瓶頸診斷（RQ1）
# ---------------------------------------------------------------------------
def page_bottleneck() -> None:
    st.title("RQ1　瓶頸診斷")
    rq_banner(1)
    terms("門架代碼", "壅塞", "尖峰／離峰", "短程／中程／長途", "PCU（小客車當量）", "百分位數", "自由流車速", "容量（c）與 v/c",
          "BPR 模型", "R²（決定係數）", "容量下降", "疏解率", "點排隊模型", "累積曲線", "延滯", "車·時／PCU·時")
    if missing("speed_heatmap", "bottleneck_ranking", "peak_composition", "sankey_flows", "speed_flow_params"):
        return
    summ = read_json("diagnosis_summary") or {}
    rank = read_parquet("bottleneck_ranking")
    worst = rank[rank.is_corridor].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("廊道最嚴重瓶頸", worst.gantry_id, help=worst.section)
    c2.metric("該門架平日尖峰壅塞時段占比", f"{worst.slow_share_peak:.0%}",
              help=f"車速 < {SLOW} km/h 的 5 分鐘時段占比")
    c3.metric("在國道 1 號全線排名", f"第 {int(worst['rank'])} 名 / {len(rank)}")
    if int(worst["rank"]) > 1:
        st.caption(f"國 1 全線有 {int(worst['rank']) - 1} 個門架的尖峰壅塞比研究廊道更嚴重（多在臺北—桃園都會區）。"
                   "本研究選擇新竹廊道，是因為它是典型的「短程通勤 ＋ 長途過境」混合瓶頸。")

    st.subheader("全線車速時空熱力圖")
    col1, col2 = st.columns([1, 3])
    direction = col1.radio("方向", ["N", "S"], format_func=DIRECTION_ZH.get, horizontal=True)
    day_types = col2.multiselect("日型", ["weekday", "weekend", "holiday"], default=["weekday", "weekend"],
                                 format_func=figures.DAY_TYPE_ZH.get)
    kms = [g["km"] for d in CFG["gantries"].values() for g in d]
    if day_types:
        chart(figures.speed_heatmap(read_parquet("speed_heatmap"), direction, tuple(day_types), SLOW,
                                    (min(kms), max(kms))))
    guide(f"""
- **橫軸**是一天中的時段，**縱軸**是國道 1 號的里程（上方為北、臺北端），每一格是研究期間該時段、該門架的平均車速。
- **顏色**：紅色代表車速低於 {SLOW} km/h（壅塞），藍色代表暢通，白色約在 {SLOW} km/h 的臨界值。
- **兩條虛線之間**是研究廊道（湖口—新竹系統）。
- **看法**：紅色色塊就是「瓶頸在哪裡、何時發生」。北上車流由下往上行駛，紅色往下方延伸代表車陣向上游回堵；
  南下則相反。切換「平日／一般假日」可以看出通勤瓶頸只在平日出現。
""")

    st.subheader("瓶頸排名")
    top = st.slider("顯示前幾名", 10, 40, 15)
    chart(figures.bottleneck_rank_bar(rank, top))
    guide(f"""
- 每一條代表一個國 1 主線門架，長度是**平日尖峰時段中，5 分鐘平均車速低於 {SLOW} km/h 的時段比例**。
  例如 50% 代表尖峰時段有一半的時間在塞車。
- **藍色**為研究廊道內的門架，灰色為其他路段；滑鼠移到長條上可看早、晚尖峰各自的比例與平均車速。
- **看法**：用同一把尺比較全線，確認研究廊道的嚴重程度與排名，而不是只看單一路段。
""")

    st.subheader("尖峰車流組成")
    comp = read_parquet("peak_composition")
    per = st.radio("時段", ["am_peak", "pm_peak", "offpeak", "weekend"], format_func=PERIOD_ZH.get, horizontal=True)
    chart(figures.composition_bar(comp, per))
    short = summ.get("peak_short_trip_share_by_gantry", {})
    guide(f"""
- 每一列是一個廊道門架，整條代表**該時段通過這個門架的所有旅次**，依旅次總長度分成短程（< 20 km）、中程（20–50 km）、
  長途（≥ 50 km）與重型貨運四類。
- 旅次長度來自 ETC 旅次軌跡（M06A），是整趟國道旅程的長度，不只是廊道內的距離。
- **看法**：短程旅次在 20 km 內完全免費，是「每日 20 km 免費」最直接的受益者。短程比例越高的門架，
  調整免費里程對它的影響越大。
- 平日尖峰短程占比：{"、".join(f"{g} {v:.0%}" for g, v in sorted(short.items(), key=lambda x: -x[1]))}
""")

    flows = read_parquet("sankey_flows")
    st.subheader("車流從哪裡來、往哪裡去")
    g_all = read_parquet("gantries").query("is_corridor").sort_values(["direction", "corridor_order"])
    d0 = flows[flows.is_default].iloc[0] if "is_default" in flows and flows.is_default.any() else flows.iloc[0]
    worst_tag = "（最嚴重瓶頸）"
    wr = rank.set_index("gantry_id").loc[d0.gantry_id]
    gids = [x for x in g_all.gantry_id if x in set(flows.gantry_id)]
    pers = [x for x in ["am_peak", "pm_peak", "offpeak", "weekend", "holiday"] if x in set(flows.period)]
    c1, c2 = st.columns([3, 2])
    gid = c1.selectbox("門架", gids, index=gids.index(d0.gantry_id), key="sankey_gid",
                       format_func=lambda x: corridor_label(x) + (worst_tag if x == d0.gantry_id else ""))
    per = c2.selectbox("時段", pers, index=pers.index(d0.period), key="sankey_per",
                       format_func=lambda x: PERIOD_ZH[x] + ("（此門架較塞的尖峰）" if x == d0.period else ""))
    f = flows[(flows.gantry_id == gid) & (flows.period == per)]
    total = f[f.source.str.endswith("（入）")].value.sum()
    chart(figures.sankey(f, f"{corridor_label(gid)}　{PERIOD_ZH[per]}：每日平均約 {total:,.0f} 趟"))
    guide(f"""
- 左側是**入口交流道**（上國道的地方），中間是所選的門架，右側是**出口交流道**（下國道的地方）；
  帶子的寬度代表**每日平均旅次數**（研究期間的累計旅次 ÷ 該日型的天數：平日 61 天、一般假日 20 天、連續假期 10 天）。
  滑鼠移到帶子上可看數值。
- 每個門架、時段只列出旅次最多的 8 個入口與 8 個出口，其餘合併為「其他入口／其他出口」。
- 時段依車輛**通過這個門架的時刻**判斷，與上方「尖峰車流組成」一致。
- **預設畫面**是廊道最嚴重的瓶頸 {d0.gantry_id}（{corridor_label(d0.gantry_id).split("（")[0]}）在它比較塞的{PERIOD_ZH[d0.period]}
  （平日晚尖峰有 {wr.slow_share_pm:.0%} 的時間車速低於 {SLOW} km/h，早尖峰為 {wr.slow_share_am:.0%}）。
- **看法**：如果大量車流從瓶頸附近的交流道上、又很快下去，代表瓶頸主要由短程進出的車流造成；
  如果來自遠方（例如臺中、苗栗以南，或往桃園、臺北以北），則多為長途過境。這決定了「調整短程優惠」能紓解多少瓶頸。
  可以切換時段，比較尖峰與離峰、平日與假日的來源差異。
""")

    st.subheader("速度–流量（BPR）模型")
    params = read_json("speed_flow_params")
    pts = read_parquet("speed_flow_points")
    g = read_parquet("gantries").query("is_corridor").sort_values(["direction", "corridor_order"])
    chart(figures.bpr_fit_plot(pts, params, g.gantry_id.tolist(),
                               {r.gantry_id: f"{r.gantry_id}（{DIRECTION_ZH[r.direction]}）" for r in g.itertuples()}))
    tbl = pd.DataFrame(params).T[["free_speed_kmh", "capacity_pcu_hr", "alpha", "beta", "r2", "r2_obs", "n_obs"]]
    tbl.columns = ["自由流車速", "容量 c（PCU/時）", "α", "β", "R²（分組中位數）", "R²（個別觀測）", "觀測數"]
    st.dataframe(tbl, width="stretch")
    guide("""
- **橫軸 v/c** 是流量除以容量（容量取該門架流量的第 95 百分位），**縱軸 t/t0** 是旅行時間相對於自由流的倍數
  （1 = 完全不塞，2 = 要花兩倍時間）。藍點是每 15 分鐘的觀測，橘線是擬合的 BPR 曲線：t/t0 = 1 + α(v/c)^β。
- **為什麼要這條線**：政策實驗室需要回答「車流減少 X%，車速會快多少」，BPR 曲線就是把流量變化換算成車速變化的工具。
- **為什麼分組擬合**：壅塞時流量反而下降（車子塞住過不去），同一個 v/c 會同時出現暢通與壅塞兩種狀態。
  因此先把 v/c 分組、取每組的中位數再擬合，描述「某個流量下的典型旅行時間」。
- **兩種 R²**：「分組」R² 衡量曲線是否抓到各流量下的典型值（多在 0.8 以上）；「觀測」R² 衡量能否解釋每一個 15 分鐘時段，
  數值接近 0 甚至略為負值，代表**單看流量無法判斷某個時段是否正在塞車**（同樣的流量可能暢通，也可能是塞車中的低速通過）。
  這正是 BPR 的限制（L4），也是下一節改用排隊模型的原因。
- 最嚴重瓶頸 01F0956N 在壅塞時通過量明顯下降（容量下降），點會集中在 v/c 不高、t/t0 卻很高的位置，這是 BPR 的已知限制。
  因此下一節改用**點排隊模型**描述這個瓶頸。
""")
    queue_section()


def queue_section() -> None:
    """RQ1：瓶頸的點排隊模型（突破限制 L4）。"""
    qp, qi, qv = read_json("queue_params"), read_parquet("queue_inputs"), read_parquet("queue_validation")
    if qp is None or qi is None or qv is None:
        return
    name, p = next(iter(qp.items()))
    st.subheader(f"瓶頸點排隊模型：{name}")
    st.markdown(f"""
BPR 只用流量解釋車速，但 {p["head_gantry"]} 的壅塞是**排隊**：上游到達的車多於瓶頸能疏解的車，多出來的車就在
{"、".join(s["gantry_id"] for s in p["sections"])} 路段排隊。排隊模型直接描述這個過程，因此可以回答
「到達量減少一點點，排隊會縮短多少」。
""")
    c = st.columns(4)
    c[0].metric("壅塞時疏解率（中位數）", f"{p['discharge_pcu_hr_median']:,.0f} PCU/時",
                help="有排隊時通過瓶頸門架的流量；低於暢通時的高流量，即「容量下降」")
    c[1].metric("每平日排隊延滯", f"{p['mean_daily_delay_pcu_hr']:,.0f} PCU·時")
    c[2].metric("每日最長排隊（中位數）", f"{p['max_queue_pcu_p50_daily']:,.0f} PCU")
    c[3].metric("延滯驗證：相關係數", f"{p['validation']['corr']:.3f}",
                help=f"平均絕對誤差 {p['validation']['mae_min']:.2f} 分鐘（{p['validation']['n_bins']:,} 個平日 15 分鐘時段）")
    c1, c2 = st.columns(2)
    with c1:
        chart(figures.queue_validation_fig(qv))
    with c2:
        mx = qi.groupby("date").Q.max()
        dates = sorted(mx.index)
        default = mx.sub(mx.median()).abs().idxmin()
        day = st.selectbox("日期（預設為排隊長度居中的平日）", dates, index=dates.index(default),
                           format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m-%d（%a）"))
        chart(figures.cumulative_curve_fig(qi[qi.date == day], pd.Timestamp(day).strftime("%Y-%m-%d")))
    guide(f"""
**模型**（Newell 累積曲線／點排隊）：
1. **每車延滯** w(t)：把排隊路段各段的「實際旅行時間 − 自由流旅行時間」加總，車速來自 M05A 路段車速，
   自由流車速取平日 06–21 時的第 85 百分位。
2. **排隊車輛數** Q(t) = 疏解率 × w(t)：在點排隊中，最後一輛車要等「前面排隊的車輛數 ÷ 疏解率」的時間。
3. **到達量** λ(t) = 疏解量 + 排隊的增加量：由觀測的疏解量與排隊變化，反推上游原本「想通過」的車流。

**左圖（驗證）**：藍線是 ETC 旅次軌跡（M06A）中小客車從 {p["validation_od"][0]}
到 {p["validation_od"][1]} 的實際旅行時間，扣除自由流旅行時間後的延滯；橘色虛線是用路段車速推算的延滯。兩條線幾乎重疊
（相關係數 {p['validation']['corr']:.3f}），代表模型使用的延滯與用路人實際多花的時間一致。

**右圖（累積曲線）**：藍線是自 12:00 起累積到達的車輛數，橘線是累積通過瓶頸的車輛數。因為累積量有數萬輛、排隊只有數百輛，
兩條線都先扣掉同一條「平均疏解率 × 時間」的參考線（交通工程常用的斜座標），差距才看得出來。
兩線之間的**垂直距離 = 當下排隊的車輛數**，**水平距離 = 那一輛車的排隊延滯**，灰色面積 = 全部車輛的總延滯；
曲線往上爬代表該時段流量高於平均、往下代表低於平均。
- **看法**：晚尖峰時藍線只比橘線陡一點點（到達只比疏解多約 1–2%），但持續數小時後就累積成數百輛的排隊。
  反過來說，**只要讓到達量減少幾個百分點，排隊就會大幅縮短**，這是 BPR 曲線描述不出來的非線性效果。
""", "如何解讀排隊模型")


# ---------------------------------------------------------------------------
# 頁面 2：用路人結構（RQ2）
# ---------------------------------------------------------------------------
def page_users() -> None:
    st.title("RQ2　用路人結構與分配正義")
    rq_banner(2)
    terms("短程／中程／長途", "OD（起訖對）", "車公里", "受益–貢獻比", "K-Prototypes", "K-Means", "Gower 距離",
          "Silhouette 係數", "ARI（調整蘭德指數）")
    if missing("group_burden", "cluster_summary", "od_profiles"):
        return
    burden = read_parquet("group_burden")
    summ = read_json("cluster_summary")
    st.markdown("**比較的兩把尺**：「造成的壅塞」= 該族群在平日尖峰、通過瓶頸門架的車公里占全體的比例；"
                "「享有的補貼」= 該族群因每日 20 km 免費而少付的通行費占全體的比例。"
                "兩者的比值（受益–貢獻比）> 1，代表享有的補貼多於它造成的壅塞。")
    tab1, tab2 = st.tabs(["規則分群（依旅次長度）", "K-Prototypes 資料驅動分群"])
    burden_guide = """
- 每個族群有兩條長條：**橘色**是它造成的尖峰瓶頸車公里占比，**藍色**是它享有的 20 km 補貼占比，兩者使用同一個比例尺。
- **看法**：藍色明顯比橘色長的族群，是補貼的「淨受益者」；橘色比藍色長的族群，造成的壅塞多於得到的補貼。
- 表格最後一欄「受益–貢獻比」= 補貼占比 ÷ 壅塞占比，> 1 代表受益多於貢獻。
- 注意：20 km 優惠人人都有，長途旅次每趟同樣扣抵 24 元，所以補貼總額有相當比例流向長途旅次。
"""
    with tab1:
        b = burden[burden.group_type == "rule_segment"]
        chart(figures.burden_figure(b, {}, "規則分群：造成的尖峰瓶頸壅塞 vs 享有的 20km 補貼"))
        show_burden_table(b)
        guide(burden_guide)
    with tab2:
        b = burden[burden.group_type == "cluster_id"]
        chart(figures.burden_figure(b, {}, "K-Prototypes 群集：造成的尖峰瓶頸壅塞 vs 享有的 20km 補貼"))
        show_burden_table(b)
        guide(burden_guide + """
- **為什麼還要資料驅動分群**：規則分群只看長度；K-Prototypes 同時考慮旅次長度、出發時刻、廊道使用里程（數值）
  與車種、平日／假日（類別），能找出「上午短程局部」這類結合時間與空間的族群。
- 群集名稱由群中心自動命名，括號內為該群旅次落在平日尖峰的比例。
- **為什麼兩種分群的結論不同**：依長度切分時，短程旅次的受益–貢獻比 < 1，因為短程旅次的通行費本來就不到 24 元，
  能扣抵的金額少於長途旅次。資料驅動分群的「局部」族群則是「在廊道內短距離進出、很少通過瓶頸門架」的旅次，
  它們享有補貼，卻只造成很少的瓶頸車公里，所以比值 > 1。兩者合起來的意涵是：**補貼與壅塞是否相稱，取決於旅次有沒有通過瓶頸，
  而不只是旅次長短**，這也是 RQ5 用「時段 × 路段」而非只看長度來設計費率的理由。
""")
        prof = pd.DataFrame(summ["clusters"])
        st.markdown("**群集輪廓**")
        st.dataframe(prof[["name_zh", "trips", "median_length", "peak_share", "am_share", "pm_share",
                           "weekday_share", "freight_share"]].rename(columns={
            "name_zh": "群集", "trips": "旅次數", "median_length": "旅次長度中位數（km）", "peak_share": "尖峰占比",
            "am_share": "早尖峰", "pm_share": "晚尖峰", "weekday_share": "平日占比", "freight_share": "重型貨運占比"}),
            width="stretch", hide_index=True)
        c1, c2 = st.columns(2)
        with c1:
            chart(figures.k_selection_figure(read_parquet("cluster_k_selection")))
        c2.metric("規則分群 vs K-Prototypes 的 ARI", f"{summ['ari_rule_vs_cluster']:.3f}",
                  help="調整蘭德指數：1 代表兩種分群完全一致，接近 0 代表差異很大")
        guide("""
- **左圖**：橫軸是群數 k，縱軸是 Silhouette 係數（以 Gower 距離計算，可同時處理數值與類別特徵；越高代表群內越像、群間越分開）。
  選擇規則：在 Silhouette 與最佳值相差不到 0.01 的 k 中，取成本曲線的「手肘」，避免只為了微小差距選太少群。
- **Silhouette 約 0.2** 代表各群之間有相當程度的重疊：旅次型態是連續變化的，分群是「方便比較的簡化」，
  不是界線分明的不同人群。縱軸只顯示 0.19–0.21 的範圍，各 k 之間的差距其實很小。
- **右側 ARI**（調整蘭德指數）比較資料驅動分群與「依長度切分」的規則分群；數值偏低代表資料中的旅次型態不只由長度決定，
  時間與空間使用方式也很重要。
""", "如何解讀群數選擇與 ARI")

    st.subheader("OD 時間樣態")
    od = read_parquet("od_profiles")
    chart(figures.profile_figure(od))
    n_comm = od[od.pair_shape_label == "commute_bimodal"] if "pair_shape_label" in od else od.iloc[:0]
    guide(f"""
- 每一條線代表一類起訖對（OD）在平日 24 小時的旅次分布（各小時占全天的比例），由 K-Means 對 OD 的時間分布分群而得。
- **看法**：早晚兩個高峰的是通勤型；只有早峰或只有晚峰的通常是通勤的單一方向（去程早、回程晚）。
- 因此本研究把 OD 與它的反向 OD 合併判斷：合併後呈早晚雙峰者視為「通勤型 OD」，共 {len(n_comm)} 個 OD，
  占門檻以上平日旅次的 {n_comm.n_trips.sum() / max(od.n_trips.sum(), 1):.0%}。RQ5 的「受困通勤族」即以這些 OD 計算。
""")


def show_burden_table(b: pd.DataFrame) -> None:
    t = b[["label", "trips_share", "peak_bottleneck_vkm_share", "subsidy_share", "benefit_contribution_ratio",
           "mean_length"]].sort_values("benefit_contribution_ratio", ascending=False)
    t.columns = ["族群", "旅次占比", "尖峰瓶頸車公里占比", "20km 補貼占比", "受益–貢獻比", "平均旅次長度（km）"]
    st.dataframe(t.style.format({"旅次占比": "{:.1%}", "尖峰瓶頸車公里占比": "{:.1%}", "20km 補貼占比": "{:.1%}",
                                 "受益–貢獻比": "{:.2f}", "平均旅次長度（km）": "{:.1f}"}),
                 width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# 頁面 3：AI 車流預測與歸因（RQ3）
# ---------------------------------------------------------------------------
def page_forecast() -> None:
    st.title("RQ3　AI 車流預測與歸因")
    rq_banner(3)
    terms("預測時距", "LightGBM", "決策樹", "基準模型（baseline）", "時間切分", "RMSE（均方根誤差）", "MAE（平均絕對誤差）",
          "sMAPE（對稱平均百分比誤差）", "SHAP", "Gain（增益）", "PCU（小客車當量）")
    if missing("forecast_eval", "forecast_metrics", "forecast_importance"):
        return
    met = read_json("forecast_metrics")
    ev = read_parquet("forecast_eval")
    targets = {"pcu": "PCU 流量（每 5 分鐘）", "speed_median": "中位數車速（km/h）"}
    c1, c2 = st.columns(2)
    var = c1.radio("預測目標", list(targets), format_func=targets.get, horizontal=True)
    h = c2.radio("預測時距（提前多久預測）", CFG["forecast"]["horizons_min"], format_func=lambda x: f"t+{x} 分鐘", horizontal=True,
                 help="在時刻 t，只用 t 以前的資料，預測 t 之後幾分鐘的值。時距越長，越難預測")

    vs = pd.DataFrame(met["vs_baseline"])
    vs = vs[(vs.target == var) & (vs.horizon_min == h)]
    model_zh = {"lightgbm": "LightGBM", "naive": "Naive（t 時值）", "hist_mean": "歷史同時段平均",
                "seasonal_naive": "季節性 naive（上週同時）"}
    cols = st.columns(len(vs))
    subset_zh = {"all": "全部時段", "peak": "尖峰", "offpeak": "離峰", "bottleneck_peak": "瓶頸門架尖峰"}
    for col, (_, r) in zip(cols, vs.iterrows()):
        col.metric(f"{subset_zh.get(r.subset, r.subset)} RMSE", f"{r.lightgbm_rmse:.2f}",
                   delta=f"{-r.improvement:+.1%} vs {model_zh.get(r.best_baseline, r.best_baseline)}", delta_color="inverse")
    m_all = pd.DataFrame(met["metrics"])
    m = m_all[(m_all.target == var) & (m_all.horizon_min == h) & (m_all.subset != "train_cv")]
    tbl = m.assign(model=m.model.map(model_zh), subset=m.subset.map(subset_zh)).pivot_table(
        index="model", columns="subset", values=["rmse", "mae", "smape"])
    st.dataframe(tbl.style.format("{:.3f}"), width="stretch")
    guide(f"""
- **RMSE、MAE** 是預測誤差（單位同預測目標，越小越好）；**sMAPE** 是對稱百分比誤差。
- 上方卡片的綠色箭頭表示 LightGBM 的 RMSE 比**表現最好的基準模型**低多少。三種基準模型：
  Naive（直接用現在的值當未來的值）、歷史同時段平均、季節性 naive（用上週同一時刻）。
- **時間切分**：前 70% 訓練、15% 驗證、最後 15%（{met['split']['test_start']} 起）測試，模型完全沒看過測試期間；
  特徵只用預測時點以前的資訊。
- **看法**：交通有很強的慣性，Naive 本身就很難打敗；LightGBM 若在「瓶頸門架尖峰」也勝出，代表它掌握了壅塞形成與消散的轉折。
""", "如何解讀預測指標")
    guide(horizon_note(m_all, var, met["split"]["test_start"]), "為什麼切換預測時距，各模型的誤差變化不同？")

    e = ev[(ev.target == var) & (ev.horizon_min == h)]
    c1, c2 = st.columns(2)
    gids = sorted(e.gantry_id.unique())
    default = met["bottleneck_gantries"][0] if met["bottleneck_gantries"] else gids[0]
    gid = c1.selectbox("門架", gids, index=gids.index(default), format_func=corridor_label)
    days = sorted(e.ts_target.dt.date.unique())
    day = c2.selectbox("日期（測試期間）", days)
    chart(figures.forecast_example_fig(ev, var, targets[var], met["bottleneck_gantries"], gid, day, h))
    guide("""
- 灰線是實際值，藍線是 LightGBM 提前 15 或 30 分鐘做出的預測，橘色虛線是「上週同一時刻」的基準預測。
- **看法**：注意尖峰開始與結束的轉折點，藍線越貼近灰線、越早跟上轉折，代表預測越可用。可切換門架與日期，
  看看事故或下雨的日子表現如何。
""")

    st.subheader("哪些因素與預測最相關？")
    gi = pd.DataFrame(met["shap_group_share"])
    chart(figures.shap_group_fig(gi, var, targets[var]))
    guide("""
- **SHAP** 把每一次預測拆解成各特徵的貢獻；這張圖把特徵分成幾群（近期車流、時段日曆、上游門架、天候、事故施工），
  顯示每群貢獻的絕對值占總貢獻的比例。
- **看法**：近期車流占大多數是合理的（現在塞，15 分鐘後大概也塞）。天候、事故占比低，不代表它們不重要，
  而是因為它們**很少發生**，平均時被大量「沒發生」的時段稀釋，所以下方另外只在事件發生時計算。
- SHAP 描述的是模型中的關聯，**不是因果效果**。
""")
    ev_shap = pd.DataFrame(met.get("event_conditional_shap", []))
    if len(ev_shap):
        ev_shap = ev_shap[(ev_shap.target == var) & (ev_shap.horizon_min == h)]
        cond_zh = {"incident": "有事故時", "roadwork": "有施工時", "rain": "降雨時（上一小時 ≥ 0.5 mm）",
                   "rain_peak": "尖峰且降雨時"}
        st.markdown("**事件發生時的影響**")
        st.dataframe(ev_shap.assign(condition=ev_shap.condition.map(cond_zh))[
            ["condition", "n", "mean_shap", "mean_abs_shap", "mean_abs_shap_recent"]].rename(columns={
                "condition": "情況", "n": "樣本數", "mean_shap": "該特徵平均 SHAP（帶正負號）",
                "mean_abs_shap": "該特徵平均 |SHAP|", "mean_abs_shap_recent": "近期車流特徵合計 |SHAP|（對照）"})
            .style.format({"該特徵平均 SHAP（帶正負號）": "{:+.3f}", "該特徵平均 |SHAP|": "{:.3f}",
                           "近期車流特徵合計 |SHAP|（對照）": "{:.3f}"}), width="stretch", hide_index=True)
        guide("""
- 只取「事件正在發生」的時段，計算該事件特徵的 SHAP 值。**帶正負號的平均**告訴我們方向：負值代表模型在事件發生時
  把流量（或車速）往下調。單位與預測目標相同（PCU／5 分鐘或 km/h）。
- 最右欄是同一批時段中「近期車流」特徵的貢獻，作為量級對照。
- **看法**：降雨與施工時，模型都把流量與車速往下調。事故的平均 SHAP 反而是小的正值、量級遠小於近期車流：
  事故多發生在車多的時段（車多 → 容易發生事故，而不是事故 → 車多），而且事故造成的減速在幾分鐘內就反映在近期車流特徵裡，
  模型不需要再靠事故旗標修正。這再次說明 SHAP 是**關聯**而不是因果。
""", "如何解讀事件發生時的影響")
    imp = read_parquet("forecast_importance")
    imp = imp[(imp.target == var) & (imp.horizon_min == h)].nlargest(15, "mean_abs_shap")
    st.markdown("**前 15 個重要特徵**")
    st.dataframe(imp[["feature", "group", "mean_abs_shap", "gain_share"]].rename(columns={
        "feature": "特徵", "group": "特徵群", "mean_abs_shap": "平均 |SHAP|", "gain_share": "Gain 占比"})
        .style.format({"平均 |SHAP|": "{:.3f}", "Gain 占比": "{:.1%}"}), width="stretch", hide_index=True)


def horizon_note(m_all: pd.DataFrame, var: str, test_start: str) -> str:
    """說明預測時距對各模型誤差的影響（數字取自 forecast_metrics，全部時段）。"""
    a = m_all[(m_all.target == var) & (m_all.subset == "all")].pivot_table(index="model", columns="horizon_min",
                                                                            values=["rmse", "n"])
    hs = sorted(a["rmse"].columns)
    unit = "PCU／5 分鐘" if var == "pcu" else "km/h"

    def seq(model: str) -> str:
        return " → ".join(f"{a.loc[model, ('rmse', x)]:.2f}" for x in hs)

    n = [int(a.loc["lightgbm", ("n", x)]) for x in hs]
    return f"""
**預測時距改變的是「要預測的時刻」**：t+{hs[0]} 是在時刻 t 預測 {hs[0]} 分鐘後，t+{hs[-1]} 是預測 {hs[-1]} 分鐘後。
四個模型預測的是同一個目標時刻，但各自「拿來預測的資訊」不同，所以受時距影響的程度也不同
（以下為全部時段的 RMSE，單位 {unit}，依 t+{' → t+'.join(map(str, hs))} 排列）：

| 模型 | 拿什麼來預測 | 受時距影響？ | RMSE |
|---|---|---|---|
| Naive | 時刻 t（現在）的值 | **大**：現在和目標時刻相隔越久，差異越大 | {seq('naive')} |
| LightGBM | 時刻 t 以前的所有特徵（每個時距各訓練一個模型） | **有**：資訊和目標時刻相隔越久越難預測 | {seq('lightgbm')} |
| 季節性 naive | 目標時刻的「上週同一時刻」值 | **理論上沒有**：不用到 t 的資訊 | {seq('seasonal_naive')} |
| 歷史同時段平均 | 目標時刻在訓練期間的同日型平均 | **理論上沒有** | {seq('hist_mean')} |

後兩個模型的誤差只差一點點，原因是**評估樣本略有不同**：測試期間是以「做預測的時刻 t」從
{test_start[:16]} 起算，目標時刻 = t + 時距，所以 t+{hs[-1]} 的目標時刻整體比 t+{hs[0]} 晚
{hs[-1] - hs[0]} 分鐘，測試期最開頭那 {hs[-1] - hs[0]} 分鐘不在 t+{hs[-1]} 的評估範圍內（評估筆數 {n[0]:,} → {n[-1]:,}）。
離峰時段的評估樣本完全相同，兩個時距下這兩個模型的誤差也完全相同，可在上表切換時距確認。

**看法**：Naive 退步最快，所以時距較長時，「最佳基準模型」可能從 Naive 換成歷史同時段平均（例如流量 t+30），上方卡片的比較對象會跟著改變。
LightGBM 在兩個時距都優於所有基準模型。
"""


# ---------------------------------------------------------------------------
# 頁面 4：價格彈性實證（RQ4）
# ---------------------------------------------------------------------------
def page_elasticity() -> None:
    st.title("RQ4　價格彈性實證")
    rq_banner(4)
    terms("價格彈性", "一般化成本", "時間價值", "OD（起訖對）", "DID（差異中的差異）", "95% 信賴區間（CI）", "p 值",
          "隨機化推論", "劑量反應", "肩峰")
    est = read_json("elasticity_estimates")
    if not est or "pooled" not in est:
        st.warning("尚未產生多事件彈性估計。請依序執行 00 --did-extension、01 --did-extension、05。")
        return
    s = est["sample"]
    st.markdown(f"""
**自然實驗**：連續假期、單一國定假日與「清明前週末」，國道改採單一費率並**取消每日 20 km 優惠**。
短程旅次的通行費從 0 變成正值，長途旅次反而因單一費率較低而略降，因此不同 OD 承受的「價格變動劑量」不同。
比較劑量大小與旅次量變化的關係，就能估計價格彈性。

**識別上的難題**：2018 年起所有連假都取消 20 km 優惠，沒有「放假但不調價」的日子可以對照；而連假的旅次組成
（返鄉、出遊增加、通勤消失）本身就和旅次長度有關。單用一兩個連假估計，會把「組成改變」誤當成「價格反應」。
本頁用四種方法處理：

1. **多事件**：{s['first_day']} 至 {s['last_day']} 共 {len(est['events'])} 個價格事件，每個事件各自和鄰近的一般週末比較。
2. **隨機化推論**：把 {s['n_placebo_days']} 個沒有調價的一般週末日逐一當作「假事件」重估，看真實事件是否顯著不同於這些假事件。
3. **清明前週末**：一般週末、不是連假，卻全日單一費率 7 折並取消 20 km 優惠，是最接近「只有價格改變」的事件。
4. **05:00 收費斷點**：連假 0–5 時免費、5 時開始收費，看用路人會不會為了免費而提前出發。
""")
    ev = read_parquet("did_event_estimates")
    pl = read_parquet("did_placebo")
    variant_zh = {"_weighted": "旅次加權（主要結果）", "": "OD 等權", "_within_band": "距離帶內（等權）"}
    v = st.radio("估計方式", list(variant_zh), format_func=variant_zh.get, horizontal=True)
    chart(figures.event_forest_fig(ev, pl, v))
    guide("""
- 每個點是一個價格事件的彈性估計 β，橫線是 95% 信賴區間；顏色代表事件類型。
- β 的意義：一般化成本（通行費 + 油錢 + 時間成本）每上升 1%，旅次量變化 β%。β = −0.5 代表成本漲 10%、旅次少 5%。
- **灰色帶**是把一般週末當成假事件所得到的 β 的 95% 範圍，也就是「沒有調價時，單純因為週末之間的自然變動，β 會落在哪裡」。
  深灰帶對應連假費率（0.9 元/km），淺灰帶對應 7 折費率（0.63 元/km）。
- 每個事件的信賴區間都很窄，但灰色帶寬得多：傳統標準誤假設各 OD 獨立，忽略了「同一天所有 OD 一起變動」，
  因此低估不確定性。這正是需要隨機化推論的原因。
- **估計方式**：「旅次加權」以 OD 的旅次量加權，代表**一趟旅次**的平均反應，是政策上有意義的彈性；
  「OD 等權」讓每個 OD 一樣重要，容易被大量小流量、雜訊大的 OD（例如掃墓、出遊的長途 OD）主導；
  「距離帶內」只比較同一距離帶內的 OD，劑量差異很小，估計最不穩定。
- **看法**：只有落在灰色帶**外面**的事件，才能說和一般週末的自然波動不同。
""")
    rows = []
    vz = {"_weighted": "旅次加權", "_within_band": "距離帶內"}
    for k, r in est["pooled"].items():
        suffix = next((x for x in vz if k.endswith(x)), "")
        kind = k[: len(k) - len(suffix)] if suffix else k
        rows.append({"事件類型": figures.KIND_ZH.get(kind, kind), "估計方式": vz.get(suffix, "OD 等權"),
                     "事件數": len(r["events"]), "β（彈性）": r["beta"], "95% CI 下限": r["ci95"][0],
                     "95% CI 上限": r["ci95"][1], "隨機化 p 值": r["ri_pvalue"],
                     "假事件 95% 範圍": f"[{r['placebo_q'][0]:+.2f}, {r['placebo_q'][2]:+.2f}]"})
    tbl = pd.DataFrame(rows)
    tbl["_o"] = tbl["估計方式"].map({"旅次加權": 0, "OD 等權": 1, "距離帶內": 2})
    tbl = tbl.sort_values(["_o", "事件類型"]).drop(columns="_o")
    st.markdown("**依事件類型合併的估計**")
    st.dataframe(tbl.style.format({"β（彈性）": "{:+.3f}", "95% CI 下限": "{:+.3f}",
                                   "95% CI 上限": "{:+.3f}", "隨機化 p 值": "{:.3f}"}),
                 hide_index=True, width="stretch")
    guide("""
- **β** 是同類事件合併後的彈性；**95% CI** 以 OD 為群聚計算標準誤。
- **隨機化 p 值**：從一般週末隨機抽出同樣數量的假事件、合併估計 5,000 次，看有多少次和真實值一樣極端。
  p < 0.05 代表真實事件的反應不太可能只是週末之間的自然波動。這比一般的 p 值保守，因為它考慮了「同一天所有 OD 一起變動」的情況。
- **假事件 95% 範圍**：沒有調價時，合併 β 的 95% 會落在這個區間。
""", "如何解讀合併估計表")
    st.info(est["recommended"]["note"])
    st.markdown("""
**界定法的邏輯**：如果估計值只反映價格，費率相近的各類事件應該得到差不多的 β；實際上 |β| 由小到大依序是
清明前週末 → 連假 → 春節 → 單日國定假日，正好是「旅次組成變化」由小到大的順序（單日國定假日的通勤旅次幾乎消失）。
組成效果與價格效果方向相同（長途出遊增加、短程通勤減少），所以連假的估計值只能當作彈性幅度的**上界**；
組成變化最小的清明前週末，旅次加權後的反應已和一般週末的自然波動無法區分。
""")

    st.subheader("劑量反應")
    panel = read_parquet("did_panel")
    kinds = [k for k in ["discount_weekend", "holiday", "single_day", "spring_festival"] if k in set(panel.kind)]
    kind = st.radio("事件類型", kinds, format_func=figures.KIND_ZH.get, horizontal=True)
    chart(figures.dose_response_fig(panel, kind))
    guide("""
- 每個點是一個 OD（起訖交流道對），點的大小代表它在一般週末的旅次量。
- **橫軸**是事件期間該 OD 的一般化成本變動率：右邊（正值）是被漲價的短程 OD，左邊（負值）是因單一費率而降價的長途 OD。
- **縱軸**是事件日相對對照日的旅次量變化（log 差，約等於百分比變化），已扣除所有 OD 的平均變化。
- **看法**：如果價格有影響，點雲應該**由左上往右下**傾斜（漲價越多、旅次減少越多），橘色迴歸線的斜率就是彈性的粗略估計。
""")

    st.subheader("05:00 收費斷點：出發時間的移轉")
    bunch = read_parquet("did_bunching")
    chart(figures.bunching_fig(bunch))
    bb = est["bunching"]["by_band"]
    st.dataframe(pd.DataFrame([{"距離帶": figures.BAND_ZH[k], "平均長度（km）": v["mean_L"],
                                "04–05 時多出的旅次（日均）": v["excess_4_to_5"],
                                "占 04–05 時預期量": v.get("excess_share_4_to_5", float("nan")),
                                "05:15–06 時減少的旅次（日均）": v["deficit_5_to_6"],
                                "占 05:15–06 時預期量": v["deficit_share_5_to_6"]} for k, v in bb.items()])
                 .style.format({"平均長度（km）": "{:.1f}", "04–05 時多出的旅次（日均）": "{:,.0f}",
                                "占 04–05 時預期量": "{:+.1%}", "05:15–06 時減少的旅次（日均）": "{:,.0f}",
                                "占 05:15–06 時預期量": "{:+.1%}"}),
                 hide_index=True, width="stretch")
    guide(f"""
- 連假期間 0–5 時國道免費、5 時起開始收費；一般週末沒有這個斷點。
- **縱軸**是「連假日 ÷ 一般週末」的出發旅次量比值，並以 06:00 之後的比值標準化為 1（扣除連假整體車多的效果）。
- 05:00–05:15 的點刻意略去：M06A 在恢復收費的瞬間會把行駛中的旅次切成兩段，這一格混入了「切出來的後半段」，不是真的出發。
- **預期**：如果用路人為了省通行費而提前出發，05:00 前（04:00–05:00）的比值會**高於 1**、05:00 後會**低於 1**，
  且長途旅次（通行費較高）的反應應該比短程大。
- **結果**：比值從凌晨 3 時起就一路平滑下降，05:00 前後沒有明顯的跳動；長途旅次在 05:15 之後的比值反而更高。
  也就是說，連假用路人**沒有明顯為了夜間免費而集中在 05:00 前出發**（連假凌晨車多，是為了避開白天壅塞的長期習慣）。
- **對 RQ5 的意涵**：政策實驗室假設尖峰減少的旅次有一半「轉移至肩峰」（改在尖峰前、後各 {_SH} 分鐘內出發）；這裡的證據顯示純粹因價格而移轉出發時間的反應可能不大，
  因此 RQ5 的敏感度分析把轉移比例調為 0.5 倍與 1.5 倍。在瓶頸排隊模型下，轉移到肩峰的車流會讓下午的排隊更早開始，
  所以**轉移比例越低、尖峰延滯節省反而越多**；若改用 BPR，延滯節省則幾乎不受轉移比例影響。
- 使用 {len(est['bunching']['free_days'])} 個週末型連假日、{est['bunching']['n_weekends']} 個一般週末。
""")


# ---------------------------------------------------------------------------
# 頁面 5：以價制量政策實驗室（RQ5）
# ---------------------------------------------------------------------------
def page_lab() -> None:
    st.title("RQ5　以價制量政策實驗室")
    rq_banner(5)
    terms("一般化成本", "時間價值", "價格彈性", "固定彈性需求模型", "肩峰", "誘發需求", "車·時／PCU·時", "BPR 模型",
          "點排隊模型", "替代可及性", "受困通勤族負擔（CCB）", "敏感度分析")
    if missing("sim_cells", "speed_flow_params"):
        return
    m, sd = sim_module()
    vc_zh = {"small": "小型車", "large": "大型車", "trailer": "聯結車"}
    defaults = lab_defaults(bool(sd.queues), list(vc_zh))
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)
    with st.sidebar:
        st.button("↺ 全部重設為現行政策", on_click=reset_lab, args=(defaults,), width="stretch",
                  help="把下方所有政策與行為參數恢復成現行政策與預設值")
        st.header("政策參數")
        free_km = st.slider("每日免費里程（km）", 0.0, 20.0, step=1.0, key="lab_free_km",
                            help="現行為 20 km；調為 0 即取消免費里程")
        peak_mult = st.slider("尖峰費率倍數", 1.0, 2.0, step=0.1, key="lab_peak_mult", help="尖峰時段每公里費率乘上此倍數")
        off_disc = st.slider("離峰費率折扣", 0.5, 1.0, step=0.05, key="lab_off_disc",
                             help="非尖峰時段每公里費率乘上此值（1 = 不打折）")
        with st.expander("尖峰時段"):
            am = st.slider("早尖峰", min_value=_t("05:00"), max_value=_t("12:00"),
                           step=pd.Timedelta(minutes=15).to_pytimedelta(), format="HH:mm", key="lab_am")
            pm = st.slider("晚尖峰", min_value=_t("14:00"), max_value=_t("22:00"),
                           step=pd.Timedelta(minutes=15).to_pytimedelta(), format="HH:mm", key="lab_pm")
        classes = st.multiselect("適用車種", list(vc_zh), format_func=vc_zh.get, key="lab_classes")
        st.header("行為參數")
        el_scale = st.slider("價格彈性倍數", 0.5, 1.5, step=0.1, key="lab_el_scale",
                             help="1.0 = 各族群的預設彈性（依文獻範圍設定，見「研究方法與限制」的參數表）；RQ4 的實證界定彈性幅度約在 0 至 1.0")
        vot_scale = st.slider("時間價值倍數", 0.7, 1.3, step=0.1, key="lab_vot_scale",
                              help=f"1.0 = 小客車 {CFG['generalized_cost']['value_of_time_ntd_per_hr']['small']} 元/車·時")
        with st.expander("各族群彈性"):
            overrides = tuple((k, st.slider(EL_SEG_ZH.get(k, k), -1.5, 0.0, step=0.05, key=f"lab_el_{k}"))
                              for k in CFG["elasticity"]["by_segment"])
        st.header("模型設定")
        use_queue = st.radio("瓶頸延滯模型", ["點排隊模型", "BPR 曲線"], key="lab_queue", disabled=not sd.queues,
                             help="點排隊模型描述瓶頸排隊的累積與消散（RQ1 驗證）；BPR 為原本的速度–流量曲線") == "點排隊模型"
    params = dict(free_km_threshold=free_km, peak_multiplier=peak_mult, offpeak_discount=off_disc,
                  peak_windows=((am[0].strftime("%H:%M"), am[1].strftime("%H:%M")),
                                (pm[0].strftime("%H:%M"), pm[1].strftime("%H:%M"))),
                  apply_vehicle_classes=tuple(classes), elasticity_scale=el_scale, vot_scale=vot_scale,
                  elasticity_overrides=overrides, use_queue_model=use_queue)
    r = run_sim(tuple(params.items()))
    s = r["summary"]

    st.caption("在左側欄調整費率與行為參數，下方數字即時重算。所有數字皆為「平均一個平日」、經過研究廊道的旅次。")
    c = st.columns(5)
    c[0].metric("尖峰廊道旅次", f"{s['peak_trips1']:,.0f}", pct(s["peak_trip_change"]), delta_color="inverse")
    c[1].metric("尖峰延滯節省", f"{s['peak_delay_saving_veh_hr']:,.0f} 車·時")
    c[2].metric(f"瓶頸 {s['worst_gantry']} 尖峰車速", f"{s['worst_peak_speed1']:.1f} km/h",
                f"{s['worst_peak_speed1'] - s['worst_peak_speed0']:+.1f} km/h")
    c[3].metric("CO₂ 淨變化", f"{s['co2_net_change_kg'] / 1000:+,.1f} 公噸", delta_color="off",
                help="含廊道內車速改善、離開國道的旅次，以及改走平面道路增加的排放")
    c[4].metric("通行費收入變化", f"{s['revenue_change'] / 1e4:+,.1f} 萬元")
    guide(f"""
**模擬邏輯**（模組 07）：
1. 依新的費率計算每一類旅次（OD × 時段 × 車種）的**一般化成本** GC = 通行費 + 油耗成本 × 里程 + 時間價值 × 旅行時間。
2. 以固定彈性需求模型 Q₁ = Q₀ × (GC₁ / GC₀)^ε 計算旅次量變化；ε 依族群不同（短程通勤、有無大眾運輸替代、長途、貨運）。
3. 尖峰減少的旅次依比例分配到「轉移至肩峰」（改在尖峰前、後各 {_SH} 分鐘內出發，仍走國道）「改搭大眾運輸或改道」「取消旅次」。
4. 各門架、每 15 分鐘的流量變化以 RQ1 的 BPR 曲線換算成車速變化；最嚴重瓶頸（新竹交流道北上）改用 RQ1 的
   **點排隊模型**：把每個平日的到達量乘上需求變化比例，逐 5 分鐘重算排隊長度與每車延滯。再計算延滯、CO₂ 與收入。

**五個指標**：
- **尖峰廊道旅次**：平日尖峰時段經過廊道的旅次數及變化（紅色向下箭頭代表減少，是政策想要的方向）。
- **尖峰延滯節省**：所有尖峰旅次因車速改善而少花的時間總和（車·時）。
- **瓶頸尖峰車速**：最嚴重瓶頸門架在尖峰時段的平均車速。
- **CO₂ 淨變化**：負值代表減碳。小客車排放係數採 Barth & Boriboonsomsin（2008）的車速–排放曲線。
- **通行費收入變化**：相對現行政策，每個平日多收（正）或少收（負）的通行費。

時間價值：小客車 {CFG['generalized_cost']['value_of_time_ntd_per_hr']['small']} 元/車·時、油耗成本
{CFG['generalized_cost']['fuel_cost_ntd_per_km']['small']} 元/km，出處見「資料來源與參考文獻」頁。
""", "模擬器怎麼算？五個指標代表什麼")

    c1, c2 = st.columns([3, 2])
    with c1:
        gb = r["gantry_bins"]
        gids = gb["gantry_ids"]
        gid = st.selectbox("門架", gids, index=gids.index(s["worst_gantry"]), format_func=corridor_label)
        i = gids.index(gid)
        times = [f"{b * 15 // 60:02d}:{b * 15 % 60:02d}" for b in range(96)]
        chart(figures.speed_profile(times, gb["speed0"][i], gb["speed1"][i], f"{corridor_label(gid)}：平日車速剖面",
                                    [(params["peak_windows"][0][0], params["peak_windows"][0][1]),
                                     (params["peak_windows"][1][0], params["peak_windows"][1][1])]))
    with c2:
        st.markdown("**減少的尖峰旅次去向**")
        flow = pd.DataFrame({"去向": [f"轉移至肩峰（尖峰前後 {_SH} 分鐘）", "改搭大眾運輸", "改走平面道路", "取消旅次", "離峰誘發（新增）"],
                             "每平日旅次": [s["shifted"], s["to_transit"], s["to_surface"], s["cancelled"], s["induced"]]})
        st.dataframe(flow.style.format({"每平日旅次": "{:,.0f}"}), hide_index=True, width="stretch")
        st.markdown("**減碳拆解（公噸 CO₂／平日）**")
        co2 = pd.DataFrame({"項目": ["廊道內", "廊道外國道里程", "改走平面道路（增加）", "合計"],
                            "變化": [(s["co2_corridor1_kg"] - s["co2_corridor0_kg"]) / 1000,
                                     s["co2_freeway_outside_change_kg"] / 1000, s["co2_surface_added_kg"] / 1000,
                                     s["co2_net_change_kg"] / 1000]})
        st.dataframe(co2.style.format({"變化": "{:+,.2f}"}), hide_index=True, width="stretch")
    qs = r.get("queues") or []
    if qs:
        q = qs[0]
        st.markdown(f"**瓶頸排隊（{q['name']}）**")
        cq = st.columns(3)
        cq[0].metric("每平日排隊延滯", f"{s['queue_delay1_pcu_hr']:,.0f} PCU·時",
                     f"{s['queue_delay1_pcu_hr'] - s['queue_delay0_pcu_hr']:+,.0f}", delta_color="inverse")
        cq[1].metric("每日最長排隊（平均）", f"{s['queue_max1_pcu']:,.0f} PCU",
                     f"{s['queue_max1_pcu'] - s['queue_max0_pcu']:+,.0f}", delta_color="inverse")
        cq[2].metric("每日排隊時數", f"{s['queue_hours1']:.1f} 小時",
                     f"{s['queue_hours1'] - s['queue_hours0']:+.1f}", delta_color="inverse")
        chart(figures.queue_profile_fig(q["profile"], f"{q['gantry_id']} 排隊車輛數：平日平均剖面",
                                        [(params["peak_windows"][0][0], params["peak_windows"][0][1]),
                                         (params["peak_windows"][1][0], params["peak_windows"][1][1])]))
        guide("""
- 灰色虛線是現行政策下、平日各 5 分鐘的平均排隊車輛數（由 RQ1 的排隊模型反推），藍線是新政策下重新模擬的排隊。
- 排隊會「累積」：下午到達量只要稍微超過疏解能力，排隊就一路變長到晚上才消散。因此**肩峰（尖峰開始前）的車流也很重要**：
  離峰打折若把車流吸引到 15:00–16:30，這段時間本來就已經在排隊，排隊會更早開始、帶進尖峰，反而更塞。
- 模擬假設瓶頸疏解率在原本有排隊的時段維持觀測值（容量下降後的水準），不假設政策能恢復容量，屬於保守估計；
  但點排隊假設到達量的小幅減少會一對一地縮短排隊，且沒有考慮「國道變順後，原本走平面道路的車回流」的誘發需求，實際效果可能較小。
  可在左側「瓶頸延滯模型」切換為 BPR 比較兩者，真實效果可視為介於兩者之間。
""", "如何解讀瓶頸排隊")

    guide(f"""
- **左圖**：所選門架在平日各 15 分鐘的平均車速，灰色虛線是現行政策，藍色實線是新政策；淺灰色底是尖峰收費時段。
  兩線之間的差距就是政策帶來的車速改善（或惡化）。可切換門架比較上下游。
- **右上表**：尖峰減少的旅次去了哪裡。「轉移至肩峰」的旅次仍在國道上，只是改在尖峰前、後各 {_SH} 分鐘內出發；「離峰誘發」是離峰打折吸引的新旅次。
- **右下表**：CO₂ 變化的來源。廊道內車速改善與旅次減少會減碳，但改走平面道路的車輛（車速低、路線較繞）會增加排放。
""", "如何解讀車速剖面與去向表")

    st.subheader("公平性：各族群負擔")
    seg = r["by_segment"].copy()
    seg["族群"] = seg.segment.map(SEGMENT_ZH)
    st.dataframe(seg[["族群", "trips0", "trips1", "trip_change", "d_toll_per_trip", "burden"]].rename(columns={
        "trips0": "現行旅次", "trips1": "新政策旅次", "trip_change": "旅次變化", "d_toll_per_trip": "每趟通行費增加（元）",
        "burden": "族群總負擔增加（元）"}).style.format({"現行旅次": "{:,.0f}", "新政策旅次": "{:,.0f}", "旅次變化": "{:+.1%}",
                                                 "每趟通行費增加（元）": "{:+.1f}", "族群總負擔增加（元）": "{:+,.0f}"}),
                 hide_index=True, width="stretch")
    st.subheader("受困通勤族熱區（高負擔、低替代）")
    ccb = r["ccb_od"].head(15)
    if len(ccb) and ccb.ccb.sum() > 0:
        st.dataframe(ccb.rename(columns={"entry_ic": "入口", "exit_ic": "出口", "trips": "尖峰旅次", "ccb": "受困負擔（元/平日）",
                                         "A_od": "替代可及性", "mean_d_toll": "每趟增加（元）", "L": "長度（km）"})
                     .style.format({"尖峰旅次": "{:,.0f}", "受困負擔（元/平日）": "{:,.0f}", "替代可及性": "{:.2f}",
                                    "每趟增加（元）": "{:.1f}", "長度（km）": "{:.1f}"}),
                     hide_index=True, width="stretch")
    else:
        st.write("此情境下通勤型旅次沒有增加負擔。")
    guide("""
- **各族群負擔**：比較政策前後各族群的旅次數，以及每趟、全族群多付的通行費。用來檢視負擔是否集中在特定族群。
- **受困通勤族負擔（CCB）** = Σ 通行費增加 × (1 − 替代可及性)，只計通勤型 OD 的尖峰旅次。
  **替代可及性**（0–1）衡量起訖交流道附近是否有同時連接兩端的客運路線或鐵路車站，越接近 1 代表越容易改搭大眾運輸。
- **看法**：CCB 高的 OD 是「必須在尖峰通勤、又沒有好的替代運具、卻要多付錢」的族群，是政策配套
  （例如通勤月票、接駁客運、針對性減免）應優先照顧的對象。
""", "如何解讀公平性指標")

    st.subheader("預設情境比較")
    sc = read_parquet("scenarios")
    if sc is not None:
        t = sc[["scenario", "peak_trip_change", "peak_delay_saving_veh_hr", "worst_peak_speed1", "co2_net_change_kg",
                "revenue_change", "ccb_total"]].copy()
        has_bpr = "peak_delay_saving_veh_hr_bpr" in sc
        t["co2_net_change_kg"] /= 1000
        t["revenue_change"] /= 1e4
        t.columns = ["情境", "尖峰旅次變化", "尖峰延滯節省（車·時）", "瓶頸尖峰車速（km/h）", "CO₂ 淨變化（公噸）",
                     "收入變化（萬元）", "受困通勤負擔（元）"]
        st.dataframe(t.style.format({"尖峰旅次變化": "{:+.1%}", "尖峰延滯節省（車·時）": "{:,.0f}",
                                     "瓶頸尖峰車速（km/h）": "{:.1f}", "CO₂ 淨變化（公噸）": "{:+,.1f}",
                                     "收入變化（萬元）": "{:+,.1f}", "受困通勤負擔（元）": "{:,.0f}"}),
                     hide_index=True, width="stretch")
        guide("""
- 五個預先算好的政策情境，方便並排比較效率（旅次、延滯、車速、CO₂）與公平（受困通勤負擔）。
- **看法**：只提高尖峰倍數時，20 km 以內仍然免費，短程尖峰旅次幾乎不受影響；要影響短程尖峰車流，必須同時調整免費里程。
  「離峰 0.7 倍」雖然能吸引旅次離開尖峰，但也會誘發新的離峰旅次，使收入與碳排反而惡化；
  在排隊模型下，誘發的肩峰車流還會讓瓶頸更早開始排隊，延滯節省因此比只加尖峰價更少。
""", "如何解讀情境比較")
        if has_bpr:
            st.markdown("**模型比較：瓶頸用點排隊模型 vs BPR 曲線**")
            mc = sc[["scenario", "peak_delay_saving_veh_hr", "peak_delay_saving_veh_hr_bpr", "worst_peak_speed1",
                     "worst_peak_speed1_bpr"]].copy()
            mc.columns = ["情境", "尖峰延滯節省：排隊模型", "尖峰延滯節省：BPR", "瓶頸尖峰車速：排隊模型", "瓶頸尖峰車速：BPR"]
            st.dataframe(mc.style.format({c: "{:,.0f}" for c in mc.columns[1:3]} | {c: "{:.1f}" for c in mc.columns[3:]}),
                         hide_index=True, width="stretch")
            guide("""
- 兩種模型只在最嚴重瓶頸（新竹交流道北上）不同，其餘門架都用 BPR。
- **看法**：減少到達量的政策（取消或縮減免費里程、尖峰加價），在排隊模型下的改善明顯大於 BPR，因為瓶頸排隊形成期間的到達量只比疏解能力多約 1.6%，
  少量的需求減少就能大幅縮短排隊；相反地，把車流推到肩峰的政策（離峰打折）在排隊模型下效果更差。
  BPR 可視為改善幅度的下限，排隊模型則是在「疏解率不變」假設下的估計。
""", "如何解讀模型比較")
    sens = read_parquet("sensitivity")
    if sens is not None:
        st.subheader("敏感度分析（中心情境：尖峰 1.5 倍＋離峰 0.7 倍）")
        c1, c2 = st.columns(2)
        with c1:
            chart(figures.tornado(sens, "peak_delay_saving_veh_hr", "尖峰延滯節省（車·時）"))
        with c2:
            chart(figures.tornado(sens, "revenue_change", "收入變化（元）"))
        guide("""
- **龍捲風圖**：每一列把一個不確定的參數（價格彈性、時間價值、肩峰轉移比例）調低與調高，看結果變動多少；長條越長代表結果對該參數越敏感。
- 肩峰轉移比例納入檢驗，是因為 RQ4 的 05:00 收費斷點分析沒有發現明顯的「為省錢提前出發」。
- **看法**：若結論（例如「延滯節省為正」）在所有參數範圍內都成立，代表結論穩健；若會因參數而翻轉，報告中就要保留這個不確定性。
""", "如何解讀敏感度分析")


EL_SEG_ZH = {"short_commute_no_transit": "短程（<20 km）無替代運具", "short_commute_with_transit": "短程（<20 km）有替代運具",
             "medium_commute": "中程（20–50 km）", "long_distance": "長途（>50 km）", "freight": "重型貨運"}


def lab_defaults(has_queue: bool, classes: list[str]) -> dict[str, Any]:
    """政策實驗室各控制項的預設值（= 現行政策）；鍵為 session_state 的 widget key。"""
    tw = CFG["time_windows"]
    return {"lab_free_km": float(CFG["pricing_baseline"]["free_km"]), "lab_peak_mult": 1.0, "lab_off_disc": 1.0,
            "lab_am": (_t(tw["morning_peak"][0]), _t(tw["morning_peak"][1])),
            "lab_pm": (_t(tw["evening_peak"][0]), _t(tw["evening_peak"][1])),
            "lab_classes": classes, "lab_el_scale": 1.0, "lab_vot_scale": 1.0,
            "lab_queue": "點排隊模型" if has_queue else "BPR 曲線",
            **{f"lab_el_{k}": float(v) for k, v in CFG["elasticity"]["by_segment"].items()}}


def reset_lab(defaults: dict[str, Any]) -> None:
    for k, v in defaults.items():
        st.session_state[k] = v


def _t(hhmm: str) -> Any:
    return pd.Timestamp(f"2000-01-01 {hhmm}").to_pydatetime().time()


# ---------------------------------------------------------------------------
# 頁面 6：研究方法與限制
# ---------------------------------------------------------------------------
def page_method() -> None:
    st.title("研究方法與限制")
    terms("BPR 模型", "點排隊模型", "肩峰", "K-Prototypes", "LightGBM", "SHAP", "DID（差異中的差異）", "隨機化推論",
          "固定彈性需求模型", "PCU（小客車當量）")
    st.markdown("""
**資料處理流程**（單向資料流）：00 資料擷取 → 01 清洗與特徵工程 → 02 瓶頸診斷、03 用路人分群、04 車流預測、
05 彈性實證、06 替代可及性 → 07 政策模擬 → 本儀表板

| 模組 | 方法 | 對應研究問題 |
|---|---|---|
| 01 | DuckDB 處理 ETC 旅次軌跡（約 2,500 萬趟），推得出入口交流道、廊道通行時間與現行通行費 | 全部 |
| 02 | 全線車速時空熱力圖、壅塞排名、尖峰車流組成、BPR 速度–流量模型（v/c 分組中位數擬合）、瓶頸點排隊模型（Newell 累積曲線，以 ETC 旅行時間驗證） | RQ1 |
| 03 | 規則分群、K-Prototypes（Gower 距離 Silhouette 選 k）、OD 時間樣態 K-Means | RQ2 |
| 04 | LightGBM 直接多步預測（依時間切分），與三種基準模型比較，以 SHAP 解釋 | RQ3 |
| 05 | 多事件堆疊 DID、隨機化推論、清明前週末、05:00 收費斷點分析 | RQ4 |
| 06 | 交流道緩衝區內的客運路線與鐵路車站，建立替代可及性指數 | RQ5 |
| 07 | 一般化成本 × 固定彈性需求、增量 BPR 車速（瓶頸改用點排隊模型逐日模擬）、減碳、收入與受困通勤族負擔 | RQ5 |
""")
    st.subheader("模型參數與假設一覽")
    st.markdown("政策模擬（RQ5）用到的每一個參數、它的依據，以及不確定性如何處理。標示「本研究假設」者沒有直接的本土實證來源。")
    gc, el, pb = CFG["generalized_cost"], CFG["elasticity"], CFG["pricing_baseline"]
    bs, rs = el["by_segment"], el["response_split"]
    st.markdown(f"""
| 參數 | 數值 | 依據 | 不確定性處理 |
|---|---|---|---|
| 通行費率 | 小型車 {pb['rates']['small']['standard']} 元/km（200 km 以上 {pb['rates']['small']['long']}）、每日 {pb['free_km']:.0f} km 免費 | 高速公路局通行費徵收計畫 | 法定值 |
| 時間價值（小客車） | {gc['value_of_time_ntd_per_hr']['small']} 元/車·時 | 主計總處平均時薪 × 運研所 60% 比例 × 交通部平均乘載 1.7 人 | 敏感度 ±30% |
| 時間價值（大型車、聯結車） | {gc['value_of_time_ntd_per_hr']['large']} 元/車·時 | 同上，乘載 1.1 人，未計貨物時間價值 | 敏感度 ±30% |
| 油耗成本（小客車） | {gc['fuel_cost_ntd_per_km']['small']} 元/km | 中油 95 無鉛油價 × Barth 曲線換算的油耗 | 只影響一般化成本的基數（政策只改變通行費），影響小 |
| 油耗成本（大型車／聯結車） | {gc['fuel_cost_ntd_per_km']['large']}／{gc['fuel_cost_ntd_per_km']['trailer']} 元/km | **本研究假設** | 貨運彈性低，對結果影響小 |
| 價格彈性 | 短程無替代 {bs['short_commute_no_transit']}、短程有替代 {bs['short_commute_with_transit']}、中程 {bs['medium_commute']}、長途 {bs['long_distance']}、貨運 {bs['freight']} | 國外收費道路實證：短期約 −0.2 至 −0.8（Matas & Raymond 2003；Odeck & Bråthen 2008 短期平均 −0.45）。各族群取值為**本研究依替代運具有無設定的假設**，貨運取較低值 | RQ4 實證界定幅度約 0–1.0；敏感度 ×0.5／×1.5 |
| 尖峰減少旅次的去向 | 轉移至肩峰（尖峰前後各 {_SH} 分鐘）{rs['shift_to_shoulder']:.0%}、改搭或改道 {rs['mode_or_route_switch']:.0%}、取消 {rs['cancel']:.0%} | **本研究假設** | RQ4 的 05:00 斷點未見明顯的提前出發；敏感度 ×0.5／×1.5 |
| 「有替代運具」門檻 | 可及性 ≥ {el['transit_access_threshold']} | **本研究假設**（交流道 {CFG['accessibility']['buffer_km']:.0f} km 內的客運、鐵路站） | 限制 L5 |
| 小客車當量（PCU） | 大型車 2、聯結車 3 | 交通工程常用值（**本研究假設**，未依本路段校估） | 只影響流量換算 |
| 排放係數（小客車） | 車速–排放曲線 | Barth & Boriboonsomsin（2008）美國實測曲線 | 絕對值可能偏高，情境間比較較可靠（L9） |
| 排放係數（大型車／聯結車） | 依車速分級 | **本研究假設** | 限制 L9 |
| 瓶頸延滯 | BPR 曲線；最嚴重瓶頸用點排隊模型 | 本研究以門架資料擬合與驗證（RQ1） | 儀表板可切換兩種模型比較 |
""")
    st.subheader("研究限制")
    st.markdown("""
- **L1**：20 km 優惠是每車每日累計，但 ETC 旅次資料沒有車輛識別碼，只能以單趟近似（來回各 15 km 的通勤者實際要付 10 km）。
- **L2**：旅次軌跡只記錄國道內的路徑，起訖點是交流道，不是真實的出發地與目的地。
- **L3**：價格彈性具不確定性，以敏感度分析與 RQ4 的實證區間交叉檢驗。
- **L4（已部分突破）**：路段層級的 BPR 曲線無法描述排隊。資料顯示 01F0956N 的壅塞不是下游回堵，而是局部的主動瓶頸：位在新竹交流道（約 94K）一帶，上游經新竹系統匯入的國 3 車流與科學園區交流道的車流，在此與新竹交流道上匝道車流匯合，並往竹北出口交織：壅塞時通過量約 3,300 PCU/時，即「容量下降」。本研究因此對這個瓶頸建立**點排隊模型**（Newell 累積曲線），以路段車速推算的每車延滯經 ETC 實測旅行時間驗證（相關係數約 0.97），模擬器改以排隊模型計算該瓶頸的延滯。仍存在的限制：(1) 點排隊不描述排隊在空間上的延伸與對上游交流道的影響；(2) 疏解率在原有排隊時段固定為觀測值，不模擬容量下降能否因需求減少而避免；(3) 其餘門架仍使用 BPR。
- **L5**：替代可及性沒有納入班距、票價與轉乘時間。
- **L6**：氣象測站只代表測站附近的天候。
- **L7**：交流道位置是由門架座標推估的。
- **L8**：2018 年起所有連假都取消 20 km 優惠，沒有「放假但不調價」的對照；連假的旅次組成與一般週末不同，彈性估計混有組成效果。本研究以多事件、隨機化推論與清明前週末界定彈性範圍，而不是給出單一點估計。
- **L9**：小客車排放係數採美國車隊的車速–排放曲線，絕對值可能高於臺灣車隊；大型車與聯結車的油耗與排放為假設值。
- **L10**：夜間免費的連假日，M06A 會在 05:00 恢復收費時把行駛中的旅次切成兩段（無車輛識別碼，無法接回）。彈性分析只用 05:30 以後出發的旅次；研究期間內連假日的旅次數與旅次長度也受此影響（平日不受影響）。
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
        guide("""
- **M06A ÷ M03A**：同一門架，用「旅次軌跡」數出的通過車次，除以門架「車流量統計」的車次。接近 1 代表兩份資料一致，
  旅次軌跡沒有大量遺漏，可以放心用來推估各族群的車流。
- **完整率**：研究期間每個門架、每 5 分鐘應有的紀錄中，實際有資料的比例。
- **下載完整性**：研究期間 91 天的 M03A、M05A、M08A 與 274 天的 M06A（含 RQ4 擴充樣本）全部下載完成、檔案數完整；
  只有 2026-11-19、11-20 兩天的路況事件快照缺約 14%，可能漏記少數短暫事件。
- **01F0956N 的比值為 1.03**：最嚴重瓶頸門架的車流量統計（M03A）全天都比旅次軌跡少 2–5%，下午壅塞時差距略大，
  可能是該門架的車流偵測有少量漏計。因此 RQ1 的「疏解率約 3,360 PCU/時」可能略為低估；排隊模型以「相對變化」計算政策效果，
  到達量與疏解量用同一份資料，比例誤差會互相抵銷，對模擬結果的影響很小。
""", "如何解讀資料品質")


# ---------------------------------------------------------------------------
# 頁面 7：資料來源與參考文獻
# ---------------------------------------------------------------------------
def page_sources() -> None:
    st.title("資料來源與參考文獻")
    st.caption("所有連結皆於 2026-12-16 確認可開啟。")
    src = CFG["sources"]
    st.subheader("交通資料（交通部高速公路局 交通資料庫）")
    st.markdown(f"""
- [高速公路局交通資料庫](https://tisvcloud.freeway.gov.tw/)：所有 TDCS 歷史資料的入口
- [TDCS 資料使用手冊（v3.4，PDF）](https://tisvcloud.freeway.gov.tw/documents/TDCS使用手冊v34.pdf)：各資料集欄位定義
- [M03A　各類車種通行量統計（5 分鐘）]({src['tdcs_base']}/M03A/)：RQ1、RQ3 的門架流量
- [M05A　各類車種區間車速（5 分鐘）]({src['tdcs_base']}/M05A/)：RQ1、RQ3 的車速
- [M06A　各類車種旅次路徑原始資料]({src['tdcs_base']}/M06A/)：每一趟旅程的門架軌跡，RQ1、RQ2、RQ4、RQ5 的核心資料
- [M08A　各類車種起訖旅次數（5 分鐘）]({src['tdcs_base']}/M08A/)
- [ETC 門架靜態資料（ETag.xml）]({src['etag_xml']})：門架位置、里程與所屬路段
- [即時路況事件歷史資料（LiveEvents）]({src['live_events_base']}/)：事故、施工事件，RQ3 的特徵
""")
    st.subheader("氣象與大眾運輸")
    st.markdown("""
- [中央氣象署 CODiS 氣候觀測資料查詢服務](https://codis.cwa.gov.tw/StationData)：廊道附近測站的逐時降雨，RQ3 的天候特徵
- [中央氣象署 氣象資料開放平台](https://opendata.cwa.gov.tw/)：測站清單（[局屬測站 C-B0074-001](https://opendata.cwa.gov.tw/dataset/climate/C-B0074-001)、[自動測站 C-B0074-002](https://opendata.cwa.gov.tw/dataset/climate/C-B0074-002)）
- [交通部 TDX 運輸資料流通服務平臺](https://tdx.transportdata.tw/)（[API 文件](https://tdx.transportdata.tw/api-service/swagger)）：公路客運路線站牌、臺鐵與高鐵車站，RQ5 的替代可及性
""")
    st.subheader("收費政策")
    st.markdown("""
- [國道高速公路通行費徵收計畫（高速公路局，115 年 1 月版，PDF）](https://www.freeway.gov.tw/UserFiles/file/ETC/%E5%9C%8B%E9%81%93%E9%AB%98%E9%80%9F%E5%85%AC%E8%B7%AF%E9%80%9A%E8%A1%8C%E8%B2%BB%E5%BE%B5%E6%94%B6%E8%A8%88%E7%95%AB_1150127.pdf)：現行費率（每日 20 km 免費、1.2 元/km、超過 200 km 0.9 元/km）
- [國道計程收費之通行費率說明（高速公路局新聞稿）](https://www.freeway.gov.tw/Publish.aspx?cnid=195&p=4882)
- [228 國假 國道取消 20 公里免費通行優惠（公視新聞，2018-02-28）](https://news.pts.org.tw/article/386784)：連假取消 20 km 優惠的政策起點
- [遠通電收 連續假期收費措施公告列表](https://fare.fetc.net.tw/Publish.aspx?cnid=59)：RQ4 各價格事件的依據，各事件的公告如下表
""")
    ev = pd.DataFrame([{"事件": e["name"], "日期": f"{e['start']} ~ {e['end']}",
                        "類型": figures.KIND_ZH.get(e["kind"], e["kind"]), "小型車費率（元/km）": e["rate_small"],
                        "公告": e.get("source")} for e in did_events(CFG)])
    st.dataframe(ev, hide_index=True, width="stretch",
                 column_config={"公告": st.column_config.LinkColumn("公告", display_text="開啟公告")})
    gc = CFG["generalized_cost"].get("sources", {})
    st.subheader("模型參數出處")
    st.markdown(f"""
- **時間價值**：平均總時薪 × 60% × 乘載人數 = 223 × 0.6 × 1.7 ≈ 228 元/車·時（小客車）
  - [行政院主計總處 114 年 12 月暨全年薪資及生產力統計新聞稿（PDF）]({gc.get('wage', '')})：表 16，114 年全體受僱員工每人每月平均總時薪 223 元
  - [國道 1 號汐止收費站至汐五高架交通改善規劃 第七章 經濟效益評估（高速公路局，PDF）]({gc.get('vot_ratio', '')})：引用運研所與中央大學（民國 77 年）實證研究，時間價值為時薪的 60%–80%
  - [交通部自用小客車使用狀況調查報導（NOWnews，2023-11-02）]({gc.get('occupancy', '')})：平日平均每次乘坐 1.7 人（含駕駛）；原始統計見[交通部統計查詢網](https://statis.motc.gov.tw/motc/Statistics/Display?Seq=806)
- **油耗成本**：95 無鉛汽油 32.7 元/L × 0.090 L/km ≈ 2.95 元/km
  - [台灣中油 歷史油價]({gc.get('fuel_price', '')})：2026-09-14 起 95 無鉛 32.7 元/L
- **車速–排放曲線**：Barth, M., & Boriboonsomsin, K. (2008). Real-World Carbon Dioxide Impacts of Traffic Congestion.
  *Transportation Research Record*, 2058, 163–171. [doi:10.3141/2058-20](https://doi.org/10.3141/2058-20)
- **速度–流量函數**：Bureau of Public Roads (1964). *Traffic Assignment Manual*. U.S. Department of Commerce.（BPR 函數）
""")
    st.subheader("價格彈性文獻（RQ4、RQ5 預設彈性的範圍）")
    st.markdown("""
- Matas, A., & Raymond, J.-L. (2003). Demand elasticity on tolled motorways. *Journal of Transportation and Statistics*, 6(2/3), 91–108.
  西班牙收費高速公路的通行費彈性介於 −0.21 至 −0.83，差異主要來自替代道路的品質與路段長度。
  [工作論文摘要（EconPapers）](https://econpapers.repec.org/RePEc:uab:wprdea:wp0203)
- Odeck, J., & Bråthen, S. (2008). Travel demand elasticities and users attitudes: A case study of Norwegian toll projects.
  *Transportation Research Part A*, 42(1), 77–94. 挪威 19 個收費道路計畫，短期平均彈性 −0.45、長期 −0.82。
  [doi:10.1016/j.tra.2007.06.013](https://doi.org/10.1016/j.tra.2007.06.013)
- Litman, T. *Understanding Transport Demands and Elasticities*. Victoria Transport Policy Institute.
  [PDF](https://www.vtpi.org/elasticities.pdf)（交通價格彈性的綜合整理）
- Conley, T. G., & Taber, C. R. (2011). Inference with "Difference in Differences" with a small number of policy changes.
  *Review of Economics and Statistics*, 93(1), 113–125. [doi:10.1162/REST_a_00049](https://doi.org/10.1162/REST_a_00049)
  （政策事件很少時，以未受處理的單位建構推論分布；RQ4 隨機化推論的依據）
""")
    st.subheader("方法文獻")
    st.markdown("""
- **排隊與累積曲線**：Newell, G. F. (1993). A simplified theory of kinematic waves in highway traffic, part I: General theory.
  *Transportation Research Part B*, 27(4), 281–287. [doi:10.1016/0191-2615(93)90038-C](https://doi.org/10.1016/0191-2615(93)90038-C)
- **瓶頸容量下降與斜座標累積曲線**：Cassidy, M. J., & Bertini, R. L. (1999). Some traffic features at freeway bottlenecks.
  *Transportation Research Part B*, 33(1), 25–42. [doi:10.1016/S0191-2615(98)00023-X](https://doi.org/10.1016/S0191-2615(98)00023-X)
- **K-Prototypes 分群**：Huang, Z. (1998). Extensions to the k-means algorithm for clustering large data sets with categorical values.
  *Data Mining and Knowledge Discovery*, 2, 283–304. [doi:10.1023/A:1009769707641](https://doi.org/10.1023/A:1009769707641)
- **Gower 距離**：Gower, J. C. (1971). A general coefficient of similarity and some of its properties. *Biometrics*, 27(4), 857–871.
  [doi:10.2307/2528823](https://doi.org/10.2307/2528823)
- **Silhouette 係數**：Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis.
  *Journal of Computational and Applied Mathematics*, 20, 53–65. [doi:10.1016/0377-0427(87)90125-7](https://doi.org/10.1016/0377-0427(87)90125-7)
- **調整蘭德指數（ARI）**：Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2, 193–218.
  [doi:10.1007/BF01908075](https://doi.org/10.1007/BF01908075)
- **LightGBM**：Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS 30*.
  [論文頁面](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree)
- **SHAP**：Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 30*.
  [論文頁面](https://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions)
""")


PAGES = {"研究總覽": page_overview, "RQ1 瓶頸診斷": page_bottleneck, "RQ2 用路人結構": page_users,
         "RQ3 AI 車流預測與歸因": page_forecast, "RQ4 價格彈性實證": page_elasticity,
         "RQ5 以價制量政策實驗室": page_lab, "研究方法與限制": page_method, "資料來源與參考文獻": page_sources}

with st.sidebar:
    st.markdown(f"### {CFG['project']['name']}")
    page = st.radio("頁面", list(PAGES), label_visibility="collapsed")
PAGES[page]()
