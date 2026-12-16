# 系統技術規格書 (spec.md)

> **v2（2026-12-15 修訂）**：修正門架代碼與氣象資料來源；價格反應改以「一般化成本」建模；新增資料擷取、瓶頸診斷與速度–流量模型、彈性實證（DID）、替代運具可及性等模組；補上研究問題、研究限制與驗收標準。

> **v3（2026-12-15 實作修訂）**：實作模組 01–07 與 app 時，依實際資料做了以下調整（理由見各模組 docstring）：
> 1. **模組 01**：`corridor_trips` 另增欄位 `free_km_subsidy`（20km 優惠使該趟少付的金額）、`corridor_exit_ts`、`corridor_direction`、`corridor_km`（通過的廊道門架代表長度總和）、`n_corridor_gantries`、`date`；`hour` 與 `period` 以「進入廊道的時間」判斷。另輸出 `trip_passes.parquet`（旅次 × 廊道門架通過時間）、`calendar.parquet`、`events.parquet`。`bottleneck_ts` 另增 `km`、`rain_mm_lag1h`（已結束的上一小時雨量，預測用以避免洩漏）、`has_roadwork`；`has_incident` 只計事故（1）與其他異常（8），不含壅塞事件（3）。連假通行費依遠通公告採單一費率、夜間 0–5 時免費。
> 2. **模組 02**：BPR 改以「v/c 分組的 t/t0 中位數」加權擬合，並排除夜間與事故／施工時段；同時報告分組 R² 與個別觀測 R²（後者偏低，因壅塞時速度–流量曲線向後彎，屬限制 L4）。
> 3. **模組 03**：K-Prototypes 的數值特徵以「廊道使用里程」取代「廊道通行時間」——通行時間是壅塞的結果，用它分群再衡量「誰造成壅塞」會形成循環論證。kmodes 套件太慢，改用等價的向量化批次版本。k 的選擇：Silhouette 與最高值相差 ≤ 0.01 的候選中取成本肘部。OD 時間樣態以「全體 OD 平均分布」為基準命名；單向 OD 多為單峰，因此另以「OD + 反向 OD」判定通勤型（`pair_shape_label`）。
> 4. **模組 05**：增加 R3 安慰劑（連假前週末）與 R4 鄰近週末對照；安慰劑顯著時不建議以 DID 覆寫文獻彈性。
> 5. **模組 07**：以「需求格」（入口 × 出口 × 車種 × 15 分鐘）彙總平日旅次，模擬約 1–2 秒；車速以觀測車速為基準的增量 BPR 計算，現行政策下必然等於基準。

> **v4（2026-12-16 修訂）**：
> 1. **RQ4 補強（模組 00／01／05）**：2018 年起所有連假都取消 20km 優惠，沒有「放假但不調價」的對照日，單一連假的 DID 無法區分價格與旅次組成效果。改為：
>    - 樣本擴充：config `did.extension`（2025-03-01 至 2026-08-31）只下載 M06A 的週末、事件日與單日假期的同星期對照日（`00_fetch_data.py --did-extension`）；`01_etl_duckdb.py --did-extension` 輸出 `did_od_bins.parquet`（entry_ic, exit_ic, date, bin15, vehicle_type, trips, sum_length, sum_duration_sec），研究期間與擴充日期使用相同 OD 定義。
>    - 事件：`did.extra_events`（連假、單日國定假日、清明前週末 7 折、春節），依遠通電收公告逐一查證，來源網址記於 config。
>    - 方法：多事件堆疊 DID（OD × 事件、日 × 事件固定效果）、以一般週末為假事件的隨機化推論、距離帶 × 日固定效果、05:00 收費斷點的出發時間移轉分析。
>    - 主要結果採**旅次加權**（一趟旅次的平均反應）；OD 等權與距離帶內為穩健性。結論以**界定法**表述：各類事件 |β| 隨旅次組成變化遞增，連假估計為彈性幅度上界，`recommended.use_did` 維持 false，模擬器沿用文獻彈性。
>    - M06A 資料特性：夜間免費的連假日，05:00 恢復收費時旅次會被切成兩段，因此日間樣本自 05:30 起算。
>    - 模組 07 新增 `shift_scale`（肩峰轉移比例倍數，預設 1）並納入敏感度分析。
>    - 輸出：`elasticity_estimates.json`（新增 `events`、`pooled`、`bunching`；保留 `recommended` 供模組 07 讀取）、`did_event_estimates.parquet`、`did_placebo.parquet`、`did_panel.parquet`（改為 OD × 事件層級）、`did_bunching.parquet`。
> 2. **參數出處**：時間價值、小客車油耗成本與車速–排放曲線改用有出處的數值（主計總處薪資統計、運研所時間價值比例、交通部自用小客車調查、中油油價、Barth & Boriboonsomsin 2008），出處記於 config 註解與儀表板「資料來源與參考文獻」頁；大型車與聯結車仍為假設值（限制 L9）。
> 3. **儀表板**：新增研究總覽、RQ4 獨立頁、資料來源與參考文獻頁；每張圖附「如何解讀」說明。
> 4. **瓶頸點排隊模型（突破 L4，模組 02／07）**：01F0956N 的壅塞是局部主動瓶頸（新竹交流道匯入，非下游回堵），壅塞時疏解率約 3,360 PCU/時（容量下降）。
>    - 模組 02 `build_queue_model`（config `queue_model`；`--queue-only` 只重建此部分）：每車延滯 w = Σ 排隊路段（01F0979N、01F0956N）的超額旅行時間（M05A 路段車速、自由流取 85 百分位），Q = 疏解流率 × w，λ = D + ΔQ（Newell 累積曲線反推）。以 M06A 小客車 01F0979N→01F0928N 旅行時間中位數驗證：相關係數 0.97、MAE 0.2 分鐘。輸出 `queue_inputs.parquet`（bottleneck, date, k, D, Q, lam, w_sec）、`queue_params.json`、`queue_validation.parquet`。
>    - 模組 07：`PolicyParams.use_queue_model`（預設依 config），對每個平日逐 5 分鐘前推 Q' = max(0, Q' + λ·r − cap)，r 為疏解門架的需求比例；基準有排隊時 cap = 觀測疏解量，否則 max(觀測量, BPR 容量)，現行政策下必然重現觀測排隊。每車延滯變化（Little 定律）依觀測超額時間比例加到排隊路段門架，取代 BPR。摘要新增 `queue_*` 欄位；`scenarios.parquet` 新增 `*_bpr` 欄位供模型比較。

## 零、研究問題

| 編號 | 研究問題 | 主要模組 |
|---|---|---|
| RQ1 | 瓶頸發生在哪些路段與時段？嚴重程度為何？尖峰瓶頸車流中，短程（< 20 km）旅次占多少？ | 01、02 |
| RQ2 | 用路人可分為哪些旅次型態？各族群「造成的瓶頸壅塞」（尖峰瓶頸車公里占比）與「享有的補貼」（20km 優惠受益金額占比）是否相稱？ | 03 |
| RQ3 | 瓶頸車流與車速能否準確做短期預測？時段、天候、事故的相對影響為何？ | 04 |
| RQ4 | 取消 20km 優惠（調價）時，旅次量如何反應？價格彈性的實證區間為何？ | 01、05 |
| RQ5 | 不同費率方案下，效率（降載、車速、減碳）與公平（受困通勤族的負擔）之間如何取捨？ | 06、07、app |

## 一、研究範疇與分析場域

- **目標廊道**：國道 1 號「湖口—新竹系統」雙向（約 75.0K–98.0K），門架清單見 `config/corridor_config.yaml`。門架資訊一律以高公局 `motc20/ETag.xml` 為準，可透過 config 切換其他廊道。
- **研究期間**：預設 `2026-09-01` 至 `2026-11-30`（91 天，可在 config `study_period` 調整）。
  - 限制：一分鐘事件資料（LiveEvents）的歷史檔自 `2025-06-01` 起才有，研究期間不得早於此日。
  - 模組 05 的連假自然實驗可另外回溯更早的連假（M06A 歷史檔可回溯至 2021 年以前），不受上述限制。
- **分析時段**：平日早尖峰（06:30–09:30）、平日晚尖峰（16:30–19:30）、平日離峰、一般假日、連續假期（另列，不混入一般假日）。
- **資料量估計**：M06A 每日壓縮檔約 140 MB，91 天約 13 GB，採「下載 → 過濾 → 刪除原始檔」的串流處理；M03A、M05A、M08A 每日約 2–7 MB，保留國 1 全線。

## 二、資料流

```
00_fetch_data ─► data/raw/ , data/external/
      │
01_etl_duckdb ─► bottleneck_ts / corridor_trips / od_matrix / gantries / interchanges
      │
      ├─► 02_bottleneck_diagnosis ─► speed_flow_params.json、瓶頸排名
      ├─► 03_od_clustering ───────► trip_clusters、od_profiles、cluster_summary
      ├─► 04_flow_forecast ───────► forecast_eval、模型檔、SHAP
      ├─► 05_elasticity_did ──────► elasticity_estimates.json（選用，可覆寫文獻值）
      └─► 06_accessibility ───────► od_accessibility
                    │
            07_pricing_sim（讀取 01、02、03、05、06 的產出）
                    │
                  app.py（只讀 processed 產物，不做重運算）
```

各模組都從 `config/corridor_config.yaml` 讀取參數，可用 `python src/0X_xxx.py` 單獨執行。

## 三、模組規格

### 模組 0：`src/00_fetch_data.py`（資料擷取）

| 資料 | 來源 | 處理方式 |
|---|---|---|
| M03A / M05A / M08A | `tisvcloud.freeway.gov.tw/history/TDCS/` | 依 `study_period` 下載每日檔，只保留國 1 主線門架，存為 `data/raw/tdcs/<資料集>/YYYYMMDD.parquet` |
| M06A | 同上 | 下載後立即用 DuckDB 過濾出 `TripInformation` 含任一廊道門架的旅次，存為 `data/raw/m06a_corridor/YYYYMMDD.parquet`，**刪除原始壓縮檔** |
| 門架主檔 | `history/motc20/ETag.xml` | 解析為 `data/external/gantries.parquet`（GantryID、方向、里程、經緯度、路段起訖交流道） |
| 事件 | `history/motc20/LiveEvents/YYYYMMDD/LiveEventList_HHMM.xml.gz`（每分鐘快照） | 依事件 ID 去重，整理為事件表（類型、開始／結束時間、路段、里程） |
| 氣象測站清單 | CWA 開放資料 `C-B0074-001`／`002`（需 CWA 金鑰） | 存為 `data/external/cwa_stations.parquet`，據以挑選廊道附近測站（config `weather_stations`） |
| 氣象逐時觀測 | CODiS 網頁背後的非正式 API（`codis.cwa.gov.tw/api/station`） | 按月請求，每站輸出 `data/raw/weather/<站號>_<起>_<迄>.parquet`；雨跡（-9.8）記為 0 並標記，-999.x 視為缺值。若 API 失效，改由 CODiS 網頁手動下載 |
| 公路客運 | TDX `v2/Bus/StopOfRoute/InterCity` | 需要 TDX 金鑰，存到 `data/external/` |
| 鐵路車站 | TDX 臺鐵、高鐵車站 API | 同上 |
| 連假費率措施 | 遠通電收「歷次連續假期收費計畫」公告 | 人工整理至 config `holidays`（日期、是否暫停 20km 優惠、是否有高乘載管制） |

- TDCS 檔案格式：較舊的日期是每日一個 `tar.gz`，最近的日期則是每日一個資料夾、內含逐時檔，兩種格式都要支援。
- 須支援續傳（已存在的檔案略過）、失敗重試，並寫出 `data/raw/manifest.json` 記錄每個檔案的下載狀態。

### 模組 1：`src/01_etl_duckdb.py`（資料清洗與特徵工程）

1. **門架與交流道**：由門架主檔推估交流道的大略位置。以北上為例，交流道 X 的位置取「路段終點為 X 的門架」與「路段起點為 X 的門架」兩者座標的中點。輸出 `interchanges.parquet`。
2. **M06A 旅次解析**：`TripInformation` 是以分號分隔的「時間 + 門架」序列。從中推導：
   - 是否通過各廊道門架，以及進入、離開廊道的時間與通行秒數
   - 入口交流道（第一個門架的路段起點）與出口交流道（最後一個門架的路段終點）
3. **現行通行費（近似）**：
   `fee = rate_v × max(0, min(L, 200) − 20) + long_rate_v × max(0, L − 200)`
   其中 `v` 依車種分為小型車、大型車、聯結車（費率見 config）。20km 優惠原為「每車每日累計」，但 M06A 沒有車輛識別碼，這裡以單趟近似，見限制 L1。
4. **時間特徵**：小時、5 分鐘時段、星期、是否假日、是否連假、`period`（早尖峰、晚尖峰、離峰、假日、連假）。
5. **5 分鐘時空表**：
   - M03A 流量，分車種並換算為小客車當量（PCU）
   - M05A 中位數車速
   - 降雨：取最近測站的逐時雨量，前向填補到 5 分鐘；以 `rain_mm` 加上 `is_rain`（≥ 0.5 mm/h）表示
   - 事故：`has_incident` 表示該門架上游 2 km 至下游 1 km 範圍內有進行中的事件
6. **資料品質檢核**：比對 M06A 推算的門架通過量與 M03A 流量，計算一致率；輸出缺漏值報表。

**輸出**（皆位於 `data/processed/`）：
- `bottleneck_ts.parquet`：`gantry_id, direction, ts, volume_{31,32,41,42,5}, pcu, speed_median, rain_mm, is_rain, has_incident, period`
- `corridor_trips.parquet`：`trip_id, vehicle_type, t_origin, t_dest, entry_ic, exit_ic, trip_length, toll_current, corridor_enter_ts, corridor_travel_sec, hour, is_weekday, period`
- `od_matrix.parquet`：`entry_ic, exit_ic, vehicle_type, date, hour, trips`
- `gantries.parquet`、`interchanges.parquet`、`data_quality.json`

### 模組 2：`src/02_bottleneck_diagnosis.py`（瓶頸診斷與速度–流量模型）

1. **全線熱力圖**：畫出國 1 全線「時段 × 里程」的平均車速熱力圖，平日與假日分開。以「車速 < 60 km/h 的 5 分鐘時段占比」排名瓶頸路段，**用資料驗證廊道選擇**；若其他路段更嚴重，要在報告中說明。
2. **尖峰車流組成**：各瓶頸門架尖峰車流中，短程、中程、長程、貨運各占多少。另畫 Sankey 圖：入口交流道 → 瓶頸 → 出口交流道。
3. **速度–流量模型**：對每個瓶頸路段擬合 BPR 型式
   `t = t0 · [1 + α · (v / c)^β]`
   - `t0` 取離峰自由流的旅行時間
   - `c` 取觀測流量的 95 百分位數或速度崩落點
   - `α`、`β` 以非線性最小平方法估計，並輸出 R² 與殘差圖

4. **瓶頸點排隊模型**（v4 新增）：見開頭 v4 修訂說明第 4 點。

**輸出**：`speed_flow_params.json`、`bottleneck_ranking.parquet`、`queue_inputs.parquet`、`queue_params.json`、`queue_validation.parquet`、`reports/figures/`

### 模組 3：`src/03_od_clustering.py`（用路人旅次結構分群）

- **3a 規則分群（baseline）**：
  - 短程：< 20 km，現行完全免費
  - 中程區域通勤：20–50 km
  - 長途跨區：> 50 km
  - 重型貨運：車種 42、5
- **3b 旅次層級分群**：
  - 特徵：`log(trip_length)`、出發時刻的 sin/cos、`is_weekday`、車種類別（類別型變數）、廊道通行時間
  - 演算法：K-Prototypes（可同時處理數值與類別特徵），`k ∈ [3, 8]`
  - 評估：成本肘部法；Silhouette 改用 Gower 距離，並**抽樣 20,000 筆**計算，避免 O(n²) 的運算量
- **3c OD 時間樣態分群**：
  - 對象：平日旅次數達門檻的 OD 對
  - 特徵：24 小時的旅次比例向量
  - 演算法：K-Means 與階層式分群，以 Silhouette、Davies–Bouldin 評估
  - 目的：辨識「通勤型（早晚雙峰）」、「單峰型」、「平坦型」OD
- **3d 比較與政策意涵**：
  - 規則分群與 3b 結果的交叉表及 ARI
  - 各群「尖峰瓶頸車公里占比」對比「20km 優惠受益金額占比」，回答 RQ2

**輸出**：`trip_clusters.parquet`（`trip_id, rule_segment, cluster_id`）、`od_profiles.parquet`、`cluster_summary.json`

### 模組 4：`src/04_flow_forecast.py`（尖峰瓶頸車流與車速預測）

- **預測目標**：每個瓶頸門架在 t+15、t+30 分鐘的 PCU 流量與中位數車速。採 direct 策略，每個預測時距各訓練一個 LightGBM 模型。
- **特徵**：
  - 滯後期：1、2、3、6、12，加上 288（昨日同時）、2016（上週同時）
  - 滾動統計：3、6、12 期的平均與標準差
  - 時間：時刻與星期的 sin/cos、是否假日或連假
  - 天候：t 時點的降雨
  - 事故：t 時點的 `has_incident`，**只用 t 時已發生的事件，避免資料洩漏**
  - 空間：上游門架的滯後特徵
- **資料切分**：依時間先後，前 70% 訓練、中 15% 驗證與調參、後 15% 測試；交叉驗證用 `TimeSeriesSplit`；**不可打亂順序**。
- **Baseline**：naive（取 t 時值）、歷史同時段平均、季節性 naive（上週同時）。
- **評估**：RMSE、MAE；MAPE 只在流量高於門檻時計算，另附 sMAPE；尖峰與離峰分開報告。
- **解釋**：LightGBM gain importance 加 SHAP。報告中只用「關聯／貢獻」的措辭，不做因果宣稱。

**輸出**：`forecast_eval.parquet`、`forecast_metrics.json`、`models/*.txt`、SHAP 圖

### 模組 5：`src/05_elasticity_did.py`（連假暫停優惠之彈性實證，選用）

- **自然實驗**：連續假期暫停 20km 優惠時，短程旅次的價格由 0 變成正值，相對價格變動遠大於長程旅次。
- **設計**：劑量反應型的差異中差異（DID）。
  - 分析單位：OD 對 × 日
  - 處理強度：暫停優惠造成的一般化成本變動率 `%ΔGC_od`
  - 迴歸式：`log(trips_od,d) = α_od + γ_d + β · (%ΔGC_od × suspend_d) + ε`，β 即一般化成本彈性的估計值
  - 對照組：未暫停優惠的一般假日
- **主要威脅與對策**：
  - 連假的旅次組成本來就不同（返鄉、觀光、通勤消失）→ 排除首尾日，只比較同類型假日
  - 同時有高乘載管制等其他措施 → 排除受管制的時段
  - 結論定位：結果只作為彈性的合理區間參考，不作為唯一依據
- **輸出**：`elasticity_estimates.json`（β、標準誤、信賴區間、樣本數）。config 的 `elasticity.source` 可在 `literature` 與 `did` 之間切換。

### 模組 6：`src/06_accessibility.py`（替代運具可及性）

- 以每個交流道的大略位置為中心建立緩衝區，預設半徑 3 km，可在 config 調整。
- **OD 替代可及性** `A_od ∈ [0, 1]`：
  - 公路客運：計算有幾條路線在 O、D 緩衝區內都有站牌，且站序方向正確，記為 `n_bus`
  - 鐵路：O、D 緩衝區內是否都有同一系統（臺鐵或高鐵）的車站，記為 `rail`（0 或 1）
  - `A_od = 1 − exp(−λ · (w_bus · n_bus + w_rail · rail))`，參數放在 config
- 延伸方向：目前沒有納入班距與票價，日後可用 TDX 時刻表補上。

**輸出**：`od_accessibility.parquet`

### 模組 7：`src/07_pricing_sim.py`（以價制量與公平性模擬引擎）

1. **一般化成本**：`GC = toll + c_fuel · L + VOT · T`，其中 T 是 M06A 觀測到的旅行時間，避免「原價 0 元時彈性無法定義」的問題。
2. **政策參數**：
   - `free_km_threshold`：現行 20，可調 0–20
   - `peak_multiplier`：1.0–2.0
   - `offpeak_discount`：0.5–1.0
   - `peak_windows`：尖峰時段
   - `apply_vehicle_classes`：適用車種
3. **行為反應**：對族群 i，`%ΔQ_i = ε_i · %ΔGC_i`。
   - 尖峰減少的旅次依 `response_split` 分為三類：轉移至肩峰或離峰、改道平面道路或改搭大眾運輸、取消旅次。
   - `A_od` 越高，轉搭大眾運輸的比例越高。
   - 離峰折扣造成的需求增加，也用同樣方式計算。
4. **交通效果**：新的 5 分鐘流量代入模組 2 的速度–流量模型，得到新車速與延滯（車·小時）。
5. **減碳效益**：`CO2 = Σ VKT × EF(速度, 車種)`，排放係數出處寫在 config。改道到平面道路所增加的排放要另外列出，避免高估減碳。
6. **公平性**：
   - 負擔：每趟、各族群、各 OD 的通行費增加額 ΔToll
   - 受困通勤族負擔：`CCB_od = Σ ΔToll × (1 − A_od)`，只計通勤型族群在尖峰時段的旅次，並列出「高負擔、低替代」熱區
   - 受益–貢獻比：各族群「補貼受益占比 ÷ 尖峰瓶頸車公里占比」
   - 新增通行費收入，可作為回饋大眾運輸的財源參考
7. **敏感度分析**：彈性 ×0.5 與 ×1.5、VOT ±30%，以 tornado 圖呈現。
8. **介面**：模擬器寫成純函式 `simulate(params) -> dict`，供 app 即時呼叫。另外預先計算五組情境存成 `scenarios.parquet`：
   - 現行
   - 取消免費里程
   - 免費 10 km
   - 尖峰 1.5 倍
   - 尖峰 1.5 倍加離峰 0.7 倍

### 模組 8：`app.py`（Streamlit 互動式政策模擬儀表板）

| 頁面 | 內容 |
|---|---|
| 1 瓶頸診斷 | 全線與廊道的車速熱力圖、瓶頸排名、尖峰車流組成、Sankey 圖 |
| 2 用路人結構 | 分群結果、OD 時間樣態、「貢獻 vs 受益」比較圖 |
| 3 AI 車流預測與歸因 | 預測曲線與 baseline 比較、各項指標、SHAP |
| 4 以價制量政策實驗室 | 左側滑桿調整政策參數與彈性；右側即時顯示降載、車速、減碳、收入、受困通勤族熱區表、敏感度分析 |
| 5 研究方法與限制 | 資料來源、方法說明、研究限制（L1–L8） |

- 只讀取 `data/processed/` 的產物，使用 `@st.cache_data` 快取；介面文字一律使用繁體中文。

## 四、研究限制（須寫入報告）

- **L1**：20km 優惠是每車每日累計，但 M06A 沒有車輛識別碼，只能以單趟近似。例如來回各 15 km 的通勤者，實際上要付 10 km 的費用。
- **L2**：M06A 只記錄國道內的路徑，起訖點是交流道，不是真實的出發地與目的地。
- **L3**：價格彈性具不確定性，以敏感度分析與 DID 區間交叉檢驗。
- **L4**：速度–流量模型是路段層級，沒有模擬網路均衡與上下游回堵。（v4：最嚴重瓶頸改用點排隊模型；仍不描述排隊的空間延伸、容量下降能否避免，以及車速改善後的回流需求）
- **L5**：替代可及性沒有納入班距、票價與轉乘時間。
- **L6**：氣象測站只代表測站附近的天候。
- **L7**：交流道位置是由門架座標推估的。
- **L8**：連假自然實驗的旅次組成與平日不同，彈性估計可能有偏誤。

## 五、驗收標準

- 每個模組都能獨立執行、讀取 config、可重複執行（idempotent），並輸出 log。
- 模組 1 的 `data_quality.json` 中，M06A 與 M03A 的一致率須如實報告。
- 模組 4 的 LightGBM 在測試集上須與所有 baseline 比較；若沒有勝出，也要如實報告。
- 模組 7 的 `simulate()` 須有單元測試：現行政策參數下，模擬結果必須等於基準（零變動）。
- `streamlit run app.py` 須可在本機正常啟動，且五個頁面都沒有錯誤。
