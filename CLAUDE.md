# AI 開發與資料探勘規範 (Freeway-Dynamic-Pricing-Sim)

## 1. 專案目標與雙重視角
本專案結合「交通資料探勘工程」與「公共政策分配正義評估」，針對國道都會通勤瓶頸（預設國道 1 號湖口—新竹系統段）分析現行「每日 20km 免費」政策的效果，並建置互動式動態定價模擬器。完整規格見 `spec.md`，所有參數集中在 `config/corridor_config.yaml`。

## 2. 嚴格工程規範（避免記憶體爆掉、節省 Token）
- **禁止直接用 Pandas 讀取大型原始檔**：處理 TDCS 的 `M06A`、`M03A`、`M05A` 時，一律使用 **DuckDB** 執行 SQL 查詢、欄位投影（Column Pruning）與區段過濾，並輸出為 `.parquet`。
- **M06A 串流處理**：下載後立即過濾出廊道旅次，再刪除原始壓縮檔（全國每日約 140 MB）。
- **禁止把原始資料樣本讀進對話**：不要用 `cat` 或 `head` 傾印大量原始 CSV 內容；需要確認 Schema 時，只透過 DuckDB 執行 `DESCRIBE SELECT * FROM ... LIMIT 1`。
- **模組化開發**：嚴格遵守以下單向資料流：
  `00_fetch_data` → `01_etl_duckdb` → {`02_bottleneck_diagnosis`, `03_od_clustering`, `04_flow_forecast`, `05_elasticity_did`, `06_accessibility`} → `07_pricing_sim` → `app.py`
  修改單一模組時，不可更動其他模組的輸入／輸出 Schema（Schema 定義見 `spec.md`）。
- **參數不寫死**：門架、日期、費率、彈性等參數一律從 config 讀取。
- **程式碼風格**：Python 3.10+、Type Hints、繁體中文註解、清楚的 Docstring。視覺化圖表（Plotly / Streamlit）的介面文字一律使用繁體中文。
- **時間序列建模**：依時間切分資料，禁止打亂順序；特徵只能使用預測時點之前的資訊。

## 3. TDCS 資料集標準 Schema 備忘
- **M03A（5 分鐘車流量）**：無標頭 CSV，欄位依序為 `TimeStamp, GantryID, Direction, VehicleType, Volume`
- **M05A（5 分鐘中位數車速）**：無標頭 CSV，欄位依序為 `TimeInterval, GantryFrom, GantryTo, VehicleType, SpaceMeanSpeed, Volume`
- **M06A（單車旅次軌跡）**：無標頭 CSV，欄位依序為 `VehicleType, DetectionTime_O, GantryID_O, DetectionTime_D, GantryID_D, TripLength, TripEnd, TripInformation`
- **M08A（5 分鐘 OD 旅次量）**：無標頭 CSV，欄位依序為 `TimeInterval, GantryFrom, GantryTo, VehicleType, TrafficVolume`
- **車種代碼（VehicleType）**：`31` 小客車、`32` 小貨車、`41` 大客車、`42` 大貨車、`5` 聯結車
- **門架 ID**：`01F0956N` = 國道 1 號、95.6K、北上。門架主檔以 `motc20/ETag.xml` 為準。
- **TDCS 檔案格式**：較舊的日期為每日一個 `tar.gz`，最近的日期為每日一個資料夾（內含逐時檔），兩種都要支援。
- **時間格式不一致**：M05A 用 `2026/12/14 08:00`（斜線），M03A／M08A 用 `2026-11-10 18:50`。
- **M06A 依出發時間歸檔**：某日檔案收錄當天出發的旅次（`DetectionTime_D` 可能跨到隔日），跨日不重複。

## 4. 模組 00 的輸出（`src/00_fetch_data.py`，已完成）
- `data/raw/tdcs/{M03A,M05A,M08A}/YYYYMMDD.parquet`：保留原始欄位名，時間已轉 TIMESTAMP，只保留國 1 主線（`01F`）門架
- `data/raw/m06a_corridor/YYYYMMDD.parquet`：經過廊道門架的旅次，原始欄位名
- `data/raw/events/YYYYMMDD.parquet`：依 `event_id` 合併的事件表，含 `first_seen`、`last_seen`、`n_snapshots`（跨日事件在 ETL 時再依 `event_id` 合併）
- `data/external/gantries.parquet`：門架主檔（`gantry_id, direction, km, lon, lat, section_start, section_end`）
- `data/external/tdx/{bus_intercity_stop_of_route,tra_station,thsr_station}.json`：TDX 原始 JSON（客運為子路線清單，`Stops[].StopPosition` 有座標；臺鐵 v3 的車站在 `Stations` 鍵底下）
- `data/external/cwa_stations.parquet`：CWA 測站清單（`station_id, station_name, kind, lon, lat`）；廊道建議測站見 config `weather_stations`
- `data/raw/weather/<站號>_<起>_<迄>.parquet`：CODiS 逐時觀測（`station_id, obs_hour_end, precip_mm, precip_trace, precip_raw, temperature_c, relative_humidity, wind_speed_ms, visibility_km`）。`obs_hour_end` 為該小時的結束時刻（例如 01:00 代表 00:00–01:00）；`precip_mm` 中雨跡記為 0，負值代碼記為缺值
- `data/raw/manifest.json`：每個資料集每一天的下載狀態；`data/raw/fetch.log`：執行紀錄
- 實測（2026-11-10）：M06A 每日約 20–70 秒、廊道旅次約 28 萬筆；事件每日約 10 秒

## 5. 模組 01–07 與 app（已完成，2026-12-15）
- 執行順序：`python src/01_etl_duckdb.py` → `02_bottleneck_diagnosis.py` → `03_od_clustering.py` → `04_flow_forecast.py` → `05_elasticity_did.py` → `06_accessibility.py` → `07_pricing_sim.py` → `streamlit run app.py`（皆在 `src/` 底下，用 `.venv` 的 Python 3.12）
- 與 spec v2 的差異已寫在 `spec.md` 開頭的 v3 修訂說明
- 共用：`src/common.py`（路徑、config、`segment_sql`、`import_module_file` 匯入數字開頭的模組）、`src/viz.py`（色票與 Plotly 樣板）、`src/figures.py`（所有圖表函式，模組與 app 共用）
- 全期資料規模：corridor_trips 約 2,523 萬趟、trip_passes 約 8,000 萬筆；01 全跑約 6.5 分鐘（`--skip-trips` 只重建時空表約 10 秒）、03 約 4 分鐘、04 約 15 分鐘
- `tests/test_pricing_sim.py`：現行政策參數下 `simulate()` 必須零變動
- 套件：`requirements.txt` 只含儀表板套件（部署用，版本固定）；完整流程用 `requirements-pipeline.txt`
- 部署：Streamlit Community Cloud 讀取 repo 中的 `data/processed/` 產物（白名單在 `.gitignore` 末段）；app 新增讀取的產物須加入白名單
- 本機 PyPI 官方 CDN 下載常中斷，安裝套件時可加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`

## 6. RQ4 擴充樣本與參數出處（2026-12-16）
- RQ4 擴充：`python src/00_fetch_data.py --did-extension`（只抓 M06A，183 天，約 1 小時）→ `python src/01_etl_duckdb.py --did-extension`（輸出 `did_od_bins.parquet`）→ `python src/05_elasticity_did.py`
- 價格事件清單在 config `did.extra_events`，每筆附遠通電收公告網址；2018 年起所有連假與單一國定假日都取消 20km 優惠
- 時間價值、油耗、排放係數的出處寫在 config 註解與 app「資料來源與參考文獻」頁；app 的連結皆已實際開啟確認
- **M06A 資料特性**：夜間免費的連假日，M06A 會在 05:00 恢復收費時把行駛中的旅次切成兩段（04:56–04:59 結束、05:00–05:03 開始的旅次異常增加），模組 05 只用 05:30 以後出發的旅次

## 7. 瓶頸點排隊模型（2026-12-16）
- 參數在 config `queue_model`；`python src/02_bottleneck_diagnosis.py --queue-only` 約 10 秒重建 `queue_*` 產物，之後重跑 07 的情境（`run_scenarios`）
- 模組 07 的 `use_queue_model` 只替換排隊路段門架（01F0979N、01F0956N）的旅行時間，其餘門架仍用 BPR；`tests/test_pricing_sim.py` 檢查現行政策下排隊完全重現
- `--sankey-only` 約 20 秒重建 `sankey_flows.parquet`（10 個廊道門架 × 5 個時段，value 為每日平均旅次，`is_default` 標示預設組合）
- 結果對需求極敏感（排隊形成期間（平日 14–18 時）瓶頸到達量只比疏解率多約 1.6%），報告時以 BPR 為下限、排隊模型為上限並陳
