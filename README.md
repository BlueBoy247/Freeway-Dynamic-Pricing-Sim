# Freeway-Dynamic-Pricing-Sim
此為臺北市立大學公共事務學系「資料探勘」課程之期末專案，同時為臺北市立大學公共事務學系「AI × 開放資料公共事務專題 AI 工具補助」之受補助專案。<br>
This is the final project of the course Data Mining. The project is funded by the Department of Public Affairs, University of Taipei, which supported the subscription to AI tools used for data analysis.

## 簡介
本專案探討國道「每日 20km 免費」補貼短程通勤、排擠長途運輸之效率與公平兩難。將透過網站呈現瓶頸時空熱力圖、用路人 OD 旅次結構分析，以及可即時試算車流降載與各族群通勤成本變化的互動式「以價制量」費率模擬儀表板。成果可協助交通主管機關（如高公局）制定兼顧減碳與分配正義的差別費率政策，並供通勤族評估替代運具與出發時段。

## 資料集
本專案使用的資料集包含：
1. [交通部高速公路局｜各類車種通行量統計 (M03A)](https://tisvcloud.freeway.gov.tw/history/TDCS/M03A/)
2. [交通部高速公路局｜站間各車種中位數行駛車速 (M05A)](https://tisvcloud.freeway.gov.tw/history/TDCS/M05A/)
3. [交通部高速公路局｜各旅次路徑原始資料 (M06A)](https://tisvcloud.freeway.gov.tw/history/TDCS/M06A/)
4. [交通部高速公路局｜各類車種旅次數量 (M08A)](https://tisvcloud.freeway.gov.tw/history/TDCS/M08A/)
5. [交通部高速公路局｜一分鐘即時事件資料](https://tisvcloud.freeway.gov.tw/history/motc20/LiveEvents/)
6. [交通部高速公路局（遠通電收公告）｜歷次連續假期收費計畫](https://fare.fetc.net.tw/Publish.aspx?cnid=59)
7. [交通部中央氣象署｜氣候觀測資料查詢服務 CODiS（測站逐時觀測，歷史資料）](https://codis.cwa.gov.tw/StationData)
8. [交通部｜公路客運路線與站牌資料 v2](https://tdx.transportdata.tw/api/basic/v2/Bus/StopOfRoute/InterCity)
9. [交通部｜指定公路客運[路線]站牌圖資資料 v3](https://tdx.transportdata.tw/api/basic/V3/Map/Bus/Network/Stop/InterCity/RouteName)
10. [交通部高速公路局｜ETC 門架靜態資料（門架代碼、里程、座標、路段起訖）](https://tisvcloud.freeway.gov.tw/history/motc20/ETag.xml)
11. 交通部 TDX｜臺鐵、高鐵車站資料（替代運具可及性，API 路徑以 [TDX Swagger](https://tdx.transportdata.tw/api-service/swagger) 為準）

> 研究期間預設為 2026-09-01 至 2026-11-30。一分鐘事件資料的歷史檔自 2025-06-01 起才提供。

## 專案結構

```
config/corridor_config.yaml   # 廊道門架、研究期間、費率、彈性與各模組參數
src/00_fetch_data.py          # 資料擷取（M06A 邊下載邊過濾）
src/01_etl_duckdb.py          # 清洗與特徵工程
src/02_bottleneck_diagnosis.py# 瓶頸診斷、速度–流量模型
src/03_od_clustering.py       # 用路人旅次分群、OD 時間樣態分群
src/04_flow_forecast.py       # LightGBM 短期車流／車速預測
src/05_elasticity_did.py      # 連假暫停優惠之彈性實證（選用）
src/06_accessibility.py       # 替代運具可及性指數
src/07_pricing_sim.py         # 以價制量與公平性模擬引擎
app.py                        # Streamlit 儀表板
data/raw/ data/external/ data/processed/ models/ reports/
```

完整規格請見 [spec.md](spec.md)。

## 執行方式

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements-pipeline.txt   # 完整分析流程；只看儀表板裝 requirements.txt 即可
copy .env.sample .env            # 填入 TDX 金鑰
python src/00_fetch_data.py      # 依序執行 00 → 07
streamlit run app.py
```

## 線上儀表板（Streamlit Community Cloud）

儀表板只讀取 `data/processed/` 中已算好的產物（約 58 MB，清單見 `.gitignore` 末段），因此雲端不需要原始資料與金鑰。

- 主程式：`app.py`；Python 版本：3.12；套件：`requirements.txt`（只含儀表板所需套件）
- 重新執行 src/01–07 後，請一併 commit 更新後的 `data/processed/` 產物，線上版本才會同步
