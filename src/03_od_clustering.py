"""模組 3：用路人旅次結構分群。

- 3a 規則分群：短程（< 20 km）、中程（20–50 km）、長途（> 50 km）、重型貨運（車種 42、5）
- 3b 旅次層級分群：K-Prototypes（數值 + 類別特徵），k ∈ k_range；
     以抽樣資料擬合，再把全部旅次指派到最近的原型；成本肘部法 + Gower 距離 Silhouette（抽樣）選 k
- 3c OD 時間樣態分群：平日旅次數達門檻的 OD 對，24 小時旅次比例向量，K-Means 與 Ward 階層式分群
- 3d 比較：規則分群 × 3b 交叉表與 ARI；各族群「尖峰瓶頸車公里占比」vs「20km 優惠補貼占比」（RQ2）

輸入：data/processed/{corridor_trips, trip_passes, gantries, bottleneck_ranking, calendar}.parquet
輸出：trip_clusters.parquet、od_profiles.parquet、cluster_summary.json、group_burden.parquet、
      cluster_k_selection.parquet；圖表 reports/figures/03_*.html

用法：python src/03_od_clustering.py
"""

from __future__ import annotations

import json
import time
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score

import figures
from common import DATA_PROCESSED, FIGURES, load_config, segment_sql, setup_logging, sql_path
from viz import PROFILE_ZH, SEGMENT_ZH, save_fig

log = setup_logging("clustering", DATA_PROCESSED / "clustering.log")
P = sql_path(DATA_PROCESSED)

NUM_COLS = ["log_length", "hour_sin", "hour_cos", "log_corridor_km"]
CAT_COLS = ["vclass", "is_weekday"]


# ---------------------------------------------------------------------------
# 特徵
# ---------------------------------------------------------------------------
def feature_sql(cfg: dict[str, Any]) -> str:
    """旅次層級特徵：旅次長度（log）、進入廊道時刻（sin/cos）、廊道使用里程（log1p km）、車種類別、是否平日。

    註：spec 原訂的「廊道通行時間」本身是壅塞的結果，壅塞中的短程旅次會被分到「長通行時間」的群，
    再用群集去衡量「誰造成壅塞」會形成循環論證，因此改用廊道使用里程（門架代表長度總和）描述旅次對廊道的使用程度。
    """
    vmap = cfg["pricing_baseline"]["vehicle_class_map"]
    vclass = "CASE vehicle_type " + " ".join(f"WHEN {k} THEN '{v}'" for k, v in vmap.items()) + " END"
    tod = "(hour(corridor_enter_ts) + minute(corridor_enter_ts) / 60.0)"
    return f"""
        SELECT trip_id, ln(greatest(trip_length, 0.1)) AS log_length,
               sin(2 * pi() * {tod} / 24) AS hour_sin, cos(2 * pi() * {tod} / 24) AS hour_cos,
               ln(1 + greatest(corridor_km, 0)) AS log_corridor_km,
               {vclass} AS vclass, CASE WHEN is_weekday THEN 'weekday' ELSE 'nonweekday' END AS is_weekday
        FROM read_parquet('{P}/corridor_trips.parquet')
    """


CAT_VOCAB: dict[str, list[str]] = {"vclass": ["small", "large", "trailer"],
                                   "is_weekday": ["weekday", "nonweekday"]}


def encode_cat(df: pd.DataFrame) -> np.ndarray:
    """類別特徵轉為整數代碼（int8），向量化比較比字串快得多。"""
    return np.column_stack([pd.Categorical(df[c], categories=CAT_VOCAB[c]).codes for c in CAT_COLS]).astype(np.int8)


def decode_cat(codes: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({c: [CAT_VOCAB[c][int(v)] for v in codes[:, i]] for i, c in enumerate(CAT_COLS)})


class Scaler:
    """數值特徵的標準化（以擬合樣本的平均與標準差）。"""

    def __init__(self, df: pd.DataFrame) -> None:
        self.mean = df[NUM_COLS].mean()
        self.std = df[NUM_COLS].std().replace(0, 1)

    def __call__(self, df: pd.DataFrame) -> np.ndarray:
        return ((df[NUM_COLS] - self.mean) / self.std).to_numpy(dtype=np.float64)


# ---------------------------------------------------------------------------
# Gower 距離 Silhouette（分塊計算，避免 n×n 矩陣佔用大量記憶體）
# ---------------------------------------------------------------------------
def _onehot(cat: np.ndarray) -> np.ndarray:
    """整數類別代碼 → one-hot（float32），各欄的代碼空間互不重疊。"""
    blocks = [np.eye(int(cat[:, c].max()) + 1 if len(cat) else 1, dtype=np.float32)[cat[:, c]]
              for c in range(cat.shape[1])]
    return np.hstack(blocks)


def gower_silhouette(num: np.ndarray, cat: np.ndarray, labels: np.ndarray, chunk: int = 2000) -> float:
    """Gower 距離的 Silhouette（分塊計算）。

    Gower 距離：數值以全距正規化後取絕對差，類別取不相同與否，所有特徵等權平均。
    類別不相同數 = 類別欄數 − one-hot 內積；各群距離總和以「距離 × 群集 one-hot」矩陣乘法計算。
    """
    rng = num.max(axis=0) - num.min(axis=0)
    rng[rng == 0] = 1
    numn = (num / rng).astype(np.float32)
    oh = _onehot(cat)
    n_cat = cat.shape[1]
    n, p = len(labels), num.shape[1] + n_cat
    ks, lab_idx = np.unique(labels, return_inverse=True)
    L = np.eye(len(ks), dtype=np.float32)[lab_idx]          # (n, K)
    counts = L.sum(axis=0)
    s = np.zeros(n)
    for i0 in range(0, n, chunk):
        sl = slice(i0, min(n, i0 + chunk))
        d = np.zeros((sl.stop - sl.start, n), dtype=np.float32)
        for j in range(numn.shape[1]):
            d += np.abs(numn[sl, j, None] - numn[None, :, j])
        d += n_cat - oh[sl] @ oh.T
        d /= p
        sums = d @ L                                          # (chunk, K)
        own = lab_idx[sl]
        rows = np.arange(len(own))
        own_n = counts[own]
        a = sums[rows, own] / np.maximum(own_n - 1, 1)
        mean_other = sums / counts[None, :]
        mean_other[rows, own] = np.inf
        b = mean_other.min(axis=1)
        s[sl] = np.where(own_n > 1, (b - a) / np.maximum(np.maximum(a, b), 1e-12), 0)
    return float(s.mean())


def kproto_dist(num: np.ndarray, oh: np.ndarray, n_cat: int, cn: np.ndarray, coh: np.ndarray,
                gamma: float) -> np.ndarray:
    """K-Prototypes 距離矩陣：平方歐氏距離 + γ × 類別不相同數（皆以矩陣乘法計算）。"""
    d = (num ** 2).sum(axis=1)[:, None] - 2 * num @ cn.T + (cn ** 2).sum(axis=1)[None, :]
    return np.maximum(d, 0) + gamma * (n_cat - oh @ coh.T)


def kproto_assign(num: np.ndarray, cat: np.ndarray, centroids_num: np.ndarray,
                  centroids_cat: np.ndarray, gamma: float) -> np.ndarray:
    """把旅次指派到最近的原型。"""
    sizes = [len(v) for v in CAT_VOCAB.values()]
    oh = np.hstack([np.eye(k, dtype=np.float32)[cat[:, c]] for c, k in enumerate(sizes)])
    coh = np.hstack([np.eye(k, dtype=np.float32)[centroids_cat[:, c]] for c, k in enumerate(sizes)])
    return kproto_dist(num.astype(np.float32), oh, cat.shape[1], centroids_num.astype(np.float32),
                       coh, gamma).argmin(axis=1)


class FastKPrototypes:
    """向量化的 K-Prototypes（Huang, 1998）：以 Lloyd 批次方式交替「指派」與「更新原型」。

    - 距離：數值特徵平方歐氏距離 + γ × 類別不相同數；γ 預設為數值特徵標準差平均的一半（同 kmodes 套件慣例）
    - 原型：數值取平均、類別取眾數
    - 初始化：k-means++ 式的機率抽樣（以同一距離），重複 n_init 次取成本最低者
    kmodes 套件的逐筆更新實作在 5 萬筆、k=3 時需約 9 分鐘，無法在本專案的資料量下比較多個 k，
    因此改用此等價的批次版本（距離皆以矩陣乘法計算）。
    """

    def __init__(self, k: int, n_init: int = 5, max_iter: int = 100, gamma: float | None = None,
                 random_state: int = 0) -> None:
        self.k, self.n_init, self.max_iter, self.gamma = k, n_init, max_iter, gamma
        self.rng = np.random.default_rng(random_state)

    def fit(self, num: np.ndarray, cat: np.ndarray) -> "FastKPrototypes":
        num = num.astype(np.float32)
        sizes = [len(v) for v in CAT_VOCAB.values()]
        offsets = np.cumsum([0] + sizes[:-1])
        oh = np.hstack([np.eye(k, dtype=np.float32)[cat[:, c]] for c, k in enumerate(sizes)])
        n_cat = cat.shape[1]
        if self.gamma is None:
            self.gamma = 0.5 * float(num.std(axis=0).mean())

        def dist(cn: np.ndarray, coh: np.ndarray) -> np.ndarray:
            return kproto_dist(num, oh, n_cat, cn, coh, self.gamma)

        best = None
        for _ in range(self.n_init):
            idx = [int(self.rng.integers(len(num)))]
            dmin = dist(num[idx], oh[idx])[:, 0]
            for _ in range(1, self.k):
                p = dmin / dmin.sum() if dmin.sum() > 0 else None
                idx.append(int(self.rng.choice(len(num), p=p)))
                dmin = np.minimum(dmin, dist(num[idx[-1:]], oh[idx[-1:]])[:, 0])
            cn, coh = num[idx].copy(), oh[idx].copy()
            labels = np.full(len(num), -1)
            for _ in range(self.max_iter):
                d = dist(cn, coh)
                new = d.argmin(axis=1)
                if np.array_equal(new, labels):
                    break
                labels = new
                M = np.eye(self.k, dtype=np.float32)[labels]          # (n, k)
                cnt = M.sum(axis=0)
                for j in np.where(cnt == 0)[0]:                         # 空群：以距離最遠的點重新播種
                    far = int(d.min(axis=1).argmax())
                    M[:, j] = 0
                    M[far, :] = 0
                    M[far, j] = 1
                cnt = M.sum(axis=0)
                cn = (M.T @ num) / cnt[:, None]
                freq = M.T @ oh                                           # 各群各類別的次數
                coh = np.zeros_like(freq)
                for c, k in enumerate(sizes):
                    o = offsets[c]
                    coh[np.arange(self.k), o + freq[:, o:o + k].argmax(axis=1)] = 1
            cost = float(dist(cn, coh).min(axis=1).sum())
            if best is None or cost < best[0]:
                best = (cost, cn.copy(), coh.copy(), labels.copy())
        self.cost_, self.centroids_num_, coh, self.labels_ = best
        self.centroids_cat_ = np.column_stack(
            [coh[:, offsets[c]:offsets[c] + k].argmax(axis=1) for c, k in enumerate(sizes)]).astype(np.int8)
        return self


def fit_trip_clusters(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any]) -> tuple[pd.DataFrame, int]:
    """3b：在抽樣資料上擬合各 k，以肘部法與 Gower Silhouette 選 k，再指派全部旅次。"""
    cc = cfg["clustering"]
    seed = cc["random_state"]
    k_lo, k_hi = cc["k_range"]
    n_fit = int(cc.get("fit_sample", 50000))
    n_sil = int(cc["silhouette_sample"])

    total = con.execute(f"SELECT count(*) FROM read_parquet('{P}/corridor_trips.parquet')").fetchall()[0][0]
    frac = min(1.0, n_fit * 1.1 / total)
    sample = con.execute(f"SELECT * FROM ({feature_sql(cfg)}) USING SAMPLE {frac * 100:.6f}% "
                         f"(bernoulli, {seed})").df().head(n_fit)
    scaler = Scaler(sample)
    num, cat = scaler(sample), encode_cat(sample)
    rng = np.random.default_rng(seed)
    sil_idx = rng.choice(len(sample), size=min(n_sil, len(sample)), replace=False)

    rows, models = [], {}
    for k in range(k_lo, k_hi + 1):
        t0 = time.time()
        kp = FastKPrototypes(k, n_init=int(cc.get("n_init", 5)), random_state=seed).fit(num, cat)
        labels = kp.labels_
        sil = gower_silhouette(num[sil_idx], cat[sil_idx], labels[sil_idx])
        rows.append({"k": k, "cost": float(kp.cost_), "silhouette_gower": sil,
                     "gamma": float(kp.gamma), "seconds": round(time.time() - t0, 1)})
        models[k] = kp
        log.info("K-Prototypes k=%d：cost=%.0f，Silhouette(Gower)=%.3f（%.0f 秒）", k, kp.cost_, sil,
                 time.time() - t0)
    ksel = pd.DataFrame(rows)
    # 選 k：Silhouette 與最高值相差 ≤ silhouette_tol 的候選中（抽樣誤差範圍內視為相同），取成本肘部
    # 肘部 = 成本下降幅度減少最多處：elbow_score(k) = drop(k) − drop(k+1)，drop(k) = cost(k−1) − cost(k)
    ksel["cost_drop"] = -ksel.cost.diff()
    ksel["elbow_score"] = ksel.cost_drop - ksel.cost_drop.shift(-1)
    tol = float(cc.get("silhouette_tol", 0.01))
    cand = ksel[ksel.silhouette_gower >= ksel.silhouette_gower.max() - tol]
    best_k = int(cand.sort_values("elbow_score", ascending=False).iloc[0].k) if cand.elbow_score.notna().any() \
        else int(cand.sort_values("silhouette_gower", ascending=False).iloc[0].k)
    if cc.get("k_override"):
        best_k = int(cc["k_override"])
    ksel["chosen"] = ksel.k == best_k
    ksel.to_parquet(DATA_PROCESSED / "cluster_k_selection.parquet", index=False)
    log.info("選定 k = %d", best_k)

    kp = models[best_k]
    cent_num, cent_cat = kp.centroids_num_, kp.centroids_cat_
    centroids = pd.DataFrame(cent_num * scaler.std.values + scaler.mean.values, columns=NUM_COLS)
    centroids[CAT_COLS] = decode_cat(cent_cat)
    centroids["cluster_id"] = range(best_k)

    # 指派全部旅次（分批讀取）
    tmp = DATA_PROCESSED / "_tmp_features.parquet"
    con.execute(f"COPY ({feature_sql(cfg)}) TO '{sql_path(tmp)}' (FORMAT parquet)")
    out = []
    for batch in pq.ParquetFile(tmp).iter_batches(batch_size=500_000):
        b = batch.to_pandas()
        lab = kproto_assign(scaler(b), encode_cat(b), cent_num, cent_cat, kp.gamma)
        out.append(pd.DataFrame({"trip_id": b.trip_id.values, "cluster_id": lab.astype(np.int16)}))
    tmp.unlink()
    assigned = pd.concat(out, ignore_index=True)
    centroids.to_parquet(DATA_PROCESSED / "cluster_centroids.parquet", index=False)
    return assigned, best_k


# ---------------------------------------------------------------------------
# 3c OD 時間樣態
# ---------------------------------------------------------------------------
def profile_label(v: np.ndarray, ref: np.ndarray, cfg: dict[str, Any]) -> str:
    """依 24 小時比例向量命名樣態（相對於全體 OD 的平均分布）。

    am_idx = 早尖峰時段（06–10 時）占比 ÷ 全體平均；pm_idx = 晚尖峰時段（16–20 時）同理。
    - 兩者皆 ≥ bimodal_index → 早晚雙峰（通勤型）
    - am_idx ≥ peak_index 且大於 pm_idx → 早峰單峰型；晚峰同理
    - 其他 → 平坦型
    國道夜間車流很少，若以均勻分布為基準，幾乎所有 OD 都會被判為「有尖峰」或全部「平坦」，因此改以全體平均為基準。
    """
    pc = cfg["clustering"]
    am = v[6:10].sum() / ref[6:10].sum()
    pm = v[16:20].sum() / ref[16:20].sum()
    if am >= pc["bimodal_index"] and pm >= pc["bimodal_index"]:
        return "commute_bimodal"
    if am >= pc["peak_index"] and am > pm:
        return "am_peak"
    if pm >= pc["peak_index"] and pm > am:
        return "pm_peak"
    return "flat"


def od_profiles(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any]) -> pd.DataFrame:
    """3c：平日旅次數 ≥ od_min_trips 的 OD 對，24 小時比例向量分群。"""
    cc = cfg["clustering"]
    n_days = con.execute(f"SELECT count(*) FROM read_parquet('{P}/calendar.parquet') WHERE is_weekday").fetchall()[0][0]
    min_trips = cc["od_min_trips"]
    hours = ", ".join(f"count(*) FILTER (WHERE hour = {h}) AS h{h:02d}" for h in range(24))
    od = con.execute(f"""
        SELECT entry_ic, exit_ic, any_value(corridor_direction) AS direction,
               median(trip_length) AS trip_length, count(*) AS n_trips, {hours}
        FROM read_parquet('{P}/corridor_trips.parquet')
        WHERE is_weekday GROUP BY entry_ic, exit_ic HAVING count(*) >= {min_trips}
    """).df()
    hcols = [f"h{h:02d}" for h in range(24)]
    X = od[hcols].to_numpy(dtype=float)
    X = X / X.sum(axis=1, keepdims=True)
    od[hcols] = X
    od["trips_per_weekday"] = od.n_trips / max(n_days, 1)
    log.info("OD 時間樣態：%d 個 OD 對（平日旅次 ≥ %d）", len(od), min_trips)

    rows = []
    best = (-1.0, None, None)
    Z = linkage(X, method="ward")
    for k in range(2, min(9, len(od))):
        km = KMeans(n_clusters=k, n_init=20, random_state=cc["random_state"]).fit(X)
        hc = fcluster(Z, t=k, criterion="maxclust") - 1
        r = {"k": k,
             "kmeans_silhouette": silhouette_score(X, km.labels_), "kmeans_db": davies_bouldin_score(X, km.labels_),
             "ward_silhouette": silhouette_score(X, hc), "ward_db": davies_bouldin_score(X, hc),
             "ari_kmeans_ward": adjusted_rand_score(km.labels_, hc)}
        rows.append(r)
        if r["kmeans_silhouette"] > best[0]:
            best = (r["kmeans_silhouette"], k, km)
    eval_df = pd.DataFrame(rows)
    eval_df.to_parquet(DATA_PROCESSED / "od_profile_k_selection.parquet", index=False)
    _, k, km = best
    od["profile_cluster"] = km.labels_
    # 以各群中心的形狀命名
    ref = X.mean(axis=0)   # 全體 OD 的平均分布（不加權，與 K-Means 群中心一致）
    names = {c: profile_label(km.cluster_centers_[c], ref, cfg) for c in range(k)}
    od["profile_label"] = od.profile_cluster.map(names)
    od["profile_label_zh"] = od.profile_label.map(PROFILE_ZH)
    # 個別 OD 也依自身形狀判斷，供模組 07 的「通勤型」判定（與群集標籤並列）
    od["shape_label"] = [profile_label(v, ref, cfg) for v in X]
    # 通勤是「去程早峰、回程晚峰」：把 OD 與反向 OD 的旅次量相加，若合併後呈早晚雙峰，記為通勤型 OD 對
    raw = od.set_index(["entry_ic", "exit_ic"])[hcols].mul(od.set_index(["entry_ic", "exit_ic"]).n_trips, axis=0)
    rev = raw.copy()
    rev.index = rev.index.swaplevel()
    pair = raw.add(rev.reindex(raw.index).fillna(0))
    pv = pair.to_numpy()
    pv = pv / pv.sum(axis=1, keepdims=True)
    od["pair_shape_label"] = [profile_label(v, ref, cfg) for v in pv]
    od["has_reverse"] = rev.reindex(raw.index).notna().all(axis=1).values
    od.to_parquet(DATA_PROCESSED / "od_profiles.parquet", index=False)
    log.info("OD 樣態 K-Means k=%d（Silhouette %.3f）：%s", k, best[0],
             od.groupby("profile_label").n_trips.agg(["size", "sum"]).to_dict())
    return od


# ---------------------------------------------------------------------------
# 3d 貢獻 vs 受益
# ---------------------------------------------------------------------------
def burden_table(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any], group_col: str) -> pd.DataFrame:
    """各族群的旅次占比、尖峰廊道車公里占比、尖峰瓶頸車公里占比、20km 補貼占比與受益–貢獻比。

    - 尖峰廊道車公里：平日早晚尖峰通過廊道門架的代表長度（seg_km）總和
    - 尖峰瓶頸車公里：同上，但只計 bottleneck_ranking 中 slow_share_peak ≥ bottleneck_min_slow_share 的廊道門架
    - 20km 補貼：研究期間所有時段的 free_km_subsidy 總和（現行政策下該旅次因免費里程少付的金額）
    """
    thr = cfg["clustering"].get("bottleneck_min_slow_share", 0.1)
    df = con.execute(f"""
        WITH b AS (
            SELECT gantry_id FROM read_parquet('{P}/bottleneck_ranking.parquet')
            WHERE is_corridor AND slow_share_peak >= {thr}
        ), pv AS (
            SELECT p.trip_id, sum(g.seg_km) AS peak_corridor_vkm,
                   sum(g.seg_km) FILTER (WHERE p.gantry_id IN (SELECT gantry_id FROM b)) AS peak_bottleneck_vkm
            FROM read_parquet('{P}/trip_passes.parquet') p
            JOIN read_parquet('{P}/gantries.parquet') g USING (gantry_id)
            JOIN read_parquet('{P}/calendar.parquet') cal ON cal.date = CAST(p.pass_ts AS DATE)
            WHERE cal.is_weekday
              AND ((hour(p.pass_ts) * 60 + minute(p.pass_ts)) BETWEEN {_m(cfg['time_windows']['morning_peak'][0])}
                                                               AND {_m(cfg['time_windows']['morning_peak'][1]) - 1}
                OR (hour(p.pass_ts) * 60 + minute(p.pass_ts)) BETWEEN {_m(cfg['time_windows']['evening_peak'][0])}
                                                               AND {_m(cfg['time_windows']['evening_peak'][1]) - 1})
            GROUP BY p.trip_id
        )
        SELECT c.{group_col} AS grp, count(*) AS trips,
               sum(coalesce(pv.peak_corridor_vkm, 0)) AS peak_corridor_vkm,
               sum(coalesce(pv.peak_bottleneck_vkm, 0)) AS peak_bottleneck_vkm,
               sum(t.free_km_subsidy) AS subsidy, sum(t.toll_current) AS toll,
               avg(t.trip_length) AS mean_length
        FROM read_parquet('{P}/corridor_trips.parquet') t
        JOIN read_parquet('{P}/trip_clusters.parquet') c USING (trip_id)
        LEFT JOIN pv USING (trip_id)
        GROUP BY ALL
    """).df()
    for col in ("trips", "peak_corridor_vkm", "peak_bottleneck_vkm", "subsidy", "toll"):
        df[f"{col}_share"] = df[col] / df[col].sum()
    df["benefit_contribution_ratio"] = df.subsidy_share / df.peak_bottleneck_vkm_share.replace(0, np.nan)
    df["benefit_contribution_ratio_corridor"] = df.subsidy_share / df.peak_corridor_vkm_share.replace(0, np.nan)
    df["group_type"] = group_col
    return df


def _m(x: str) -> int:
    h, m = x.split(":")
    return int(h) * 60 + int(m)


def describe_clusters(con: duckdb.DuckDBPyConnection, cfg: dict[str, Any]) -> pd.DataFrame:
    """每個 3b 群集的輪廓：長度、時段、車種、平日比例等，並自動產生中文名稱。"""
    prof = con.execute(f"""
        SELECT c.cluster_id, count(*) AS trips, median(t.trip_length) AS median_length,
               avg(t.trip_length) AS mean_length,
               avg((t.period IN ('am_peak', 'pm_peak'))::INT) AS peak_share,
               avg((t.period = 'am_peak')::INT) AS am_share, avg((t.period = 'pm_peak')::INT) AS pm_share,
               avg(t.is_weekday::INT) AS weekday_share,
               avg((t.vehicle_type IN ({', '.join(str(v) for v in cfg['segments']['freight_vehicle_types'])}))::INT) AS freight_share,
               avg((t.vehicle_type IN (31, 32))::INT) AS small_share,
               median(t.corridor_travel_sec) AS median_corridor_sec, avg(t.corridor_km) AS mean_corridor_km,
               avg(hour(t.corridor_enter_ts) + minute(t.corridor_enter_ts) / 60.0) AS mean_hour,
               mode(hour(t.corridor_enter_ts)) AS mode_hour
        FROM read_parquet('{P}/trip_clusters.parquet') c
        JOIN read_parquet('{P}/corridor_trips.parquet') t USING (trip_id)
        GROUP BY 1 ORDER BY 1
    """).df()
    s = cfg["segments"]
    corridor_total = max(abs(d[0]["km"] - d[-1]["km"]) for d in cfg["gantries"].values())

    def name(r: pd.Series) -> str:
        length = ("短程" if r.median_length < s["short_km"] else
                  "中程" if r.median_length <= s["medium_km"] else "長途")
        vehicle = "貨運" if r.freight_share > 0.5 else ("大型車" if r.small_share < 0.5 else "")
        day = "平日" if r.weekday_share > 0.85 else ("假日" if r.weekday_share < 0.3 else "")
        if 0 <= r.mode_hour < 5 or r.mode_hour >= 22:
            tod = "夜間"
        elif r.am_share > r.pm_share or r.mode_hour < 12:
            tod = "上午"
        else:
            tod = "下午晚間"
        use = "跨廊道" if r.mean_corridor_km >= 0.6 * corridor_total else "局部"
        return f"{day}{tod}{length}{vehicle}・{use}（尖峰占 {r.peak_share:.0%}）"

    prof["name_zh"] = prof.apply(name, axis=1)
    # 名稱重複時加上編號
    dup = prof.name_zh.duplicated(keep=False)
    prof.loc[dup, "name_zh"] = prof.loc[dup, "name_zh"] + "（群" + prof.loc[dup, "cluster_id"].astype(str) + "）"
    return prof


# ---------------------------------------------------------------------------
# 圖表
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------
def main() -> None:
    cfg = load_config()
    con = duckdb.connect()
    con.execute(f"SET temp_directory = '{P}/_duckdb_tmp'")
    t0 = time.time()

    # 3a + 3b
    assigned, best_k = fit_trip_clusters(con, cfg)
    con.register("assigned", assigned)
    con.execute(f"""
        COPY (
            SELECT t.trip_id, {segment_sql(cfg, 't.trip_length', 't.vehicle_type')} AS rule_segment, a.cluster_id
            FROM read_parquet('{P}/corridor_trips.parquet') t JOIN assigned a USING (trip_id)
            ORDER BY t.trip_id
        ) TO '{P}/trip_clusters.parquet' (FORMAT parquet, COMPRESSION zstd)
    """)
    con.unregister("assigned")
    del assigned

    prof = describe_clusters(con, cfg)
    cluster_names = dict(zip(prof.cluster_id.astype(str), prof.name_zh))

    # 3d 交叉表與 ARI（抽樣 200 萬筆計算 ARI，避免記憶體負擔）
    xt = con.execute(f"""
        SELECT rule_segment, cluster_id, count(*) AS trips FROM read_parquet('{P}/trip_clusters.parquet')
        GROUP BY ALL ORDER BY ALL
    """).df()
    smp = con.execute(f"SELECT rule_segment, cluster_id FROM read_parquet('{P}/trip_clusters.parquet') "
                      f"USING SAMPLE 2000000 ROWS (reservoir, 42)").df()
    ari = adjusted_rand_score(smp.rule_segment, smp.cluster_id)
    log.info("規則分群 vs K-Prototypes ARI = %.3f", ari)

    burden = pd.concat([burden_table(con, cfg, "rule_segment"), burden_table(con, cfg, "cluster_id")])
    burden["grp"] = burden.grp.astype(str)
    burden["label"] = np.where(burden.group_type == "rule_segment", burden.grp.map(SEGMENT_ZH),
                               burden.grp.map(cluster_names))
    burden.to_parquet(DATA_PROCESSED / "group_burden.parquet", index=False)

    # 3c
    od = od_profiles(con, cfg)

    ksel = pd.read_parquet(DATA_PROCESSED / "cluster_k_selection.parquet")
    summary = {
        "k_selection": ksel.round(4).to_dict("records"), "chosen_k": best_k,
        "clusters": prof.round(4).to_dict("records"),
        "rule_vs_cluster_crosstab": xt.to_dict("records"), "ari_rule_vs_cluster": round(float(ari), 4),
        "burden": burden.drop(columns=["group_type"]).round(4).to_dict("records"),
        "od_profiles": od.groupby("profile_label_zh").agg(n_od=("n_trips", "size"), trips=("n_trips", "sum"))
                         .reset_index().to_dict("records"),
        "od_profile_k_selection": pd.read_parquet(DATA_PROCESSED / "od_profile_k_selection.parquet")
                                    .round(4).to_dict("records"),
    }
    (DATA_PROCESSED / "cluster_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    save_fig(figures.burden_figure(burden[burden.group_type == "rule_segment"], {},
                           "規則分群：造成的尖峰瓶頸壅塞 vs 享有的 20km 補貼"),
             FIGURES / "03_burden_rule.html")
    save_fig(figures.burden_figure(burden[burden.group_type == "cluster_id"], {},
                           "K-Prototypes 群集：造成的尖峰瓶頸壅塞 vs 享有的 20km 補貼"),
             FIGURES / "03_burden_cluster.html")
    save_fig(figures.profile_figure(od), FIGURES / "03_od_profiles.html")
    save_fig(figures.k_selection_figure(ksel), FIGURES / "03_k_selection.html")
    log.info("完成（%.0f 秒）", time.time() - t0)


if __name__ == "__main__":
    main()
