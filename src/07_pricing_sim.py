"""模組 7：以價制量與公平性模擬引擎。

分兩段：
1. 預先計算（python src/07_pricing_sim.py）：把平日的廊道旅次彙總為「需求格」
   （入口 × 出口交流道 × 車種 × 15 分鐘進入廊道時段），以及每格在各廊道門架、各 15 分鐘的通過量，
   存成 sim_cells.parquet、sim_cell_gantry.parquet、sim_gantry_base.parquet；
   再跑五組預設情境與敏感度分析，存成 scenarios.parquet、sensitivity.parquet。
2. 即時模擬：simulate(params) -> dict 為純函式，app.py 拖動滑桿時呼叫（向量化，約 1 秒內）。

模型（皆以「平均一個平日」為單位）：
- 通行費：toll = 費率 × 倍數 × max(0, min(L,200) − 免費里程) + 長途費率 × 倍數 × max(0, L − 200)；
  倍數在尖峰時段為 peak_multiplier、其他時段為 offpeak_discount，只對 apply_vehicle_classes 適用
- 一般化成本 GC = toll + 油耗成本 × L + VOT × T（T 為觀測的旅次旅行時間）
- 需求反應（固定彈性）：Q1 = Q0 · (GC1 / GC0)^ε，ε 依族群（短程有／無替代、中程、長途、貨運）
- 尖峰減少的旅次依 response_split 分為：轉移至肩峰（前後 shoulder_minutes 內平均分配）、
  改道或改搭大眾運輸（其中改搭比例 = A_od，其餘改走平面道路）、取消
- 車速：各門架 × 15 分鐘，t_new = t_obs × BPR(v_new/c) / BPR(v_obs/c)（模組 02 的參數），
  即以觀測車速為基準的增量法，現行政策下必然等於觀測值
- 瓶頸路段（config queue_model，預設新竹交流道北上匯入瓶頸）改用點排隊模型取代 BPR：
  以模組 02 反推的每日 × 5 分鐘到達量 λ 乘上疏解門架的需求比例，逐日前推
  Q' ← max(0, Q' + λ' − cap)；基準有排隊時 cap = 觀測疏解量（含容量下降），否則 cap = max(觀測量, 容量)，
  現行政策下 Q' 必然等於觀測 Q。每車延滯變化 ΔW = ΣQ'/ΣD' − ΣQ/ΣD（Little 定律）加到排隊路段的門架上
- 減碳：VKT × EF(速度, 車種)；改道至平面道路的旅次以 surface_speed_kmh 的 EF 計算增加量，另列
- 公平：每趟 ΔToll、各族群負擔、受困通勤族負擔 CCB_od = Σ ΔToll × (1 − A_od)（通勤型 OD 的尖峰旅次）
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from common import DATA_PROCESSED, load_config, setup_logging, sql_path

P = sql_path(DATA_PROCESSED)
BIN_MIN = 15
N_BINS = 24 * 60 // BIN_MIN
VCLASS = {"31": "small", "32": "small", "41": "large", "42": "large", "5": "trailer"}


@dataclass(frozen=True)
class PolicyParams:
    """政策與行為參數。預設值 = 現行政策（模擬結果應與基準相同）。"""
    free_km_threshold: float = 20.0
    peak_multiplier: float = 1.0
    offpeak_discount: float = 1.0
    peak_windows: tuple[tuple[str, str], ...] = (("06:30", "09:30"), ("16:30", "19:30"))
    apply_vehicle_classes: tuple[str, ...] = ("small", "large", "trailer")
    elasticity_scale: float = 1.0          # 敏感度分析：彈性 × 此倍數
    vot_scale: float = 1.0                 # 敏感度分析：時間價值 × 此倍數
    shift_scale: float = 1.0               # 敏感度分析：「轉移至肩峰」比例 × 此倍數（其餘依比例改道／取消）
    elasticity_overrides: tuple[tuple[str, float], ...] = ()   # (族群, 彈性) 覆寫 config 值
    use_queue_model: bool = True           # 瓶頸路段以點排隊模型取代 BPR（需有模組 02 的 queue_inputs）

    @staticmethod
    def from_config(cfg: dict[str, Any], **kw: Any) -> "PolicyParams":
        tw = cfg["time_windows"]
        base = PolicyParams(free_km_threshold=cfg["pricing_baseline"]["free_km"],
                            peak_windows=(tuple(tw["morning_peak"]), tuple(tw["evening_peak"])),
                            use_queue_model=bool(cfg.get("queue_model", {}).get("enabled", False)))
        return replace(base, **kw)


# ---------------------------------------------------------------------------
# 預先計算
# ---------------------------------------------------------------------------
def build_cells(cfg: dict[str, Any]) -> None:
    """彙總平日旅次為需求格與門架通過量（每平日平均）。"""
    con = duckdb.connect()
    n_days = con.execute(f"SELECT count(*) FROM read_parquet('{P}/calendar.parquet') WHERE is_weekday").fetchall()[0][0]
    tod = f"(hour(t.corridor_enter_ts) * 60 + minute(t.corridor_enter_ts)) // {BIN_MIN}"
    con.execute(f"""
        CREATE TEMP TABLE wt AS
        SELECT t.trip_id, t.entry_ic, t.exit_ic, t.vehicle_type, {tod} AS bin, t.trip_length,
               epoch(t.t_dest - t.t_origin) AS T_sec
        FROM read_parquet('{P}/corridor_trips.parquet') t
        JOIN read_parquet('{P}/calendar.parquet') c ON c.date = CAST(t.corridor_enter_ts AS DATE)
        WHERE c.is_weekday AND t.entry_ic IS NOT NULL AND t.exit_ic IS NOT NULL
    """)
    cells = con.execute(f"""
        SELECT row_number() OVER (ORDER BY entry_ic, exit_ic, vehicle_type, bin) - 1 AS cell_id,
               entry_ic, exit_ic, vehicle_type, bin, count(*) / {n_days}::DOUBLE AS trips,
               avg(trip_length) AS L, median(T_sec) AS T_sec
        FROM wt GROUP BY entry_ic, exit_ic, vehicle_type, bin
    """).df()
    con.register("cells", cells)
    cg = con.execute(f"""
        SELECT c.cell_id, p.gantry_id,
               (hour(p.pass_ts) * 60 + minute(p.pass_ts)) // {BIN_MIN} AS pass_bin,
               count(*) / {n_days}::DOUBLE AS passes
        FROM wt JOIN read_parquet('{P}/trip_passes.parquet') p USING (trip_id)
        JOIN cells c ON c.entry_ic = wt.entry_ic AND c.exit_ic = wt.exit_ic
                    AND c.vehicle_type = wt.vehicle_type AND c.bin = wt.bin
        GROUP BY ALL
    """).df()
    # 門架 × 15 分鐘的觀測車速（平日平均）與流量
    gb = con.execute(f"""
        SELECT b.gantry_id, (hour(ts) * 60 + minute(ts)) // {BIN_MIN} AS bin,
               avg(speed_median) AS speed_obs, sum(pcu) / {n_days}::DOUBLE * (60 / {BIN_MIN}) AS pcu_hr_m03a
        FROM read_parquet('{P}/bottleneck_ts.parquet') b
        JOIN read_parquet('{P}/gantries.parquet') g USING (gantry_id)
        WHERE g.is_corridor AND period IN ('am_peak', 'pm_peak', 'offpeak')
        GROUP BY ALL
    """).df()
    cells.to_parquet(DATA_PROCESSED / "sim_cells.parquet", index=False)
    cg.to_parquet(DATA_PROCESSED / "sim_cell_gantry.parquet", index=False)
    gb.to_parquet(DATA_PROCESSED / "sim_gantry_base.parquet", index=False)


@dataclass
class SimData:
    """模擬所需的陣列（載入一次後重複使用；字串欄位轉為 numpy，避免每次模擬重複轉換）。"""
    cells: pd.DataFrame              # 需求格（含族群標籤，輸出明細用）
    a: dict[str, np.ndarray]         # 需求格的數值陣列
    g: dict[str, np.ndarray]         # 需求格 × 門架 × 時段的陣列
    gantry_ids: list[str]
    speed_obs: np.ndarray            # (G, N_BINS) 觀測平均車速
    seg_km: np.ndarray               # (G,)
    bpr: dict[str, np.ndarray]       # alpha, beta, cap
    ef_table: np.ndarray             # (3 車種, 速度分級) 排放係數
    ef_bins: np.ndarray
    pcu_vc: np.ndarray               # (3,) 各車種類別的 PCU
    group_codes: tuple[np.ndarray, np.ndarray]   # （彈性族群名稱, 每格的族群代碼）
    veh0: np.ndarray                 # (G, N_BINS, 3) 基準的每時段通過車次
    queues: list["QueueData"] = field(default_factory=list)
    cfg: dict[str, Any] = field(repr=False, default_factory=dict)


@dataclass
class QueueData:
    """一個瓶頸的點排隊模型輸入（模組 02 的 queue_inputs；陣列皆為 (天數, 288) 的 5 分鐘量，單位 PCU）。"""
    name: str
    head: int                        # 疏解門架在 gantry_ids 的索引
    sec_idx: np.ndarray              # 排隊路段門架的索引
    sec_free_sec: np.ndarray         # 各排隊路段門架的自由流旅行時間（秒，以門架代表長度計）
    sec_weight: np.ndarray           # (len(sec), N_BINS) 延滯變化分配到各門架的比例
    D: np.ndarray
    Q: np.ndarray
    lam: np.ndarray
    cap: np.ndarray


VC_CODES = {"small": 0, "large": 1, "trailer": 2}


@lru_cache(maxsize=1)
def load_sim_data() -> SimData:
    """載入預先計算的需求格、OD 可及性、族群標籤與 BPR 參數。"""
    cfg = load_config()
    cells = pd.read_parquet(DATA_PROCESSED / "sim_cells.parquet")
    cg = pd.read_parquet(DATA_PROCESSED / "sim_cell_gantry.parquet")
    gb = pd.read_parquet(DATA_PROCESSED / "sim_gantry_base.parquet")
    params = json.loads((DATA_PROCESSED / "speed_flow_params.json").read_text(encoding="utf-8"))
    pb, gc, seg = cfg["pricing_baseline"], cfg["generalized_cost"], cfg["segments"]

    # 可及性與通勤型判定
    acc_path = DATA_PROCESSED / "od_accessibility.parquet"
    if acc_path.exists():
        acc = pd.read_parquet(acc_path)[["entry_ic", "exit_ic", "A_od"]]
        cells = cells.merge(acc, on=["entry_ic", "exit_ic"], how="left")
    else:
        cells["A_od"] = np.nan
    cells["A_od"] = cells.A_od.fillna(0.0)
    prof_path = DATA_PROCESSED / "od_profiles.parquet"
    prof = (pd.read_parquet(prof_path) if prof_path.exists() else pd.DataFrame())
    prof = prof.reindex(columns=["entry_ic", "exit_ic", "pair_shape_label"])
    cells = cells.merge(prof, on=["entry_ic", "exit_ic"], how="left")
    # 通勤型：OD 與反向 OD 合併後呈早晚雙峰（模組 03c）
    cells["is_commute_od"] = cells.pair_shape_label.eq("commute_bimodal").fillna(False).astype(bool)
    cells = cells.sort_values("cell_id").reset_index(drop=True)
    assert (cells.cell_id.values == np.arange(len(cells))).all()

    vt = cells.vehicle_type.astype(str)
    cells["vclass"] = vt.map(pb["vehicle_class_map"])
    freight = cells.vehicle_type.isin(seg["freight_vehicle_types"])
    thr = cfg["elasticity"]["transit_access_threshold"]
    cells["segment"] = np.select(
        [freight, cells.L < seg["short_km"], cells.L <= seg["medium_km"]], ["freight", "short", "medium"], "long")
    cells["elastic_group"] = np.select(
        [freight, (cells.segment == "short") & (cells.A_od >= thr), cells.segment == "short",
         cells.segment == "medium"],
        ["freight", "short_commute_with_transit", "short_commute_no_transit", "medium_commute"], "long_distance")
    vclass = cells.vclass.to_numpy(dtype=object)
    a = {
        "L": cells.L.to_numpy(float), "T_h": cells.T_sec.to_numpy(float) / 3600, "q0": cells.trips.to_numpy(float),
        "bin": cells.bin.to_numpy(int), "A": cells.A_od.to_numpy(float),
        "vc": np.array([VC_CODES[v] for v in vclass], dtype=np.int8),
        "pcu": vt.map({k: float(v) for k, v in pb["pcu"].items()}).to_numpy(float),
        "rate": np.array([pb["rates"][v]["standard"] for v in vclass]),
        "long_rate": np.array([pb["rates"][v]["long"] for v in vclass]),
        "fuel": np.array([gc["fuel_cost_ntd_per_km"][v] for v in vclass]),
        "vot": np.array([gc["value_of_time_ntd_per_hr"][v] for v in vclass]),
        "group": cells.elastic_group.to_numpy(dtype=object),
        "segment": cells.segment.to_numpy(dtype=object),
        "commute": cells.is_commute_od.to_numpy(bool),
    }

    gantry_ids = sorted(params)
    gi = {gid: i for i, gid in enumerate(gantry_ids)}
    cg = cg[cg.gantry_id.isin(gi)].reset_index(drop=True)
    seg_km = np.array([params[gid]["seg_km"] for gid in gantry_ids])
    cid = cg.cell_id.to_numpy(int)
    g = {"cid": cid, "gidx": cg.gantry_id.map(gi).to_numpy(int), "pass_bin": cg.pass_bin.to_numpy(int),
         "passes": cg.passes.to_numpy(float)}
    g["per_trip"] = g["passes"] / np.maximum(a["q0"][cid], 1e-12)     # 每趟旅次在此門架時段的通過次數
    g["km"] = seg_km[g["gidx"]]
    g["pass_off"] = g["pass_bin"] - a["bin"][cid]                      # 通過門架相對進入廊道的時段差
    g["pcu"] = a["pcu"][cid]
    g["vc"] = a["vc"][cid]
    # 彙總鍵：門架 × 時段 × 車種（之後的流量、車速、排放都在 G × 96 × 3 的小陣列上計算）
    g["key"] = (g["gidx"] * N_BINS + g["pass_bin"]) * 3 + g["vc"]
    a["corr_km"] = np.bincount(cid, weights=g["per_trip"] * g["km"], minlength=len(cells))   # 每趟的廊道里程

    speed = np.full((len(gantry_ids), N_BINS), np.nan)
    gb = gb[gb.gantry_id.isin(gi)]
    speed[gb.gantry_id.map(gi).to_numpy(int), gb.bin.to_numpy(int)] = gb.speed_obs.to_numpy(float)
    for gid, i in gi.items():   # 缺值以自由流車速補
        speed[i] = np.where(np.isnan(speed[i]), params[gid]["free_speed_kmh"], speed[i])
    # 各車種的 PCU（同一車種類別內的車種 PCU 相同，例如 41、42 皆為 2）
    pcu_vc = np.zeros(3)
    for vt_code, vc_name in pb["vehicle_class_map"].items():
        pcu_vc[VC_CODES[vc_name]] = float(pb["pcu"][vt_code])
    G = len(gantry_ids)
    veh0 = np.bincount(g["key"], weights=g["passes"], minlength=G * N_BINS * 3).reshape(G, N_BINS, 3)
    em = cfg["emissions"]
    ef_table = np.array([em["ef_g_per_km"][v] for v in VC_CODES], dtype=float)
    queues = load_queues(cfg, gi, speed, seg_km,
                         {gid: params[gid]["capacity_pcu_hr"] for gid in gantry_ids})
    return SimData(
        cells=cells, a=a, g=g, gantry_ids=gantry_ids, speed_obs=speed, seg_km=seg_km,
        bpr={k: np.array([params[gid][src] for gid in gantry_ids])
             for k, src in (("alpha", "alpha"), ("beta", "beta"), ("cap", "capacity_pcu_hr"))},
        ef_table=ef_table, ef_bins=np.array(em["speed_bins_kmh"], dtype=float), pcu_vc=pcu_vc, veh0=veh0,
        queues=queues,
        group_codes=tuple(np.unique(a["group"].astype(str), return_inverse=True)),
        cfg=cfg,
    )


def load_queues(cfg: dict[str, Any], gi: dict[str, int], speed: np.ndarray, seg_km: np.ndarray,
                cap_hr: dict[str, float]) -> list[QueueData]:
    """載入模組 02 的點排隊模型輸入；未啟用或缺檔時回傳空清單（模擬器退回全用 BPR）。"""
    qm = cfg.get("queue_model", {})
    q_path, p_path = DATA_PROCESSED / "queue_inputs.parquet", DATA_PROCESSED / "queue_params.json"
    if not qm.get("enabled") or not q_path.exists() or not p_path.exists():
        return []
    qi = pd.read_parquet(q_path)
    qp = json.loads(p_path.read_text(encoding="utf-8"))
    out = []
    for b in qm["bottlenecks"]:
        d = qi[qi.bottleneck == b["name"]].sort_values(["date", "k"])
        if d.empty or b["head_gantry"] not in gi or b["name"] not in qp:
            continue
        n = d.date.nunique()
        D, Q, lam = (d[c].to_numpy(float).reshape(n, 288) for c in ("D", "Q", "lam"))
        q_next = np.concatenate([Q[:, 1:], np.zeros((n, 1))], axis=1)
        # 基準有排隊的時段：容量 = 觀測疏解量（含容量下降）；否則 = max(觀測量, 門架容量)
        cap = np.where((Q > 0) | (q_next > 0), D, np.maximum(D, cap_hr[b["head_gantry"]] / 12))
        secs = [s for s in b["sections"] if s["gantry_id"] in gi]
        idx = np.array([gi[s["gantry_id"]] for s in secs])
        vfree = qp[b["name"]]["free_speed_kmh"]
        vf = np.array([vfree[s["gantry_id"]] for s in secs])
        free_sec = seg_km[idx] / vf * 3600
        # 延滯變化依各門架觀測的超額旅行時間比例分配；某時段皆無延滯時依代表長度分配
        excess = np.maximum(0, seg_km[idx][:, None] / speed[idx] * 3600 - free_sec[:, None])
        tot = excess.sum(axis=0)
        w_len = (seg_km[idx] / seg_km[idx].sum())[:, None]
        weight = np.where(tot > 0, excess / np.where(tot > 0, tot, 1), w_len)
        out.append(QueueData(name=b["name"], head=gi[b["head_gantry"]], sec_idx=idx, sec_free_sec=free_sec,
                             sec_weight=weight, D=D, Q=Q, lam=lam, cap=cap))
    return out


def run_queue(qd: QueueData, ratio15: np.ndarray) -> dict[str, np.ndarray]:
    """逐日前推點排隊：λ' = λ × 需求比例（15 分鐘 → 5 分鐘），Q'_{k+1} = max(0, Q'_k + λ'_k − cap_k)。"""
    lam1 = qd.lam * np.repeat(ratio15, 3)[None, :]
    n, K = lam1.shape
    Q1 = np.zeros((n, K + 1))
    Q1[:, 0] = qd.Q[:, 0]
    for k in range(K):
        Q1[:, k + 1] = np.maximum(0.0, Q1[:, k] + lam1[:, k] - qd.cap[:, k])
    D1 = Q1[:, :-1] + lam1 - Q1[:, 1:]          # 實際疏解量
    return {"lam1": lam1, "Q1": Q1[:, :-1], "D1": D1}


def elasticities(cfg: dict[str, Any]) -> dict[str, float]:
    """各族群彈性：預設為 config 的文獻值；source = did 且模組 05 判定可用時，非貨運族群改用 DID 估計值。"""
    eps = dict(cfg["elasticity"]["by_segment"])
    if cfg["elasticity"].get("source") == "did":
        path = DATA_PROCESSED / "elasticity_estimates.json"
        rec = json.loads(path.read_text(encoding="utf-8")).get("recommended", {}) if path.exists() else {}
        if rec.get("use_did") and rec.get("beta") is not None:
            eps.update({k: float(rec["beta"]) for k in eps if k != "freight"})
    return eps


def _bins_mask(windows: tuple[tuple[str, str], ...]) -> np.ndarray:
    """尖峰時段的 15 分鐘時段遮罩（以時段起點判斷）。"""
    m = np.zeros(N_BINS, bool)
    for a, b in windows:
        ha, ma = (int(x) for x in a.split(":"))
        hb, mb = (int(x) for x in b.split(":"))
        start, end = ha * 60 + ma, hb * 60 + mb
        for k in range(N_BINS):
            if start <= k * BIN_MIN < end:
                m[k] = True
    return m


def _toll(a: dict[str, np.ndarray], free_km: np.ndarray | float, mult: np.ndarray | float,
          long_km: float) -> np.ndarray:
    """通行費：費率 × 倍數 × max(0, min(L,長途門檻) − 免費里程) + 長途費率 × 倍數 × max(0, L − 長途門檻)。"""
    L = a["L"]
    return (a["rate"] * mult * np.maximum(0, np.minimum(L, long_km) - free_km)
            + a["long_rate"] * mult * np.maximum(0, L - long_km))


def _bpr_ratio(v: np.ndarray, sd: SimData) -> np.ndarray:
    """BPR 的 t/t0 = 1 + α (v/c)^β（v: (G, N_BINS) PCU/hr）。"""
    x = v / sd.bpr["cap"][:, None]
    return 1 + sd.bpr["alpha"][:, None] * np.power(x, sd.bpr["beta"][:, None])


def simulate(params: PolicyParams | None = None, sd: SimData | None = None) -> dict[str, Any]:
    """執行一次政策模擬，回傳指標摘要與明細表（皆為平均一個平日）。"""
    sd = sd or load_sim_data()
    cfg = sd.cfg
    p = params or PolicyParams.from_config(cfg)
    a, g = sd.a, sd.g
    pb, ec = cfg["pricing_baseline"], cfg["elasticity"]
    long_km = pb["long_distance_threshold_km"]
    peak_bins = _bins_mask(p.peak_windows)
    is_peak = peak_bins[a["bin"]]
    cid = g["cid"]

    # 1. 通行費與一般化成本
    applies = np.isin(a["vc"], [VC_CODES[v] for v in p.apply_vehicle_classes])
    mult = np.where(applies, np.where(is_peak, p.peak_multiplier, p.offpeak_discount), 1.0)
    free_km = np.where(applies, p.free_km_threshold, pb["free_km"])
    toll0 = _toll(a, pb["free_km"], 1.0, long_km)
    toll1 = _toll(a, free_km, mult, long_km)
    gc0 = toll0 + a["fuel"] * a["L"] + a["vot"] * p.vot_scale * a["T_h"]
    gc1 = gc0 - toll0 + toll1
    eps_map = {**elasticities(cfg), **dict(p.elasticity_overrides)}
    groups = sd.group_codes
    eps = np.array([eps_map[k] for k in groups[0]])[groups[1]] * p.elasticity_scale
    q0 = a["q0"]
    q1 = q0 * np.power(gc1 / gc0, eps)                 # 固定彈性需求
    dq = q1 - q0                                       # < 0：減少；> 0：誘發

    # 2. 減少旅次的去向
    split = dict(ec["response_split"])
    if p.shift_scale != 1.0:
        # 轉移比例改變時，其餘份額依原比例分給改道／改搭與取消（三者合計仍為 1）
        sh = min(1.0, split["shift_to_shoulder"] * p.shift_scale)
        rest = split["mode_or_route_switch"] + split["cancel"]
        split = {"shift_to_shoulder": sh, "mode_or_route_switch": split["mode_or_route_switch"] / rest * (1 - sh),
                 "cancel": split["cancel"] / rest * (1 - sh)}
    lost = np.where(is_peak & (dq < 0), -dq, 0.0)
    shifted = lost * split["shift_to_shoulder"]
    switched = lost * split["mode_or_route_switch"]
    cancelled = lost * split["cancel"]
    # 離峰的減少（如免費里程降低造成）沒有「轉移時段」的選項，按比例分給改道／改搭與取消
    lost_off = np.where(~is_peak & (dq < 0), -dq, 0.0)
    off_share = split["mode_or_route_switch"] + split["cancel"]
    switched = switched + lost_off * split["mode_or_route_switch"] / off_share
    cancelled = cancelled + lost_off * split["cancel"] / off_share
    to_transit = switched * a["A"]                      # 可及性越高，改搭大眾運輸的比例越高
    to_surface = switched - to_transit

    # 3. 門架 × 時段 × 車種的通過車次（基準已預先計算；新情境 = 各需求格的 q1/q0 乘上通過量）
    G = len(sd.gantry_ids)
    size = G * N_BINS * 3
    to_hr = 60 / BIN_MIN
    ratio = np.divide(q1, q0, out=np.ones_like(q0), where=q0 > 0)
    veh0 = sd.veh0
    veh1 = np.bincount(g["key"], weights=ratio[cid] * g["passes"], minlength=size)
    # 轉移到肩峰：各尖峰區間之前、之後各 shoulder_minutes 的時段平均分配（只處理有轉移的列）
    sh_bins = cfg["time_windows"]["shoulder_minutes"] // BIN_MIN
    sh_ratio = np.divide(shifted, q0, out=np.zeros_like(q0), where=q0 > 0)
    if shifted.sum() > 0:
        rows = np.flatnonzero(sh_ratio[cid] > 0)
        w = sh_ratio[cid[rows]] * g["passes"][rows]
        cbin = a["bin"][cid[rows]]
        edges = np.flatnonzero(np.diff(np.r_[0, peak_bins.astype(int), 0]))
        for s0, e0 in zip(edges[::2], edges[1::2]):
            targets = [t for t in list(range(s0 - sh_bins, s0)) + list(range(e0, e0 + sh_bins)) if 0 <= t < N_BINS]
            m = (cbin >= s0) & (cbin < e0)
            if not m.any() or not targets:
                continue
            rm = rows[m]
            for t in targets:
                nb = np.clip(t + g["pass_off"][rm], 0, N_BINS - 1)
                key = (g["gidx"][rm] * N_BINS + nb) * 3 + g["vc"][rm]
                veh1 += np.bincount(key, weights=w[m] / len(targets), minlength=size)
    veh1 = veh1.reshape(G, N_BINS, 3)
    base_flow = (veh0 * sd.pcu_vc).sum(axis=2) * to_hr            # PCU/hr
    new_flow = (veh1 * sd.pcu_vc).sum(axis=2) * to_hr

    # 4. 車速與延滯（以觀測車速為基準的增量 BPR）
    t_obs = sd.seg_km[:, None] / sd.speed_obs * 3600                 # 秒
    t_new = t_obs * _bpr_ratio(new_flow, sd) / _bpr_ratio(base_flow, sd)
    # 4b. 瓶頸路段改用點排隊模型（取代 BPR）
    queue_out = []
    if p.use_queue_model:
        for qd in sd.queues:
            h = qd.head
            r15 = np.divide(new_flow[h], base_flow[h], out=np.ones(N_BINS), where=base_flow[h] > 0)
            res = run_queue(qd, r15)
            to15 = lambda x: x.reshape(x.shape[0], N_BINS, 3).sum(axis=(0, 2))   # noqa: E731
            q0b, q1b, d0b, d1b = to15(qd.Q), to15(res["Q1"]), to15(qd.D), to15(res["D1"])
            # 每車平均延滯（秒）= Σ Q·Δt / Σ D（Little 定律，Δt = 5 分鐘）
            w0 = np.divide(q0b, d0b, out=np.zeros(N_BINS), where=d0b > 0) * 300
            w1 = np.divide(q1b, d1b, out=np.zeros(N_BINS), where=d1b > 0) * 300
            dw = w1 - w0
            for j, gidx in enumerate(qd.sec_idx):
                t_q = t_obs[gidx] + dw * qd.sec_weight[j]
                t_new[gidx] = np.maximum(t_q, np.minimum(qd.sec_free_sec[j], t_obs[gidx]))
            n_days = qd.Q.shape[0]
            queue_out.append({
                "name": qd.name, "gantry_id": sd.gantry_ids[h],
                "delay0_pcu_hr": float(qd.Q.sum() * 5 / 60 / n_days),
                "delay1_pcu_hr": float(res["Q1"].sum() * 5 / 60 / n_days),
                "max_queue0": float(qd.Q.max(axis=1).mean()), "max_queue1": float(res["Q1"].max(axis=1).mean()),
                "queue_bins0": float((qd.Q > 0).sum() / n_days * 5 / 60),
                "queue_bins1": float((res["Q1"] > 1e-9).sum() / n_days * 5 / 60),
                "profile": {"Q0": qd.Q.mean(axis=0), "Q1": res["Q1"].mean(axis=0),
                            "lam0": qd.lam.mean(axis=0), "lam1": res["lam1"].mean(axis=0),
                            "D0": qd.D.mean(axis=0), "D1": res["D1"].mean(axis=0),
                            "w0_sec": w0, "w1_sec": w1},
            })
    speed_new = sd.seg_km[:, None] / t_new * 3600
    p0, p1 = base_flow / to_hr, new_flow / to_hr                     # 每時段 PCU
    pm = np.broadcast_to(peak_bins[None, :], (G, N_BINS))
    peak_vht0 = float((p0 * t_obs)[pm].sum() / 3600)
    peak_vht1 = float((p1 * t_new)[pm].sum() / 3600)
    vkt = lambda v: float((v * sd.seg_km[:, None])[pm].sum())       # noqa: E731
    peak_speed0 = vkt(p0) / max(peak_vht0, 1e-9)
    peak_speed1 = vkt(p1) / max(peak_vht1, 1e-9)
    # 最嚴重瓶頸（基準尖峰車速最低的門架）
    worst = int(np.argmin(np.where(pm, sd.speed_obs, np.inf).min(axis=1)))
    wb = peak_bins
    worst_speed0 = float((p0[worst, wb] * sd.seg_km[worst]).sum() / max((p0[worst, wb] * t_obs[worst, wb]).sum() / 3600, 1e-9))
    worst_speed1 = float((p1[worst, wb] * sd.seg_km[worst]).sum() / max((p1[worst, wb] * t_new[worst, wb]).sum() / 3600, 1e-9))

    # 5. 減碳（kg CO2 / 平日）
    #   (a) 廊道內：門架代表長度 × 通過車次 × EF(該門架時段車速, 車種)
    def corridor_co2(veh: np.ndarray, speed: np.ndarray) -> float:
        ef = np.stack([np.interp(speed, sd.ef_bins, sd.ef_table[k]) for k in range(3)], axis=2)   # (G, N_BINS, 3)
        return float((veh * sd.seg_km[:, None, None] * ef).sum() / 1000)

    co2_corr0 = corridor_co2(veh0, sd.speed_obs)
    co2_corr1 = corridor_co2(veh1, speed_new)
    #   (b) 離開國道的旅次：廊道外國道里程的排放減少；改走平面道路者以 surface_speed 的 EF 計算增加量
    sim_cfg = cfg.get("simulation", {})
    ff, surf = float(sim_cfg.get("freeway_speed_kmh", 90)), float(sim_cfg.get("surface_speed_kmh", 30))
    outside_km = np.maximum(a["L"] - a["corr_km"], 0)
    ef_ff = np.array([np.interp(ff, sd.ef_bins, sd.ef_table[k]) for k in range(3)])
    ef_sf = np.array([np.interp(surf, sd.ef_bins, sd.ef_table[k]) for k in range(3)])
    removed = to_transit + to_surface + cancelled
    co2_outside = float(((np.maximum(dq, 0) - removed) * outside_km * ef_ff[a["vc"]]).sum() / 1000)
    co2_surface = float((to_surface * a["L"] * ef_sf[a["vc"]]).sum() / 1000)

    # 6. 收入與公平
    toll_shift = _toll(a, free_km, np.where(applies, p.offpeak_discount, 1.0), long_km)   # 轉移者改付離峰價
    rev0 = float((toll0 * q0).sum())
    rev1 = float((toll1 * q1).sum() + (toll_shift * shifted).sum())
    d_toll = toll1 - toll0
    commute_peak = a["commute"] & is_peak
    ccb = np.where(commute_peak, np.maximum(d_toll, 0) * q1 * (1 - a["A"]), 0.0)
    cells_out = sd.cells[["cell_id", "entry_ic", "exit_ic", "vehicle_type", "bin", "segment", "elastic_group",
                          "A_od", "is_commute_od", "L"]].assign(
        trips0=q0, trips1=q1, toll0=toll0, toll1=toll1, d_toll=d_toll, is_peak=is_peak, shifted=shifted,
        to_transit=to_transit, to_surface=to_surface, cancelled=cancelled, ccb=ccb)
    cp = cells_out[commute_peak].assign(w_toll=lambda d: d.d_toll * d.trips1)
    ccb_od = (cp.groupby(["entry_ic", "exit_ic"], observed=True)
              .agg(trips=("trips1", "sum"), ccb=("ccb", "sum"), A_od=("A_od", "first"), w_toll=("w_toll", "sum"),
                   L=("L", "mean")).reset_index())
    ccb_od["mean_d_toll"] = ccb_od.w_toll / ccb_od.trips.replace(0, np.nan)
    ccb_od = ccb_od.drop(columns="w_toll").sort_values("ccb", ascending=False)
    seg_df = pd.DataFrame({"segment": a["segment"], "trips0": q0, "trips1": q1, "burden": d_toll * q1,
                           "paid0": toll0 * q0, "paid1": toll1 * q1})
    grp = seg_df.groupby("segment").sum()
    grp["d_toll_per_trip"] = grp.burden / grp.trips1.replace(0, np.nan)
    grp["trip_change"] = grp.trips1 / grp.trips0 - 1

    peak_q0, peak_q1 = q0[is_peak].sum(), q1[is_peak].sum()
    summary = {
        "trips0": float(q0.sum()), "trips1": float(q1.sum() + shifted.sum()),
        "peak_trips0": float(peak_q0), "peak_trips1": float(peak_q1),
        "peak_trip_change": float(peak_q1 / peak_q0 - 1) if peak_q0 else 0.0,
        "shifted": float(shifted.sum()), "to_transit": float(to_transit.sum()),
        "to_surface": float(to_surface.sum()), "cancelled": float(cancelled.sum()),
        "induced": float(np.maximum(dq, 0).sum()),
        "peak_vht0": peak_vht0, "peak_vht1": peak_vht1, "peak_delay_saving_veh_hr": peak_vht0 - peak_vht1,
        "peak_speed0": peak_speed0, "peak_speed1": peak_speed1,
        "worst_gantry": sd.gantry_ids[worst], "worst_peak_speed0": worst_speed0, "worst_peak_speed1": worst_speed1,
        "co2_corridor0_kg": co2_corr0, "co2_corridor1_kg": co2_corr1,
        "co2_freeway_outside_change_kg": co2_outside, "co2_surface_added_kg": co2_surface,
        "co2_net_change_kg": (co2_corr1 - co2_corr0) + co2_outside + co2_surface,
        "revenue0": rev0, "revenue1": rev1, "revenue_change": rev1 - rev0,
        "ccb_total": float(ccb.sum()),
        "use_queue_model": bool(p.use_queue_model and bool(sd.queues)),
    }
    for qo in queue_out[:1]:    # 主要瓶頸的排隊指標（每平日）
        summary.update({"queue_delay0_pcu_hr": qo["delay0_pcu_hr"], "queue_delay1_pcu_hr": qo["delay1_pcu_hr"],
                        "queue_delay_saving_pcu_hr": qo["delay0_pcu_hr"] - qo["delay1_pcu_hr"],
                        "queue_max0_pcu": qo["max_queue0"], "queue_max1_pcu": qo["max_queue1"],
                        "queue_hours0": qo["queue_bins0"], "queue_hours1": qo["queue_bins1"]})
    return {
        "summary": summary, "params": asdict(p),
        "gantry_bins": {"gantry_ids": sd.gantry_ids, "speed0": sd.speed_obs, "speed1": speed_new,
                        "flow0": base_flow, "flow1": new_flow},
        "by_segment": grp.reset_index(), "ccb_od": ccb_od, "cells": cells_out, "queues": queue_out,
    }


# ---------------------------------------------------------------------------
# 預設情境與敏感度
# ---------------------------------------------------------------------------
SCENARIOS: dict[str, dict[str, Any]] = {
    "現行": {},
    "取消免費里程": {"free_km_threshold": 0.0},
    "免費 10 km": {"free_km_threshold": 10.0},
    "尖峰 1.5 倍": {"peak_multiplier": 1.5},
    "尖峰 1.5 倍＋離峰 0.7 倍": {"peak_multiplier": 1.5, "offpeak_discount": 0.7},
}
KEY_METRICS = ["peak_trip_change", "peak_delay_saving_veh_hr", "peak_speed1", "co2_net_change_kg",
               "revenue_change", "ccb_total"]


def run_scenarios(cfg: dict[str, Any], log: Any) -> None:
    sd = load_sim_data()
    rows = []
    for name, kw in SCENARIOS.items():
        r = simulate(PolicyParams.from_config(cfg, **kw), sd)
        # 模型比較：瓶頸路段改用 BPR（不用排隊模型）時的延滯與車速
        rb = simulate(PolicyParams.from_config(cfg, **kw, use_queue_model=False), sd)["summary"]
        rows.append({"scenario": name, **kw, **r["summary"],
                     **{f"{m}_bpr": rb[m] for m in ("peak_delay_saving_veh_hr", "worst_peak_speed1", "peak_speed1",
                                                    "co2_net_change_kg")}})
        log.info("%s：尖峰旅次 %+.1f%%，尖峰延滯節省 %.0f 車·時，尖峰車速 %.1f→%.1f，CO2 %+.0f kg，收入 %+.0f 元",
                 name, 100 * r["summary"]["peak_trip_change"], r["summary"]["peak_delay_saving_veh_hr"],
                 r["summary"]["peak_speed0"], r["summary"]["peak_speed1"], r["summary"]["co2_net_change_kg"],
                 r["summary"]["revenue_change"])
    pd.DataFrame(rows).to_parquet(DATA_PROCESSED / "scenarios.parquet", index=False)

    # 敏感度：以「尖峰 1.5 倍＋離峰 0.7 倍」為中心，彈性 ×0.5/×1.5、VOT ±30%、肩峰轉移比例 ×0.5/×1.5
    # （模組 05 的 05:00 收費斷點未見明顯的提前出發，轉移比例的假設可能偏樂觀）
    center = SCENARIOS["尖峰 1.5 倍＋離峰 0.7 倍"]
    sens = []
    base = simulate(PolicyParams.from_config(cfg, **center), sd)["summary"]
    for label, kw in (("彈性 ×0.5", {"elasticity_scale": 0.5}), ("彈性 ×1.5", {"elasticity_scale": 1.5}),
                      ("時間價值 −30%", {"vot_scale": 0.7}), ("時間價值 +30%", {"vot_scale": 1.3}),
                      ("肩峰轉移比例 ×0.5", {"shift_scale": 0.5}), ("肩峰轉移比例 ×1.5", {"shift_scale": 1.5})):
        r = simulate(PolicyParams.from_config(cfg, **center, **kw), sd)["summary"]
        sens.append({"variation": label, **{m: r[m] for m in KEY_METRICS}, **{f"{m}_center": base[m] for m in KEY_METRICS}})
    pd.DataFrame(sens).to_parquet(DATA_PROCESSED / "sensitivity.parquet", index=False)


def main() -> None:
    log = setup_logging("pricing_sim", DATA_PROCESSED / "pricing_sim.log")
    cfg = load_config()
    t0 = time.time()
    build_cells(cfg)
    log.info("需求格建立完成（%.0f 秒）", time.time() - t0)
    load_sim_data.cache_clear()
    t1 = time.time()
    r = simulate()
    log.info("現行政策模擬耗時 %.2f 秒；摘要：%s", time.time() - t1,
             {k: round(v, 2) if isinstance(v, float) else v for k, v in r["summary"].items()})
    run_scenarios(cfg, log)
    log.info("完成（%.0f 秒）", time.time() - t0)


if __name__ == "__main__":
    main()
