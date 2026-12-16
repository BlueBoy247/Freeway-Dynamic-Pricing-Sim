"""模組 07 simulate() 的單元測試：現行政策下必須等於基準（零變動）。

需先執行 01–07 產生 data/processed/ 的模擬輸入；若缺少則略過。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import DATA_PROCESSED, import_module_file  # noqa: E402

pytestmark = pytest.mark.skipif(not (DATA_PROCESSED / "sim_cells.parquet").exists(),
                                reason="尚未產生模擬輸入（請先執行 src/07_pricing_sim.py）")


@pytest.fixture(scope="module")
def sim():
    m = import_module_file("07_pricing_sim.py")
    return m, m.load_sim_data()


def test_current_policy_is_zero_change(sim) -> None:
    m, sd = sim
    r = m.simulate(m.PolicyParams.from_config(sd.cfg), sd)
    s = r["summary"]
    for key in ("peak_trip_change", "peak_delay_saving_veh_hr", "shifted", "to_transit", "to_surface",
                "cancelled", "induced", "co2_net_change_kg", "revenue_change", "ccb_total"):
        assert s[key] == pytest.approx(0.0, abs=1e-6), key
    assert s["trips1"] == pytest.approx(s["trips0"])
    assert s["peak_speed1"] == pytest.approx(s["peak_speed0"])
    gb = r["gantry_bins"]
    np.testing.assert_allclose(gb["speed1"], gb["speed0"])
    np.testing.assert_allclose(gb["flow1"], gb["flow0"])
    assert np.allclose(r["cells"].d_toll, 0)


def test_default_params_equal_current(sim) -> None:
    """不給參數時即為現行政策。"""
    m, sd = sim
    assert m.simulate(sd=sd)["summary"]["revenue_change"] == pytest.approx(0.0, abs=1e-6)


def test_removing_free_km_reduces_short_trips_and_raises_revenue(sim) -> None:
    m, sd = sim
    r = m.simulate(m.PolicyParams.from_config(sd.cfg, free_km_threshold=0.0), sd)
    seg = r["by_segment"].set_index("segment")
    assert seg.loc["short", "trip_change"] < seg.loc["long", "trip_change"] <= 0
    assert r["summary"]["revenue_change"] > 0
    assert r["summary"]["peak_delay_saving_veh_hr"] > 0


def test_peak_pricing_conserves_trips(sim) -> None:
    """尖峰加價：減少的尖峰旅次 = 轉移 + 改搭 + 改道 + 取消（離峰無變動時）。"""
    m, sd = sim
    r = m.simulate(m.PolicyParams.from_config(sd.cfg, peak_multiplier=1.5), sd)
    s = r["summary"]
    lost = s["peak_trips0"] - s["peak_trips1"]
    assert lost > 0
    assert s["shifted"] + s["to_transit"] + s["to_surface"] + s["cancelled"] == pytest.approx(lost, rel=1e-9)
    assert s["induced"] == pytest.approx(0.0, abs=1e-9)


def test_queue_model_baseline_and_direction(sim) -> None:
    """排隊模型：現行政策下排隊不變；需求全面減少時排隊延滯下降。"""
    m, sd = sim
    if not sd.queues:
        pytest.skip("尚未產生排隊模型輸入（請先執行 src/02_bottleneck_diagnosis.py）")
    qd = sd.queues[0]
    base = m.run_queue(qd, np.ones(m.N_BINS))
    np.testing.assert_allclose(base["Q1"], qd.Q, atol=1e-6)
    np.testing.assert_allclose(base["D1"], qd.D, atol=1e-6)
    less = m.run_queue(qd, np.full(m.N_BINS, 0.98))
    assert less["Q1"].sum() < qd.Q.sum()
    assert (less["Q1"] >= 0).all()
    r = m.simulate(m.PolicyParams.from_config(sd.cfg, free_km_threshold=0.0), sd)
    assert r["summary"]["queue_delay_saving_pcu_hr"] > 0
