"""模組 00 的單元測試（不需連網）。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
_spec = importlib.util.spec_from_file_location("fetch_data", SRC / "00_fetch_data.py")
fetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch)


def test_parse_km() -> None:
    assert fetch.parse_km("84K+500") == 84.5
    assert fetch.parse_km("61k+600") == 61.6
    assert fetch.parse_km("75k+0") == 75.0
    assert fetch.parse_km("") is None
    assert fetch.parse_km("abc") is None


def test_parse_event_snapshot() -> None:
    xml = """<LiveEventList><UpdateTime>2026-11-10T08:00:43+08:00</UpdateTime><LiveEvents>
      <LiveEvent><EventID>E1</EventID><EventTitle>交通事故</EventTitle>
        <Positions>POINT(121.02 24.87)</Positions>
        <Location><FreeExpressHighway><Road>國道一號</Road><Direction>南向</Direction>
          <StartKM>84K+500</StartKM><EndKM>86K+200</EndKM></FreeExpressHighway></Location>
        <Impact><Severity>2</Severity><BlockedLanes>1</BlockedLanes></Impact>
      </LiveEvent></LiveEvents></LiveEventList>""".encode()
    snap_time, events = fetch.parse_event_snapshot(xml, "fallback")
    assert snap_time == "2026-11-10T08:00:43+08:00"
    assert len(events) == 1
    ev = events[0]
    assert ev["event_id"] == "E1"
    assert ev["start_km"] == 84.5 and ev["end_km"] == 86.2
    assert (ev["lon"], ev["lat"]) == (121.02, 24.87)
    assert ev["severity"] == "2"


def test_m06a_query_filters_corridor() -> None:
    cfg = {"gantries": {"northbound": [{"id": "01F0750N"}], "southbound": [{"id": "01F0750S"}]},
           "fetch": {"keep_gantry_prefixes": ["01F"]}}
    sql = fetch.build_tdcs_query("M06A", [Path("a.csv")], cfg)
    assert "regexp_matches(TripInformation, '01F0750N|01F0750S')" in sql
