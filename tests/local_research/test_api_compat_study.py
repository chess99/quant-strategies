import importlib.util
from pathlib import Path

import pandas as pd


PATH = (
    Path(__file__).resolve().parents[2]
    / "studies"
    / "joinquant-api-compat-validation"
    / "run_validation.py"
)
SPEC = importlib.util.spec_from_file_location("api_compat_validation", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FakeAPI:
    def get_price(self, *args, **kwargs):
        return pd.DataFrame({"close": range(1, 61)})

    def history(self, *args, **kwargs):
        return pd.DataFrame(
            {
                "510300.XSHG": [1.0, 1.1],
                "510500.XSHG": [1.0, 1.2],
                "513100.XSHG": [1.0, 0.9],
                "518880.XSHG": [1.0, 1.05],
            }
        )


def test_price_and_etf_logic_only_depend_on_compat_api():
    timing = MODULE.index_timing_logic(FakeAPI())
    ranking = MODULE.etf_rotation_logic(FakeAPI())

    assert timing["observations"] == 60
    assert timing["risk_on"]
    assert ranking.loc[0, "symbol"] == "510500.XSHG"


def test_validation_same_output_updates_without_source_snapshot_or_private_paths(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    output = tmp_path / "validation"
    source = tmp_path / "run_validation.py"
    source.write_text("# local validation fixture\n", encoding="utf-8")
    monkeypatch.setattr(MODULE, "ROOT", tmp_path)
    monkeypatch.setattr(MODULE, "__file__", str(source))
    provenance = {"quality_grade": "B", "data_version": "test-v1",
                  "provider": "public-data", "provider_uri": "/private/example/cache"}
    api = SimpleNamespace(last_query_provenance=provenance)
    monkeypatch.setattr(MODULE, "parse_args", lambda: SimpleNamespace(run_id="migration", output=output))
    monkeypatch.setattr(MODULE, "ResearchDataStore", lambda: object())
    monkeypatch.setattr(MODULE, "CompositeDailyBarSource", lambda *args: object())
    monkeypatch.setattr(MODULE, "QlibDailyBarSource", lambda: object())
    monkeypatch.setattr(MODULE, "PartitionedDailyBarSource", lambda *args: object())
    monkeypatch.setattr(MODULE, "LocalDataPortal", lambda *args: object())
    monkeypatch.setattr(MODULE, "JoinQuantCompat", lambda *args: api)
    monkeypatch.setattr(MODULE, "index_timing_logic", lambda api: {
        "observations": 60, "last_close": 100, "ma20": 90, "risk_on": True})
    monkeypatch.setattr(MODULE, "etf_rotation_logic", lambda api: pd.DataFrame({
        "symbol": ["a", "b", "c", "d"], "momentum_20d": [.4, .3, .2, .1]}))
    fundamentals = pd.DataFrame({"jq_symbol": ["a", "b", "c", "d"],
        "notice_date": pd.to_datetime(["2026-06-01"] * 4), "roe": [.4, .3, .2, .1]})
    fundamentals.attrs["strategy_provenance"] = {"fundamentals": provenance, "market_state": provenance}
    monkeypatch.setattr(MODULE, "fundamental_quality_logic", lambda api: fundamentals)

    assert MODULE.main() == 0
    assert MODULE.main() == 0
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["source"]["kind"] == "local-reference"
    assert "private/example" not in json.dumps(manifest)
    assert not (output / "source.py").exists()
