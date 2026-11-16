"""初始输入独立验收：金额、日期、网格污染必须拒绝，不读取真实标签统计。"""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "studies/factor-research/verify_initial_panel.py"
SYMBOL = "SH601985"
TZ = "Asia/Shanghai"
TTM = ("parent_profit_ttm", "net_income_ttm", "revenue_ttm", "operating_profit_ttm", "cogs_ttm")


def module():
    spec = importlib.util.spec_from_file_location("initial_panel_independent_test", PATH)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def sample():
    calendar = pd.bdate_range("2024-04-01", periods=130)
    observed = calendar[[30, 80]]
    batch = observed.tz_localize(TZ) + pd.Timedelta(hours=16)
    decision = observed.tz_localize(TZ) + pd.Timedelta(days=1)
    contract = json.loads((ROOT / "studies/factor-research/evaluation-contract.json").read_text())
    catalog = json.loads((ROOT / "studies/factor-research/catalog.json").read_text())
    definitions = [next(x for x in catalog["factors"] if x["id"] == name)
                   for name in contract["catalog"]["factor_ids"]]
    # 固定合成三组件：50+100-20=130；不调用任何物化/财务构建器。
    components = [
        ("current", "2024-03-31", "2024-04-10", [50., 60., 100., 40., 60.]),
        ("prior_annual", "2023-12-31", "2024-04-01", [100., 120., 1000., 200., 600.]),
        ("prior_same_quarter", "2023-03-31", "2023-04-20", [20., 30., 80., 20., 50.]),
    ]
    values = dict(zip(TTM, [130., 150., 1020., 220., 610.]))
    values.update(gross_profit_ttm=410., total_market_cap=10000.)
    financial, lineage, features, labels = [], [], [], []
    as_of = calendar[-1].tz_localize(TZ) + pd.Timedelta(hours=16)
    action = dict(symbol=SYMBOL, ex_date=calendar[33], record_date=calendar[32],
                  cash_per_share=1., share_multiplier=1.5, share_available_date=calendar[35], source_ref="synthetic")
    for day, visible, decide in zip(observed, batch, decision):
        fin = dict(symbol=SYMBOL, observation_date=day, **values,
                   known_disclosed_period=pd.Timestamp("2024-03-31"),
                   latest_recovered_period=pd.Timestamp("2024-03-31"), decision_at=decide)
        for name in values:
            fin[name + "__status"] = "ok"
            fin[name + "__available_at"] = (visible if name == "total_market_cap" else
                pd.Timestamp("2024-04-10", tz=TZ) + pd.Timedelta(days=1, nanoseconds=-1))
        fin["available_at"] = visible
        financial.append(fin)
        for role, period, public, amounts in components:
            lineage.append(dict(symbol=SYMBOL, observation_date=day, component=role,
                report_period=period, selected_public_date=public,
                selected_available_at=pd.Timestamp(public, tz=TZ) + pd.Timedelta(days=1, nanoseconds=-1),
                selected_report_type="1", source_ann_dates=[public.replace("-", "")],
                source_f_ann_dates=[public.replace("-", "")], source_row_ids=[role], source_refs=["synthetic"],
                revenue_input_field="revenue", field_statuses=json.dumps(dict.fromkeys(TTM, "ok")),
                field_values=json.dumps(dict(zip(TTM, amounts))), evidence_kind="recovered-income-version"))
        lineage.append(dict(symbol=SYMBOL, observation_date=day, component="market_cap",
            report_period=None, selected_public_date=None, selected_available_at=visible,
            selected_report_type=None, source_ann_dates=[], source_f_ann_dates=[],
            source_row_ids=["dated-cap"], source_refs=["synthetic"], revenue_input_field="revenue",
            field_statuses=json.dumps({"total_market_cap": "ok"}),
            field_values=json.dumps({"total_market_cap": 10000.}), evidence_kind="market-cap"))
        for definition in definitions:
            params = definition["parameters"]
            ratio = definition["implementation"]["operator"] == "ratio"
            value = values[params["numerator"]] / values[params["denominator"]] if ratio else 1.
            available = max(fin[params[k] + "__available_at"] for k in ("numerator", "denominator")) if ratio else visible
            features.append(dict(symbol=SYMBOL, forecast_date=day, factor_id=definition["id"],
                factor_version=definition["version"], value=value, available_at=available,
                decision_at=decide, feature_status="ok", feature_eligible=True))
        for horizon in (5, 20, 60):
            location = calendar.get_loc(day)
            start = calendar[location + 1].tz_localize(TZ) + pd.Timedelta(hours=9, minutes=30)
            end = (calendar[location + 1 + horizon].tz_localize(TZ) + pd.Timedelta(hours=9, minutes=30)
                   if location + 1 + horizon < len(calendar) else pd.NaT)
            matured = pd.notna(end) and end < as_of
            has_action = day == observed[0]
            labels.append(dict(symbol=SYMBOL, forecast_date=day, horizon=horizon, decision_at=decide,
                label_start=start, label_end=end, as_of=as_of, matured=bool(matured),
                status="ok" if matured else "not_matured", reason_codes=[] if matured else ["insufficient_future_calendar"],
                entry_price=10. if matured else np.nan, exit_price=10. if matured else np.nan,
                ending_shares=(1.5 if has_action else 1.) if matured else np.nan,
                gross_cash_entitlement=(1. if has_action else 0.) if matured else np.nan,
                gross_return=(.6 if has_action else 0.) if matured else np.nan,
                locked_shares_at_exit=0. if matured else np.nan,
                unknown_availability_shares=0. if matured else np.nan,
                exit_tradability="price_only" if matured else "not_evaluated",
                conditional_check="not_applicable" if matured else "not_evaluated"))
    context = pd.DataFrame(dict(symbol=SYMBOL, forecast_date=observed, decision_at=decision,
        instrument_scope="ordinary_a_share", ordinary_a_share=True, historical_member=True,
        cohort_eligible=True, common16_feature_eligible=True, total_market_cap=10000.))
    frames = dict(features=pd.DataFrame(features), labels=pd.DataFrame(labels), context=context,
                  financial=pd.DataFrame(financial), financial_lineage=pd.DataFrame(lineage))
    kwargs = dict(symbol=SYMBOL, observed=observed, definitions=definitions, calendar=calendar,
                  as_of=as_of, raw_opens=pd.Series(10., index=calendar),
                  events=dict(actions=[action], unresolved=[], lifecycle=[]))
    return frames, kwargs


def test_independent_three_component_ratios_and_gross_nonreinvested_wealth():
    frames, kwargs = sample()
    result = module().validate_frames(frames, **kwargs)
    assert result["label_wealth_checks"] == 5
    assert result["financial_ttm_checks"] == 12
    assert result["ratio_checks"] == 12
    assert result["label_status_counts"]["60"]["not_matured"] == 1


@pytest.mark.parametrize("damage", ["feature_amount", "feature_date", "feature_grid", "label_amount",
    "label_date", "label_maturity", "financial_amount", "financial_date", "financial_stale",
    "lineage_amount", "identity", "label_raw_price", "primitive_premature", "financial_future_period"])
def test_rejects_tampered_amount_date_grid_and_identity(damage):
    frames, kwargs = sample()
    if damage == "feature_amount":
        key = frames["features"].factor_id.eq("earnings_yield_ttm")
        frames["features"].loc[key, "value"] += .01
    elif damage == "feature_date":
        frames["features"].loc[0, "available_at"] = kwargs["as_of"] + pd.Timedelta(days=1)
    elif damage == "feature_grid":
        frames["features"] = frames["features"].iloc[:-1]
    elif damage == "label_amount":
        frames["labels"].loc[0, "gross_return"] += .01
    elif damage == "label_date":
        frames["labels"].loc[0, "label_end"] += pd.Timedelta(days=1)
    elif damage == "label_maturity":
        frames["labels"].loc[0, "matured"] = False
    elif damage == "financial_amount":
        frames["financial"].loc[0, "parent_profit_ttm"] += .01
    elif damage == "financial_date":
        frames["financial"].loc[0, "parent_profit_ttm__available_at"] += pd.Timedelta(days=1)
    elif damage == "financial_stale":
        frames["financial"].loc[0, "known_disclosed_period"] = pd.Timestamp("2024-06-30")
    elif damage == "lineage_amount":
        values = json.loads(frames["financial_lineage"].loc[0, "field_values"])
        values["parent_profit_ttm"] += .01
        frames["financial_lineage"].loc[0, "field_values"] = json.dumps(values)
    elif damage == "identity":
        frames["labels"].loc[0, "symbol"] = "SH600519"
    elif damage == "primitive_premature":
        frames["features"].loc[0, "available_at"] = pd.Timestamp("1970-01-01", tz=TZ)
    elif damage == "financial_future_period":
        frames["financial"][["known_disclosed_period", "latest_recovered_period"]] = pd.Timestamp("2025-03-31")
        for role, period in (("current", "2025-03-31"), ("prior_annual", "2024-12-31"), ("prior_same_quarter", "2024-03-31")):
            frames["financial_lineage"].loc[frames["financial_lineage"].component.eq(role), "report_period"] = period
    else:
        kwargs["raw_opens"].loc[pd.Timestamp(frames["labels"].loc[0, "label_end"]).tz_localize(None).normalize()] = 11.
    with pytest.raises(ValueError):
        module().validate_frames(frames, **kwargs)


def test_cdr_and_not_matured_are_preserved_without_finite_hidden_returns():
    frames, kwargs = sample()
    frames["context"]["instrument_scope"] = "cdr"
    frames["context"]["ordinary_a_share"] = False
    frames["context"]["cohort_eligible"] = False
    frames["context"]["common16_feature_eligible"] = False
    frames["features"]["feature_status"] = "unsupported_instrument_units"
    frames["features"]["feature_eligible"] = False
    frames["features"]["value"] = np.nan
    frames["features"]["available_at"] = pd.NaT
    frames["labels"]["status"] = "blocked"
    frames["labels"]["reason_codes"] = [("unsupported_instrument_units",)] * len(frames["labels"])
    for field in ("gross_return", "ending_shares", "gross_cash_entitlement", "locked_shares_at_exit", "unknown_availability_shares"):
        frames["labels"][field] = np.nan
    result = module().validate_frames(frames, **kwargs)
    assert result["label_wealth_checks"] == 0
    assert result["feature_status_counts"]["earnings_yield_ttm"] == {"unsupported_instrument_units": 2}


@pytest.mark.parametrize("kind", ["missing_history", "unrecovered_latest"])
def test_financial_missingness_is_retained_without_requiring_a_fabricated_ttm(kind):
    frames, kwargs = sample()
    status = "missing_income_history" if kind == "missing_history" else "unrecoverable_disclosed_period"
    for field in TTM + ("gross_profit_ttm",):
        frames["financial"][field] = np.nan
        frames["financial"][field + "__status"] = status
        frames["financial"][field + "__available_at"] = pd.NaT
    if kind == "missing_history":
        frames["financial"][["known_disclosed_period", "latest_recovered_period"]] = pd.NaT
        frames["financial_lineage"] = frames["financial_lineage"][frames["financial_lineage"].component.isin(["current", "market_cap"])].copy()
    else:
        frames["financial"]["latest_recovered_period"] = pd.Timestamp("2023-12-31")
    trace = frames["financial_lineage"]
    key = trace.component.eq("current")
    trace.loc[key, "field_values"] = "{}"
    trace.loc[key, "field_statuses"] = json.dumps(dict.fromkeys(TTM + (("gross_profit_ttm",) if kind == "missing_history" else ()), status))
    trace.loc[key, "evidence_kind"] = "missing-component" if kind == "missing_history" else "timing-only-disclosure"
    if kind == "missing_history":
        trace.loc[key, ["report_period", "selected_public_date", "selected_available_at", "selected_report_type"]] = None
    factors = frames["features"]
    key = factors.factor_id.str.endswith("_ttm")
    factors.loc[key, "value"] = np.nan
    factors.loc[key, "available_at"] = pd.NaT
    factors.loc[key, "feature_status"] = "missing_input" if kind == "missing_history" else "financial_unrecoverable_disclosed_period"
    factors.loc[key, "feature_eligible"] = False
    frames["context"]["common16_feature_eligible"] = False
    result = module().validate_frames(frames, **kwargs)
    assert result["financial_ttm_checks"] == result["ratio_checks"] == 0


def test_declared_partition_digest_rows_and_safe_path_are_checked(tmp_path):
    study = module()
    frame = pd.DataFrame(dict(symbol=[SYMBOL], value=[1.]))
    path = tmp_path / "input.parquet"
    frame.to_parquet(path, index=False)
    artifact = dict(path=path.name, rows=1, sha256=study.sha256(path))
    assert len(study.read_artifact(tmp_path, artifact)) == 1
    for key, value in (("sha256", "0" * 64), ("rows", 2), ("path", "../outside.parquet")):
        bad = copy.deepcopy(artifact)
        bad[key] = value
        with pytest.raises(ValueError):
            study.read_artifact(tmp_path, bad)


def test_incomplete_materialization_replaces_previous_pass_and_exits_nonzero(tmp_path, monkeypatch):
    study = module()
    (tmp_path / "summary.json").write_text(json.dumps({"status": "materializing"}))
    (tmp_path / "acceptance.json").write_text(json.dumps({"passed": True}))
    monkeypatch.setattr("sys.argv", [str(PATH), "--input", str(tmp_path)])
    assert study.main() == 1
    result = json.loads((tmp_path / "acceptance.json").read_text())
    assert result["passed"] is False
    assert result["summary_sha256"] == study.sha256(tmp_path / "summary.json")
