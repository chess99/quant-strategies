"""只读复验601985两份已核原报的时点恢复和三组件TTM；不联网或读取凭据。

固定期别/金额独立列在gold-check中。原件验收限2018H1/Q3当前期五字段；
较早三组件的缓存身份和算术核对不等于原版vintage认证。未提供市值或收益。
"""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from quant_research.factors.financial import build_financial_snapshots
from quant_research.factors.input_cache import load_cached_income


HERE = Path(__file__).resolve().parent
RAW_FIELDS = dict(parent_profit_ttm="n_income_attr_p", net_income_ttm="n_income",
                  revenue_ttm="revenue", operating_profit_ttm="operate_profit", cogs_ttm="oper_cost")
TTM_FIELDS = tuple(RAW_FIELDS) + ("gross_profit_ttm",)
SYMBOL = "SH601985"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _same_number(actual, expected, tolerance=Decimal(0)):
    if actual is None or pd.isna(actual):
        return False
    value = Decimal(str(actual))
    return value.is_finite() and abs(value - Decimal(expected)) <= tolerance


def _identity_matches(row, fixture):
    return all(str(row.get(k)) == fixture[k] for k in
               ("ts_code", "end_date", "ann_date", "f_ann_date", "report_type", "comp_type"))


def _check_source_values(row, fixture):
    require(_identity_matches(row, fixture), "source identity differs from fixed reviewed case")
    for field, raw in RAW_FIELDS.items():
        require(_same_number(row.get(raw), fixture["values_cny"][field]),
                "source amount differs from fixed reviewed case: " + field)


def _load_originals(probe_dir, fixtures):
    originals = {}
    for path in sorted(Path(probe_dir).glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        request = record.get("request", {})
        params = request.get("params", {})
        if request.get("api_name") != "income" or params.get("ts_code") != "601985.SH":
            continue
        names = [name for name in ("h1_original", "q3_original")
                 if params == dict(ts_code="601985.SH", period=fixtures[name]["end_date"], report_type="5")]
        if not names:
            continue
        require(record.get("status") == "success" and record.get("api_code") == 0,
                "original probe did not succeed")
        fields = record.get("response_fields", [])
        require(len(fields) == len(set(fields)), "original probe has duplicate fields")
        for values in record.get("items", []):
            require(isinstance(values, list) and len(values) == len(fields), "invalid original row shape")
            row = dict(zip(fields, values))
            _check_source_values(row, fixtures[names[0]])
            require(names[0] not in originals, "more than one original row in fixed probe case")
            row["source_ref"] = "fixed-six-probe/original-reviewed"
            originals[names[0]] = row
    require(set(originals) == {"h1_original", "q3_original"}, "two fixed original probes not recovered")
    return originals


def _check_components(snapshot, day, selected, fixtures):
    trace = snapshot.lineage[snapshot.lineage.observation_date.eq(pd.Timestamp(day))]
    for role, name in selected.items():
        rows = trace[trace.component.eq(role)]
        require(len(rows) == 1, "TTM component missing or duplicated")
        actual, fixture = rows.iloc[0], fixtures[name]
        period = pd.to_datetime(fixture["end_date"], format="%Y%m%d").strftime("%Y-%m-%d")
        public = max(fixture["ann_date"], fixture["f_ann_date"])
        public = pd.to_datetime(public, format="%Y%m%d").strftime("%Y-%m-%d")
        require(actual.report_period == period, "selected report period differs")
        require(actual.selected_public_date == public, "selected publication day differs")
        require(actual.selected_report_type == fixture["report_type"], "upstream version identity differs")
        expected_time = pd.Timestamp(public, tz="Asia/Shanghai") + pd.Timedelta(days=1, nanoseconds=-1)
        require(actual.selected_available_at == expected_time, "component available time differs")
        require(actual.evidence_kind == "recovered-income-version", "component not recovered")
        for field in RAW_FIELDS:
            require(actual.field_statuses[field] == "ok", "component field not usable")
            require(_same_number(actual.field_values[field], fixture["values_cny"][field]),
                    "component amount differs from fixed independent source fixture")


def verify(gold_path, cache_dir, probe_dir):
    gold = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    fixtures = gold["component_inputs"]
    expected = gold["expected_restored_snapshots"]
    dates = [row["observation_date"] for row in expected]
    old = load_cached_income(cache_dir, symbols=[SYMBOL])
    require(old.audit["request_scope_complete"], "old1/4 request scope incomplete")
    for name, fixture in fixtures.items():
        if name.endswith("_original"):
            continue
        rows = [row for row in old.records if _identity_matches(row, fixture)]
        require(bool(rows), "fixed older component identity missing: " + name)
        for row in rows:
            _check_source_values(row, fixture)
    originals = _load_originals(probe_dir, fixtures)
    scenarios = {
        "old-1-4": [], "both-originals": list(originals.values()),
        "h1-only": [originals["h1_original"]], "q3-only": [originals["q3_original"]],
    }
    checked = {}
    restored = None
    for name, additions in scenarios.items():
        snapshot = build_financial_snapshots(list(old.records) + additions, dates, [SYMBOL],
                                            disclosure_barriers=old.disclosure_barriers)
        for position, day in enumerate(dates):
            key = (SYMBOL, pd.Timestamp(day))
            status = gold["expected_status_by_scenario"][name][position]
            require(snapshot.status.loc[key, list(TTM_FIELDS)].eq(status).all(), "scenario status differs")
            if status != "ok":
                require(snapshot.values.loc[key, list(TTM_FIELDS)].isna().all(), "unrecovered period produced TTM")
                require(snapshot.available_at.loc[key, list(TTM_FIELDS)].isna().all(), "unrecovered TTM has availability")
            require(snapshot.status.loc[key, "total_market_cap"] == "missing_market_cap", "unexpected market cap")
        checked[name] = len(dates)
        if name == "both-originals":
            restored = snapshot
    tolerance = Decimal(gold["input_contract"]["runtime_tolerance_cny"])
    for case in expected:
        day, selected = case["observation_date"], case["components"]
        key = (SYMBOL, pd.Timestamp(day))
        _check_components(restored, day, selected, fixtures)
        independent = {}
        for field in RAW_FIELDS:
            c, a, p = (Decimal(fixtures[selected[role]]["values_cny"][field])
                       for role in ("current", "prior_annual", "prior_same_quarter"))
            independent[field] = c + a - p
        independent["gross_profit_ttm"] = independent["revenue_ttm"] - independent["cogs_ttm"]
        for field, number in independent.items():
            require(number == Decimal(case["expected_ttm_cny"][field]), "gold TTM arithmetic inconsistent")
            require(_same_number(restored.values.loc[key, field], number, tolerance), "runtime TTM arithmetic differs")
        expected_decision = pd.Timestamp(day, tz="Asia/Shanghai") + pd.Timedelta(days=1)
        require(restored.decision_at.loc[key] == expected_decision, "decision time differs")
        public = max(max(fixtures[name]["ann_date"], fixtures[name]["f_ann_date"])
                     for name in selected.values())
        expected_available = (pd.to_datetime(public, format="%Y%m%d").tz_localize("Asia/Shanghai")
                              + pd.Timedelta(days=1, nanoseconds=-1))
        require(restored.available_at.loc[key, list(TTM_FIELDS)].eq(expected_available).all(),
                "TTM availability differs from latest required component")
    for control in gold["remaining_gap_controls"]:
        records = [row for row in old.records if row["end_date"] != control["removed_report_period"]]
        barrier = dict(ts_code="601985.SH", end_date=control["removed_report_period"],
                       ann_date=control["ann_date"], report_type="1", source_ref="retained-date-only-control")
        snapshot = build_financial_snapshots(records + list(originals.values()), [control["observation_date"]],
                    [SYMBOL], disclosure_barriers=list(old.disclosure_barriers) + [barrier])
        key = (SYMBOL, pd.Timestamp(control["observation_date"]))
        require(snapshot.status.loc[key, list(TTM_FIELDS)].eq(control["expected_status"]).all(), "remaining gap was rescued")
        require(snapshot.values.loc[key, list(TTM_FIELDS)].isna().all(), "remaining gap produced TTM")
        _check_components(snapshot, control["observation_date"], {"current": control["expected_current"]}, fixtures)
        trace = snapshot.lineage[snapshot.lineage.component.eq(control["component"])].iloc[0]
        require(trace.evidence_kind == "timing-only-disclosure", "unrecovered component lost disclosure identity")
    for field, difference in gold["correction_effect_cny"].items():
        before, after = (Decimal(expected[i]["expected_ttm_cny"][field]) for i in (4, 5))
        require(after - before == Decimal(difference), "correction TTM delta differs")
    return dict(status="passed", symbol=SYMBOL, original_rows=2, restored_observations=len(dates),
                component_checks=3 * len(dates), ttm_field_checks=len(TTM_FIELDS) * len(dates),
                scenario_observations=checked, remaining_gap_controls=len(gold["remaining_gap_controls"]),
                original_scope="2018H1/Q3 current cumulative five fields only",
                earlier_components_original_vintage_certified=False, IC_or_returns_read=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=HERE / "inputs/income-recovery-gold-check.json")
    parser.add_argument("--cache", type=Path,
                        default=ROOT / "data/quant-research/experiments/personal-active-quant/h1-tushare")
    parser.add_argument("--probes", type=Path,
                        default=ROOT / "data/quant-research/experiments/factor-research/type5-probes")
    args = parser.parse_args()
    try:
        result = verify(args.gold, args.cache, args.probes)
    except (ValueError, OSError, KeyError, TypeError):
        print("复验未通过：固定原报、三组件身份、日期、金额或未恢复缺口不一致。")
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
