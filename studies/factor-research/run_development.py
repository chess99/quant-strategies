"""首批量价因子在历史800开发池的训练子运行；默认只构输入，不释放外层结果。"""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quant_research.data.index_membership import read_qlib_index_membership
from quant_research.data.store import ResearchDataStore, sha256_file
from quant_research.factors.experiment import load_experiment
from quant_research.factors.features import compute_symbol_factors
from quant_research.factors.labels import ORDINARY_INVESTOR_SCOPE, build_forward_labels
from quant_research.paths import data_path

HERE = Path(__file__).resolve().parent
SUBRUN = "activity-on-income-cohort-inner-training"


def gross_module():
    spec = importlib.util.spec_from_file_location("factor_development_gross", HERE / "build_gross_inputs.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(gross_module()._plain(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n")


def observation_dates(calendar, contract, subrun):
    if subrun["outer_test_access"] is not False:
        raise ValueError("development runner cannot access outer tests")
    cutoff = pd.Timestamp(subrun["fit_cutoff"])
    if cutoff.tzinfo is None or pd.Timestamp(subrun["forecast_end"]).tz_localize("Asia/Shanghai") >= cutoff:
        raise ValueError("development forecasts must precede explicit historical fit cutoff")
    anchor = calendar.get_loc(pd.Timestamp(contract["timing"]["observation_anchor"]))
    result = calendar[anchor::contract["timing"]["primary_observation_stride_sessions"]]
    return result[(result >= subrun["forecast_start"]) & (result <= subrun["forecast_end"])]


def missing_rank_scenarios(x, y):
    """缺标签按同向/反向因子秩分配结果秩；情景不是实际收益或最坏数学界。"""
    x, y = pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")
    finite_x = np.isfinite(x)
    x, y = x[finite_x], y[finite_x]
    observed = np.isfinite(y)
    xr = x.rank(method="average", pct=True)
    yr = y.where(observed).rank(method="average", pct=True)
    result = dict(finite_feature_rows=len(x), observed_pairs=int(observed.sum()),
                  missing_outcomes=int((~observed).sum()))
    for name, allocation in (("aligned", xr), ("reversed", 1 - xr)):
        assigned = yr.where(observed, allocation)
        result[name + "_missing_rank_ic"] = (xr.corr(assigned, method="spearman")
            if len(x) >= 2 and xr.nunique() > 1 and assigned.nunique() > 1 else np.nan)
    return result


def feature_eligibility(frame):
    available = pd.to_datetime(frame.available_at, utc=True)
    decision = pd.to_datetime(frame.decision_at, utc=True)
    return frame.feature_status.eq("ok") & np.isfinite(frame.value) & available.le(decision)


def verify_label_sample(labels, actions, *, bars=None):
    """独立按登记时数量计现金和增股，核对所有传入的有效标签。"""
    groups = {}
    for action in actions:
        groups.setdefault(action["symbol"], []).append(action)
    quotes = (None if bars is None else bars.set_index(["symbol", "trade_date"])["raw_open"].to_dict())
    verified, with_action = 0, 0
    for row in labels.loc[labels.status.eq("ok")].itertuples(index=False):
        start, end = row.label_start.tz_localize(None).normalize(), row.label_end.tz_localize(None).normalize()
        if quotes is not None and not (quotes.get((row.symbol, start)) == row.entry_price
                                        and quotes.get((row.symbol, end)) == row.exit_price):
            raise ValueError("label endpoints differ from accepted raw quotes")
        relevant = [a for a in groups.get(row.symbol, [])
                    if start < pd.Timestamp(a["ex_date"]).normalize() <= end]
        relevant.sort(key=lambda a: pd.Timestamp(a["ex_date"]))
        changes, shares, cash = [(start, 1.)], 1., 0.
        for action in relevant:
            record = pd.Timestamp(action["record_date"]).normalize()
            at_record = [quantity for day, quantity in changes if day <= record]
            entitled = at_record[-1] if at_record else 0.
            cash += entitled * float(action["cash_per_share"])
            shares += entitled * (float(action["share_multiplier"]) - 1.)
            changes.append((pd.Timestamp(action["ex_date"]).normalize(), shares))
        actual = (shares * row.exit_price + cash) / row.entry_price - 1
        if not (np.isclose(actual, row.gross_return, rtol=1e-10, atol=1e-12)
                and np.isclose(shares, row.ending_shares, rtol=1e-10, atol=1e-12)
                and np.isclose(cash, row.gross_cash_entitlement, rtol=1e-10, atol=1e-12)):
            raise ValueError("independent gross unit wealth differs from label")
        verified += 1
        with_action += bool(relevant)
    return dict(verified_rows=verified, action_rows=with_action,
        scope="Independent unit arithmetic using the same accepted quotes/actions; not a second-provider source certification.")


def validate_development_panel(panel, subrun, observed):
    if (set(panel.factor_id) != set(subrun["factor_ids"])
            or set(panel.forecast_date) != set(observed)
            or not panel.horizon.eq(subrun["horizon_sessions"]).all()
            or panel.duplicated(["symbol", "forecast_date", "factor_id"]).any()):
        raise ValueError("panel differs from registered development grid")
    cutoff = pd.Timestamp(subrun["fit_cutoff"])
    end = pd.to_datetime(panel.label_end, utc=True)
    valid = panel.status.eq("ok")
    if (valid & (~panel.matured | end.ge(cutoff) | end.isna())).any():
        raise ValueError("unmatured or future label cannot enter historical fit statistics")


def materialize(output, gross_dir):
    from quant_research.factors.market import read_symbol_market

    output, gross_dir = Path(output), Path(gross_dir)
    output.mkdir(parents=True, exist_ok=True)
    experiment = load_experiment(HERE / "evaluation-contract.json")
    subrun = next(item for item in experiment.contract["development_subruns"] if item["id"] == SUBRUN)
    definitions = [experiment.catalog.get(name) for name in subrun["factor_ids"]]
    calendar_file = data_path("qlib/cn_data/calendars/day.txt")
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar_file.read_text().splitlines()))
    observed = observation_dates(calendar, experiment.contract, subrun)
    store = ResearchDataStore()
    requested_file = ROOT / "studies/personal-active-quant/inputs/h1-review.json"
    requested = sorted(symbol[-2:] + symbol[:6] for symbol in json.loads(requested_file.read_text())["symbols"])
    master = store.read_parquet("security_master")
    stocks = set(master.loc[master.asset_type.eq("stock"), "symbol"])
    ordinary = {symbol for symbol in requested if symbol in stocks and not symbol.startswith("SH689")}
    membership_files = {index: data_path("qlib/cn_data/instruments/" + name)
                        for index, name in (("SH000300", "csi300.txt"), ("SH000905", "csi500.txt"))}
    membership = pd.concat([read_qlib_index_membership(index, path)
                           for index, path in membership_files.items()], ignore_index=True)
    universes = {day: set(membership.loc[membership.start_date.le(day) & membership.end_date.ge(day), "symbol"])
                 for day in observed}
    if any(universe.difference(requested) for universe in universes.values()):
        raise ValueError("historical member lies outside explicitly requested input scope")
    gross_summary = json.loads((gross_dir / "summary.json").read_text())
    for name, fingerprint in gross_summary["artifacts_sha256"].items():
        if sha256_file(gross_dir / (name + ".json")) != fingerprint:
            raise ValueError("gross projection artifact changed; rebuild it")
    for name, fingerprint in gross_summary["generation_source_sha256"].items():
        if sha256_file(ROOT / name) != fingerprint:
            raise ValueError("gross projection source changed; rebuild it")
    if gross_summary["selection_sha256"] != sha256_file(HERE / "inputs/gross-action-selection.json"):
        raise ValueError("gross source selection changed; rebuild gross inputs first")
    for kind, path in gross_module().REVIEW_PATHS.items():
        if gross_summary["provenance"]["review_sha256"][kind] != sha256_file(path):
            raise ValueError("gross source review changed; rebuild gross inputs first")
    actions, unresolved, lifecycle = (json.loads((gross_dir / (name + ".json")).read_text())
                                      for name in ("actions", "unresolved", "lifecycle"))
    actions_by_symbol, unresolved_by_symbol, life_by_symbol = {}, {}, {}
    for rows, groups in ((actions, actions_by_symbol), (unresolved, unresolved_by_symbol), (lifecycle, life_by_symbol)):
        for row in rows:
            groups.setdefault(row["symbol"], []).append(row)
    panels, audits, start_time = [], [], time.monotonic()
    feature_start = calendar[max(0, calendar.get_loc(observed[0]) - 20)]
    for number, symbol in enumerate(requested, 1):
        inputs = read_symbol_market(symbol, store=store, qlib_root=data_path("qlib/cn_data"), calendar=calendar,
            start=feature_start, end=pd.Timestamp(subrun["fit_cutoff"]).tz_localize(None).normalize() - pd.Timedelta(days=1))
        bars = inputs.bars.merge(inputs.context[["observation_date", "turnover"]],
            left_on="trade_date", right_on="observation_date", how="left", validate="one_to_one")
        features = compute_symbol_factors(bars, calendar, definitions, observations=observed).to_long_frame()
        features = features.rename(columns={"status": "feature_status"})
        label = build_forward_labels(inputs.bars.rename(columns={"raw_open": "open"}), calendar,
            observed, [symbol], horizons=[subrun["horizon_sessions"]],
            actions=actions_by_symbol.get(symbol, []), lifecycle_events=life_by_symbol.get(symbol, []),
            as_of=subrun["fit_cutoff"], investor_scope=ORDINARY_INVESTOR_SCOPE)
        label = gross_module().gate_unresolved_labels(label, unresolved_by_symbol.get(symbol, []))
        if symbol not in ordinary:
            label.loc[:, "status"] = "blocked"
            label["reason_codes"] = [("unsupported_instrument_units",)] * len(label)
            for field in ("gross_return", "ending_shares", "gross_cash_entitlement"):
                label[field] = np.nan
        arithmetic = verify_label_sample(label, actions_by_symbol.get(symbol, []), bars=inputs.bars)
        joined = features.merge(label, on=["symbol", "forecast_date", "decision_at"], validate="many_to_one")
        context = inputs.context.rename(columns={"observation_date": "forecast_date", "industry_code": "industry"})
        joined = joined.merge(context, on=["symbol", "forecast_date"], how="left", validate="many_to_one")
        joined["historical_member"] = joined.forecast_date.map(lambda day: symbol in universes[day])
        joined["ordinary_a_share"] = symbol in ordinary
        joined["cohort_eligible"] = joined.historical_member & joined.ordinary_a_share
        joined["feature_eligible"] = feature_eligibility(joined)
        panels.append(joined)
        audits.append(dict(symbol=symbol, arithmetic=arithmetic, source=inputs.source_audit))
        if number % 50 == 0 or number == len(requested):
            write_json(output / "progress.json", dict(status="materializing", symbols_done=number,
                symbols_requested=len(requested), elapsed_seconds=time.monotonic() - start_time,
                subrun=SUBRUN, computed_ic=False, outer_test_access=False))
            print(json.dumps(dict(symbols_done=number, symbols_requested=len(requested))), flush=True)
    panel = pd.concat(panels, ignore_index=True)
    validate_development_panel(panel, subrun, observed)
    if len(panel) != len(requested) * len(observed) * len(definitions):
        raise ValueError("requested feature/label grid is incomplete")
    if not sum(a["arithmetic"]["action_rows"] for a in audits):
        raise ValueError("cash/share action path was not exercised in real input acceptance")
    panel.to_parquet(output / "panel.parquet", index=False)
    eligible = panel.loc[panel.cohort_eligible]
    counts = []
    for factor, frame in eligible.groupby("factor_id", sort=True):
        counts.append(dict(factor_id=factor, requested_member_rows=len(frame),
            feature_status=frame.feature_status.value_counts().to_dict(),
            label_status=frame.status.value_counts().to_dict(),
            jointly_valid=int((frame.feature_eligible & frame.status.eq("ok")).sum()),
            label_reason_counts=dict(Counter(reason for reasons in frame.reason_codes for reason in reasons))))
    source_files = ["studies/factor-research/run_development.py", "studies/factor-research/build_gross_inputs.py",
        "src/quant_research/factors/market.py", "src/quant_research/factors/features.py",
        "src/quant_research/factors/labels.py", "src/quant_research/factors/action_projection.py"]
    summary = dict(status="input-arithmetic-accepted-for-scoped-inner-training-diagnostics", subrun=SUBRUN,
        evidence_scope="time-isolated-retrospective-inner-training-only",
        evaluation_contract_sha256=experiment.contract_sha256, contract=subrun,
        requested_symbols=len(requested), ordinary_symbols=len(ordinary), observations=len(observed),
        feature_label_grid_rows=len(panel), labels_grid_rows=len(requested) * len(observed),
        member_coverage=counts, source=dict(kind="local-reference", files=source_files),
        source_sha256={name: sha256_file(ROOT / name) for name in source_files},
        panel_sha256=sha256_file(output / "panel.parquet"),
        calendar_sha256=sha256_file(calendar_file), symbols_sha256=sha256_file(requested_file),
        membership_sha256={index: sha256_file(path) for index, path in membership_files.items()},
        gross_summary_sha256=sha256_file(gross_dir / "summary.json"),
        label_arithmetic=dict(verified_rows=sum(a["arithmetic"]["verified_rows"] for a in audits),
                              action_rows=sum(a["arithmetic"]["action_rows"] for a in audits)),
        outer_test_access=False, computed_ic=False,
        limitations=["Historical800 development cohort is not price-wide primary coverage or16-factor common-finite coverage.",
            "Known unresolved actions/exits and unavailable outcomes remain in grid; diagnostic conditional sample may be biased.",
            "Unit arithmetic uses the same grade-B source inputs; exhaustive issuer history and independent source certification are not established.",
            "No strategy, net account return, original financial vintage or capacity evidence is produced here."])
    write_json(output / "summary.json", summary)
    write_json(output / "source-audits.json", audits)
    write_json(output / "progress.json", dict(status="input-materialization-complete", symbols_done=len(requested),
        elapsed_seconds=time.monotonic() - start_time, computed_ic=False, outer_test_access=False))
    return summary


def diagnose(output):
    from quant_research.factors.diagnostics import diagnose_frame, summarize_ic

    output = Path(output)
    summary = json.loads((output / "summary.json").read_text())
    experiment = load_experiment(HERE / "evaluation-contract.json")
    if (summary.get("status") != "input-arithmetic-accepted-for-scoped-inner-training-diagnostics"
            or summary.get("subrun") != SUBRUN or summary.get("outer_test_access") is not False):
        raise ValueError("input summary is not an accepted inner-training subrun")
    if (summary["evaluation_contract_sha256"] != experiment.contract_sha256
            or sha256_file(output / "panel.parquet") != summary["panel_sha256"]):
        raise ValueError("materialized input/contract changed before statistics")
    for name, fingerprint in summary["source_sha256"].items():
        if sha256_file(ROOT / name) != fingerprint:
            raise ValueError("materialization source changed before statistics; rebuild inputs")
    panel = pd.read_parquet(output / "panel.parquet")
    subrun = next(row for row in experiment.contract["development_subruns"] if row["id"] == SUBRUN)
    calendar = pd.DatetimeIndex(pd.to_datetime(data_path("qlib/cn_data/calendars/day.txt").read_text().splitlines()))
    validate_development_panel(panel, subrun, observation_dates(calendar, experiment.contract, subrun))
    panel = panel.loc[panel.cohort_eligible].copy()
    cap = pd.to_numeric(panel.total_market_cap, errors="coerce")
    size_rank = cap.where(cap.gt(0)).groupby([panel.factor_id, panel.forecast_date]).rank(pct=True)
    panel["size_band"] = (np.ceil(size_rank * 5).clip(1, 5).astype("Int64").astype("string").fillna("missing"))
    panel["st_band"] = panel.is_st.astype("string").fillna("missing")
    panel["industry_band"] = panel.industry.astype("string").fillna("missing")
    per_date, estimates, sensitivity = [], [], []
    for factor, frame in panel.groupby("factor_id", sort=True):
        daily = diagnose_frame(frame, factor)
        daily["factor_id"] = factor
        per_date.append(daily)
        for metric in ("ic_raw", "ic_adjusted", "paired_raw_ic"):
            for block in (3, 6):
                estimates.append(dict(factor_id=factor, metric=metric,
                    **summarize_ic(daily[metric], block=block)))
        for day, cross in frame.groupby("forecast_date", sort=True):
            # 未在历史拟合前成熟的未来标签不插补，也不进入训练情景。
            cross = cross.loc[cross.feature_eligible & cross.matured]
            if cross.empty:
                continue
            y = cross.gross_return.where(cross.status.eq("ok"))
            sensitivity.append(dict(factor_id=factor, forecast_date=day,
                                    **missing_rank_scenarios(cross.value, y)))
    diagnostics = pd.concat(per_date, ignore_index=True)
    diagnostics.to_csv(output / "per-date.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(output / "missing-rank-scenarios.csv", index=False)
    strata = []
    for factor, frame in panel.groupby("factor_id", sort=True):
        for dimension in ("size_band", "st_band", "industry_band"):
            for group, group_frame in frame.groupby(dimension, dropna=False, sort=True):
                strata.append(dict(factor_id=factor, dimension=dimension, group=str(group), rows=len(group_frame),
                    feature_eligible=int(group_frame.feature_eligible.sum()),
                    matured_rows=int(group_frame.matured.sum()),
                    label_ok=int(group_frame.status.eq("ok").sum()),
                    jointly_valid=int((group_frame.feature_eligible & group_frame.status.eq("ok")).sum())))
    pd.DataFrame(strata).to_csv(output / "missingness-strata.csv", index=False)
    result = dict(subrun=SUBRUN, status="inner-training-diagnostics-only", estimates=estimates,
        input_summary_sha256=sha256_file(output / "summary.json"), outer_test_access=False,
        diagnostic_source_sha256=sha256_file(ROOT / "src/quant_research/factors/diagnostics.py"),
        multiplicity="Partial staged subrun; complete registered test family not yet available. No multiplicity-adjusted discovery claim.",
        uncertainty="Only about36 historical market cross-sections; stock rows are not independent samples.",
        missing_scenarios="Keep observed outcome ranks; assign missing outcomes same/opposite factor percentile ranks within each date. Synthetic rank sensitivity, not returns or rigorous bounds.",
        source=dict(kind="local-reference", files=["studies/factor-research/run_development.py",
            "src/quant_research/factors/diagnostics.py"]))
    write_json(output / "diagnostics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
        default=data_path("quant-research/experiments/factor-research/activity-development"))
    parser.add_argument("--gross-inputs", type=Path,
        default=data_path("quant-research/experiments/factor-research/gross-inputs"))
    parser.add_argument("--diagnose", action="store_true", help="只对已物化验收的训练子运行计算诊断")
    args = parser.parse_args()
    result = diagnose(args.output) if args.diagnose else materialize(args.output, args.gross_inputs)
    print(json.dumps(gross_module()._plain(result), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
