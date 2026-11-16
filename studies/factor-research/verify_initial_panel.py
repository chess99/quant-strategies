"""独立验收首批16输入；只核完整网格、可见日、来源和经济算术，不计算IC。

财务从已保存JSON lineage重算，标签按原始开盘价和已审行动逐笔核财富；不调用
物化器、财务构建器、标签构建器或其验账函数。通过只表示输入合同验收，供应商
财务版本不因此获得全域原件认证，毛财富也不因此成为可执行账户收益。
"""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from quant_research.paths import data_path
from quant_research.data.store import ResearchDataStore
from quant_research.data.research_panel import read_qlib_daily


HERE = Path(__file__).resolve().parent
TZ = "Asia/Shanghai"
TTM = ("parent_profit_ttm", "net_income_ttm", "revenue_ttm", "operating_profit_ttm", "cogs_ttm")
FINANCIAL = TTM + ("gross_profit_ttm", "total_market_cap")
FAILURE_ORDER = ("unsupported_company_type", "unrecoverable_disclosed_period", "conflicting_versions",
                 "invalid_field", "missing_field", "missing_component")
EXECUTION_ONLY = {"missing-pay-date", "pay-date-conflict", "payment-before-ex-date",
    "missing-share-available-date", "share-availability-date-conflict",
    "unknown-stock-bonus-tax-basis", "missing-stock-bonus-tax-basis"}
ARTIFACTS = {"features", "labels", "context", "financial", "financial_lineage", "source_audit"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _time(value):
    if value is None or pd.isna(value):
        return pd.NaT
    require(not isinstance(value, (bool, int, float, np.number)), "numeric timestamp")
    stamp = pd.Timestamp(value)
    return stamp.tz_localize(TZ) if stamp.tzinfo is None else stamp.tz_convert(TZ)


def _day(value):
    stamp = _time(value)
    return stamp.tz_localize(None).normalize() if pd.notna(stamp) else pd.NaT


def _eod(value):
    day = _day(value)
    return day.tz_localize(TZ) + pd.Timedelta(days=1, nanoseconds=-1) if pd.notna(day) else pd.NaT


def _decimal(value):
    require(not isinstance(value, (bool, np.bool_)) and value is not None, "invalid monetary input")
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("invalid decimal input") from None
    require(number.is_finite(), "nonfinite monetary input")
    return number


def _near(actual, expected, *, scale=None, ratio=False):
    expected = _decimal(expected)
    actual = _decimal(actual)
    magnitude = float(abs(expected) if scale is None else abs(Decimal(str(scale))))
    tolerance = Decimal(str(max(1e-12 if ratio else 1e-5, math.ulp(magnitude) * 8)))
    require(abs(actual - expected) <= tolerance, "independent monetary/ratio arithmetic mismatch")


def _same_time(actual, expected, reason):
    left, right = _time(actual), _time(expected)
    require((pd.isna(left) and pd.isna(right)) or left == right, reason)


def _source_path(directory, relative):
    relative = Path(relative)
    require(not relative.is_absolute() and ".." not in relative.parts, "unsafe declared artifact path")
    path = (Path(directory) / relative).resolve()
    require(path.is_relative_to(Path(directory).resolve()) and path.is_file(), "missing declared artifact")
    return path


def read_artifact(directory, artifact):
    path = _source_path(directory, artifact["path"])
    require(sha256(path) == artifact["sha256"], "partition artifact SHA differs")
    frame = pd.read_parquet(path)
    require(len(frame) == artifact["rows"], "partition declared row count differs")
    require(sha256(path) == artifact["sha256"], "partition changed during read")
    return frame


def _grid(frame, symbol, dates, key, categories=None):
    require("symbol" in frame and frame.symbol.eq(symbol).all(), "partition security identity differs")
    require(key in frame and pd.to_datetime(frame[key]).isin(dates).all(), "partition observation date differs")
    require(set(pd.to_datetime(frame[key])) == set(dates), "partition lost observation grid")
    keys = [key]
    if categories is not None:
        field, expected = categories
        require(set(frame[field]) == set(expected), "partition category grid differs")
        keys.append(field)
    require(not frame.duplicated(keys).any(), "partition duplicates grid cells")
    require(len(frame) == len(dates) * (1 if categories is None else len(categories[1])), "partition grid size differs")


def _failure(statuses):
    return next((name for name in FAILURE_ORDER if name in statuses), "ok")


def validate_financial(financial, lineage, observed):
    rows = financial.set_index("observation_date")
    traces = lineage.copy()
    require(not traces.duplicated(["observation_date", "component"]).any(), "duplicate financial component")
    require(set(pd.to_datetime(traces.observation_date)) == set(observed), "financial lineage grid differs")
    traces["statuses"] = traces.field_statuses.map(lambda value: json.loads(value) if isinstance(value, str) else value)
    traces["amounts"] = traces.field_values.map(lambda value: json.loads(value) if isinstance(value, str) else value)
    checked = 0
    for day, local in traces.groupby("observation_date", sort=False):
        day = pd.Timestamp(day)
        fin = rows.loc[day]
        decision = day.tz_localize(TZ) + pd.Timedelta(days=1)
        _same_time(fin.decision_at, decision, "financial decision time differs")
        parts = {row.component: row for row in local.itertuples(index=False)}
        require("current" in parts and "market_cap" in parts, "financial current/cap component missing")
        latest, recovered = _day(fin.known_disclosed_period), _day(fin.latest_recovered_period)
        current = _day(parts["current"].report_period)
        require((pd.isna(latest) and pd.isna(current)) or current == latest, "stale financial period rescued latest disclosure")
        require(pd.isna(recovered) or (pd.notna(latest) and recovered <= latest), "financial recovered period exceeds known period")
        expected_roles = {"current", "market_cap"}
        if pd.notna(current) and current.month != 12:
            expected_roles |= {"prior_annual", "prior_same_quarter"}
            require(_day(parts.get("prior_annual").report_period) == pd.Timestamp(current.year - 1, 12, 31),
                    "TTM prior annual period differs")
            require(_day(parts.get("prior_same_quarter").report_period) == pd.Timestamp(current.year - 1, current.month, current.day),
                    "TTM previous comparable period differs")
        require(set(parts) == expected_roles, "financial component roles differ")
        income = [parts[name] for name in ("current", "prior_annual", "prior_same_quarter") if name in parts]
        times = []
        for row in income:
            allowed_keys = set(TTM)
            if pd.isna(latest) and row.component == "current":
                allowed_keys.add("gross_profit_ttm")
            require(set(row.statuses) == allowed_keys, "lineage field status grid differs")
            if pd.notna(_day(row.report_period)):
                require(_day(row.report_period).strftime("%m%d") in {"0331", "0630", "0930", "1231"}, "nonstandard period used as quarterly TTM")
                require(_day(row.report_period) <= day, "future financial period in snapshot")
                if pd.notna(_day(row.selected_public_date)):
                    require(_day(row.report_period) <= _day(row.selected_public_date) <= day,
                            "financial period/publication order differs")
            if row.evidence_kind == "recovered-income-version":
                require(row.selected_report_type in {"1", "4", "5", "1+5"}, "unsupported income version in lineage")
                require(len(row.source_row_ids) > 0, "recovered lineage lacks source identity")
                public_dates = [_day(value) for value in list(row.source_ann_dates) + list(row.source_f_ann_dates)]
                require(public_dates and all(pd.notna(value) for value in public_dates), "recovered lineage publication missing")
                require(_day(row.selected_public_date) == max(public_dates), "financial max-ann/fann publication differs")
                _same_time(row.selected_available_at, _eod(max(public_dates)), "financial source availability differs")
                times.append(_time(row.selected_available_at))
            elif row.evidence_kind == "timing-only-disclosure":
                require(not row.amounts and all(value == "unrecoverable_disclosed_period" for value in row.statuses.values()), "timing-only disclosure contains amounts")
                _same_time(row.selected_available_at, _eod(row.selected_public_date), "disclosure timing differs")
            else:
                require(row.evidence_kind == "missing-component" and not row.amounts, "unknown financial evidence")
            visible = _time(row.selected_available_at)
            require(pd.isna(visible) or visible <= decision, "future financial component in snapshot")
            for field, status in row.statuses.items():
                if status == "ok":
                    _decimal(row.amounts[field])
                else:
                    require(row.amounts.get(field) is None, "unusable component retains monetary value")
        latest_unrecovered = pd.notna(latest) and (pd.isna(recovered) or latest > recovered)
        common = max(times) if times else pd.NaT
        expected_statuses, calculated = {}, {}
        for field in TTM:
            status = ("missing_income_history" if pd.isna(latest) else
                      "unrecoverable_disclosed_period" if latest_unrecovered else _failure([row.statuses[field] for row in income]))
            expected_statuses[field] = status
            require(fin[field + "__status"] == status, "financial field status differs from independent lineage")
            expected_available = pd.NaT if status in {"unrecoverable_disclosed_period", "missing_income_history"} else common
            _same_time(fin[field + "__available_at"], expected_available, "TTM latest-component availability differs")
            if status == "ok":
                inputs = [_decimal(row.amounts[field]) for row in income]
                value = inputs[0] if len(inputs) == 1 else inputs[0] + inputs[1] - inputs[2]
                _near(fin[field], value, scale=max(abs(number) for number in inputs))
                calculated[field] = value
                checked += 1
            else:
                require(pd.isna(fin[field]), "invalid/unrecovered TTM produced value")
        gross_status = ("missing_income_history" if pd.isna(latest) else
                        "unrecoverable_disclosed_period" if latest_unrecovered else
                        _failure([expected_statuses["revenue_ttm"], expected_statuses["cogs_ttm"]]))
        require(fin.gross_profit_ttm__status == gross_status, "gross profit status differs")
        _same_time(fin.gross_profit_ttm__available_at,
                   pd.NaT if gross_status in {"missing_income_history", "unrecoverable_disclosed_period"} else common,
                   "gross profit availability differs")
        if gross_status == "ok":
            _near(fin.gross_profit_ttm, calculated["revenue_ttm"] - calculated["cogs_ttm"],
                  scale=max(abs(calculated["revenue_ttm"]), abs(calculated["cogs_ttm"])))
            checked += 1
        else:
            require(pd.isna(fin.gross_profit_ttm), "unusable gross profit has value")
        cap = parts["market_cap"]
        require(fin.total_market_cap__status == cap.statuses["total_market_cap"], "market-cap status differs")
        _same_time(fin.total_market_cap__available_at, cap.selected_available_at, "market-cap availability differs")
        if fin.total_market_cap__status == "ok":
            require(_decimal(fin.total_market_cap) > 0, "nonpositive market cap")
            _near(fin.total_market_cap, cap.amounts["total_market_cap"])
            require(day.tz_localize(TZ) + pd.Timedelta(hours=15) <= _time(cap.selected_available_at) <= decision,
                    "market cap not from dated close-observable batch")
        else:
            require(pd.isna(fin.total_market_cap), "unusable market cap has value")
        known_times = [_time(fin[name + "__available_at"]) for name in FINANCIAL if fin[name + "__status"] == "ok"]
        _same_time(fin.available_at, max(known_times) if known_times else pd.NaT, "financial available summary differs")
    return checked


def _present(value):
    if isinstance(value, (dict, list, tuple)):
        return True
    return value is not None and not bool(pd.isna(value)) and (not isinstance(value, str) or bool(value.strip()))


def _conditional(event):
    fields = ("eligibility_no_acquisition_window", "eligibility_model_scope", "eligibility_additional_conditions",
              "eligibility_conditions", "frozen_schedule_scope_proof", "frozen_scope_proof", "conditional_entitlement")
    return any(_present(event.get(name)) and event.get(name) is not False for name in fields)


def _unresolved_affects(event, start, end):
    if event.get("reasons") and not set(event["reasons"]).difference(EXECUTION_ONLY):
        return False
    source = event.get("known_source_evidence") or {}
    ex = _day((source.get("dates") or {}).get("official_ex_date"))
    if pd.isna(ex) and source.get("no_ex_rights") is not True:
        ex = _day(event.get("ex_date"))
    record = _day(event.get("record_date"))
    return start < ex <= end if pd.notna(ex) else start <= record < end if pd.notna(record) else True


def _wealth(actions, start, end):
    relevant = [row for row in actions if start < _day(row.get("ex_date")) <= end]
    require(len({_day(row["ex_date"]) for row in relevant}) == len(relevant), "ok label crosses duplicate actions")
    history = [(start, Decimal(1))]
    lots, cash = [(Decimal(1), start, False)], Decimal(0)
    conditional = False
    for event in sorted(relevant, key=lambda row: _day(row["ex_date"])):
        ex, record = _day(event["ex_date"]), _day(event.get("record_date"))
        require(pd.notna(record) and record < ex, "ok label crosses unknown/invalid record date")
        require(_present(event.get("source_ref")), "ok label action lacks source")
        rate, multiplier = _decimal(event["cash_per_share"]), _decimal(event["share_multiplier"])
        require(rate >= 0 and multiplier > 0, "ok label crosses invalid action terms")
        if _conditional(event):
            window = event.get("eligibility_no_acquisition_window")
            require(isinstance(window, dict) and set(window) == {"start", "end"}, "conditional label lacks unit-entry proof")
            lower, upper = _day(window["start"]), _day(window["end"])
            require(pd.notna(lower) and pd.notna(upper) and start < lower <= upper <= record,
                    "conditional initial unit acquired inside exclusion window")
            require(not any(_present(event.get(key)) for key in ("eligibility_conditions", "eligibility_additional_conditions")),
                    "conditional additional terms unresolved")
            conditional = True
        registered = next((quantity for date, quantity in reversed(history) if date <= record), Decimal(0))
        cash += registered * rate
        if registered and multiplier != 1:
            availability = _day(event.get("share_available_date"))
            unknown = pd.isna(availability)
            boundary = ex if unknown else availability
            require(boundary >= ex, "share availability precedes economic ex-date")
            if multiplier > 1:
                lots.append((registered * (multiplier - 1), boundary, unknown))
            else:
                require(registered == sum(lot[0] for lot in lots), "unmodeled overlapping consolidation")
                lots = [(quantity * multiplier, max(unlock, boundary), old_unknown or unknown)
                        for quantity, unlock, old_unknown in lots]
        history.append((ex, sum(lot[0] for lot in lots)))
    return dict(shares=sum(lot[0] for lot in lots), cash=cash,
                locked=sum((quantity for quantity, unlock, _ in lots if unlock > end), Decimal(0)),
                unknown=sum((quantity for quantity, _, unknown in lots if unknown), Decimal(0)), conditional=conditional)


def validate_frames(frames, *, symbol, observed, definitions, calendar, as_of, raw_opens, events):
    observed, calendar = pd.DatetimeIndex(observed), pd.DatetimeIndex(calendar)
    factors = [row["id"] for row in definitions]
    horizons = [5, 20, 60]
    for name, key, categories in (("features", "forecast_date", ("factor_id", factors)),
            ("labels", "forecast_date", ("horizon", horizons)), ("context", "forecast_date", None),
            ("financial", "observation_date", None)):
        _grid(frames[name], symbol, observed, key, categories)
    require(frames["financial_lineage"].symbol.eq(symbol).all(), "financial lineage security differs")
    context = frames["context"].set_index("forecast_date")
    scopes = set(context.instrument_scope)
    require(len(scopes) == 1, "instrument scope changes across same security")
    ordinary = scopes == {"ordinary_a_share"}
    require(context.ordinary_a_share.eq(ordinary).all(), "ordinary-share scope flag differs")
    require(context.cohort_eligible.eq(context.historical_member & ordinary).all(), "cohort eligibility differs")
    financial_checks = validate_financial(frames["financial"], frames["financial_lineage"], observed)
    financial = frames["financial"].set_index("observation_date")
    feature = frames["features"]
    definitions_by_id = {row["id"]: row for row in definitions}
    ratio_checks = 0
    for row in feature.itertuples(index=False):
        day, definition = pd.Timestamp(row.forecast_date), definitions_by_id[row.factor_id]
        decide = day.tz_localize(TZ) + pd.Timedelta(days=1)
        _same_time(row.decision_at, decide, "feature decision time differs")
        require(row.factor_version == definition["version"], "factor version differs")
        finite, visible = bool(np.isfinite(row.value)), _time(row.available_at)
        ok = row.feature_status == "ok"
        require(finite == ok, "feature finite/status mismatch")
        eligible = ok and pd.notna(visible) and visible <= decide
        require(bool(row.feature_eligible) == eligible and (not ok or eligible), "feature temporal eligibility differs")
        if not ordinary:
            require(row.feature_status == "unsupported_instrument_units" and not finite and pd.isna(visible), "unsupported instrument entered feature grid")
            continue
        operator = definition["implementation"]
        operator = operator["operator"] if isinstance(operator, dict) else operator
        if operator == "ratio":
            fin = financial.loc[day]
            left, right = (definition["parameters"][key] for key in ("numerator", "denominator"))
            usable = fin[left + "__status"] == fin[right + "__status"] == "ok"
            denominator = _decimal(fin[right]) if usable else Decimal(0)
            usable = usable and denominator > 0
            require(ok == usable, "ratio feature does not respect financial field states")
            if usable:
                _near(row.value, _decimal(fin[left]) / denominator, ratio=True)
                _same_time(visible, max(_time(fin[left + "__available_at"]), _time(fin[right + "__available_at"])), "ratio feature availability differs")
                ratio_checks += 1
        elif ok:
            skip = definition.get("parameters", {}).get("skip", 0) if operator == "cumulative_return" else 0
            position = calendar.get_loc(day) - skip
            require(position >= 0, "feature has no latest historical input session")
            batch = calendar[position].tz_localize(TZ) + pd.Timedelta(hours=16)
            require(visible >= batch, "feature available before latest required input batch")
    common = feature.groupby("forecast_date").feature_eligible.all()
    require(context.common16_feature_eligible.eq(common.reindex(context.index)).all(), "common16 eligibility differs")
    for day in observed:
        _same_time(context.loc[day, "decision_at"], day.tz_localize(TZ) + pd.Timedelta(days=1), "context decision time differs")
        if financial.loc[day, "total_market_cap__status"] == "ok":
            _near(context.loc[day, "total_market_cap"], financial.loc[day, "total_market_cap"])
    label_checks, action_checks = 0, 0
    actions, unresolved, lifecycle = (events[name] for name in ("actions", "unresolved", "lifecycle"))
    as_of = _time(as_of)
    for row in frames["labels"].itertuples(index=False):
        day, position = pd.Timestamp(row.forecast_date), calendar.get_loc(row.forecast_date)
        start = calendar[position + 1] if position + 1 < len(calendar) else pd.NaT
        end = calendar[position + 1 + row.horizon] if position + 1 + row.horizon < len(calendar) else pd.NaT
        start_at = start.tz_localize(TZ) + pd.Timedelta(hours=9, minutes=30) if pd.notna(start) else pd.NaT
        end_at = end.tz_localize(TZ) + pd.Timedelta(hours=9, minutes=30) if pd.notna(end) else pd.NaT
        _same_time(row.label_start, start_at, "label start calendar differs")
        _same_time(row.label_end, end_at, "label end calendar differs")
        _same_time(row.as_of, as_of, "label scoring cutoff differs")
        _same_time(row.decision_at, day.tz_localize(TZ) + pd.Timedelta(days=1), "label decision time differs")
        matured = pd.notna(end_at) and end_at < as_of
        require(bool(row.matured) == matured, "label maturity differs")
        require(row.status in {"ok", "blocked", "not_matured"}, "unknown label status")
        if not ordinary:
            require(row.status == "blocked" and "unsupported_instrument_units" in row.reason_codes, "unsupported label units not blocked")
        elif not matured:
            require(row.status == "not_matured", "unmatured outcome became usable")
        if row.status != "ok":
            require(len(row.reason_codes) > 0, "blocked label lacks reason")
            require(all(pd.isna(getattr(row, name)) for name in ("gross_return", "ending_shares", "gross_cash_entitlement", "locked_shares_at_exit", "unknown_availability_shares")), "blocked/not-matured label retains outcome")
            continue
        require(matured and not len(row.reason_codes), "ok label contains failures")
        require(not any(_unresolved_affects(event, start, end) for event in unresolved), "ok label crosses unresolved economic event")
        require(not any(pd.isna(_day(event.get("event_date"))) or _day(event["event_date"]) <= end for event in lifecycle), "ok label crosses unresolved lifecycle")
        require(not any(pd.isna(_day(event.get("ex_date"))) for event in actions), "ok label crosses unlocated action")
        entry, exit_price = _decimal(raw_opens.at[start]), _decimal(raw_opens.at[end])
        require(entry > 0 and exit_price > 0, "label raw price invalid")
        _near(row.entry_price, entry)
        _near(row.exit_price, exit_price)
        wealth = _wealth(actions, start, end)
        _near(row.ending_shares, wealth["shares"], ratio=True)
        _near(row.gross_cash_entitlement, wealth["cash"])
        _near(row.locked_shares_at_exit, wealth["locked"], ratio=True)
        _near(row.unknown_availability_shares, wealth["unknown"], ratio=True)
        _near(row.gross_return, (wealth["shares"] * exit_price + wealth["cash"]) / entry - 1, ratio=True)
        tradability = "availability_unknown" if wealth["unknown"] > 0 else "locked_units" if wealth["locked"] > 0 else "price_only"
        require(row.exit_tradability == tradability, "gross label exit descriptor differs")
        require(row.conditional_check == ("proven_unit_entry_before_window" if wealth["conditional"] else "not_applicable"), "conditional unit proof differs")
        label_checks += 1
        action_checks += int(any(start < _day(event["ex_date"]) <= end for event in actions))
    return dict(feature_rows=len(feature), label_rows=len(frames["labels"]), financial_ttm_checks=financial_checks,
        ratio_checks=ratio_checks, label_wealth_checks=label_checks, label_action_checks=action_checks,
        feature_status_counts={name: {status: int(count) for status, count in group.feature_status.value_counts().items()}
            for name, group in feature.groupby("factor_id")},
        label_status_counts={str(name): {status: int(count) for status, count in group.status.value_counts().items()}
            for name, group in frames["labels"].groupby("horizon")})


def _normalized_symbol(value):
    return value[7:] + value[:6] if value[6:7] == "." else value


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify(directory, *, gross_dir=None, qlib_root=None, store=None, symbols=None, output=None):
    directory = Path(directory)
    verifier_hash = sha256(Path(__file__))
    output = Path(output) if output is not None else directory / "acceptance.json"
    summary_path = directory / "summary.json"
    summary_hash = sha256(summary_path)
    summary = _json(summary_path)
    require(summary.get("status") == "complete-input-materialization-pending-independent-acceptance", "input materialization incomplete")
    contract_path = HERE / "evaluation-contract.json"
    contract, catalog = _json(contract_path), _json(HERE / "catalog.json")
    qlib_root = Path(qlib_root) if qlib_root is not None else data_path("qlib/cn_data")
    store = store if store is not None else ResearchDataStore()
    calendar_path = qlib_root / "calendars/day.txt"
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar_path.read_text().splitlines()))
    anchor = calendar.get_loc(pd.Timestamp(contract["timing"]["observation_anchor"]))
    track = next(row for row in contract["data_tracks"] if row["id"] == "common-combination")
    observed = calendar[anchor::contract["timing"]["primary_observation_stride_sessions"]]
    observed = observed[(observed >= track["feature_start"]) & (observed <= track["end"])]
    require(len(observed) == 107, "registered initial observation grid changed")
    factors = contract["catalog"]["factor_ids"]
    require(len(factors) == 16 and len(set(factors)) == 16, "initial factor registry differs")
    definitions = [next(item for item in catalog["factors"] if item["id"] == name) for name in factors]
    symbol_path = ROOT / "studies/personal-active-quant/inputs/h1-review.json"
    registered = sorted(_normalized_symbol(item) for item in _json(symbol_path)["symbols"])
    require(len(registered) == 1403 and len(set(registered)) == 1403, "registered1403 source scope differs")
    requested = registered if symbols is None else sorted(_normalized_symbol(item) for item in symbols)
    require(requested and len(set(requested)) == len(requested) and set(requested) <= set(registered), "invalid explicit source subset")
    require(summary["requested_symbols"] == len(requested) and summary["observations"] == len(observed), "summary symbol/date grid differs")
    require(summary["requested_scope"] == ("registered-historical800-inputs" if symbols is None else "explicit-source-subset"), "summary scope declaration differs")
    require(summary["factors"] == factors and summary["horizons"] == [5, 20, 60], "summary factor/horizon grid differs")
    for name, multiplier in (("feature_rows", 16), ("label_rows", 3), ("context_rows", 1)):
        require(summary[name] == len(requested) * len(observed) * multiplier, "summary declared row count differs")
    require(all(summary.get(name) is False for name in ("computed_ic", "computed_models", "computed_strategy_returns", "outer_test_metrics_released")), "materialization contains undeclared statistical consumption")
    versions = summary["versions"]
    require(hashlib.sha256(json.dumps(versions, sort_keys=True).encode()).hexdigest() == summary["run_signature"], "run signature differs")
    for name, fingerprint in versions["source_sha256"].items():
        require(sha256(_source_path(ROOT, name)) == fingerprint, "materialization source differs")
    require(versions["evaluation_contract_sha256"] == sha256(contract_path), "evaluation contract changed")
    require(versions["symbols_sha256"] == sha256(symbol_path), "registered security source changed")
    require(versions["calendar_sha256"] == sha256(calendar_path), "provider calendar changed")
    require(versions["observed_dates_sha256"] == hashlib.sha256("\n".join(observed.strftime("%Y-%m-%d")).encode()).hexdigest(), "observed grid fingerprint differs")
    require(summary["income"]["request_scope_complete"] is True and summary["income"]["requested_report_types"] == ["1", "4", "5"], "income request scope incomplete")
    require(summary["income"]["input_version"] == versions["income_input_version"], "income version identity differs")
    for name, fingerprint in versions["dataset_manifest_sha256"].items():
        require(sha256(store.manifest_path(name)) == fingerprint, "source dataset manifest changed")
    for index, name in (("SH000300", "csi300.txt"), ("SH000905", "csi500.txt")):
        require(sha256(qlib_root / "instruments" / name) == versions["membership_sha256"][index], "historical membership source changed")
    gross_dir = Path(gross_dir) if gross_dir is not None else data_path("quant-research/experiments/factor-research/gross-prewarmup")
    gross_summary_path = gross_dir / "summary.json"
    require(sha256(gross_summary_path) == versions["gross_summary_sha256"], "gross source bundle changed")
    gross_summary = _json(gross_summary_path)
    events = {name: defaultdict(list) for name in ("actions", "unresolved", "lifecycle")}
    for name, fingerprint in gross_summary["artifacts_sha256"].items():
        require(sha256(gross_dir / (name + ".json")) == fingerprint, "gross source artifact changed")
        if name in events:
            for row in _json(gross_dir / (name + ".json")):
                events[name][row["symbol"]].append(row)
    partitions = summary["partitions"]
    require(sorted(row["symbol"] for row in partitions) == requested, "partition security scope differs")
    totals, scopes, cohort = Counter(), Counter(), Counter()
    feature_counts = {view: {name: Counter() for name in factors} for view in ("all_requested", "historical_ordinary_a")}
    label_counts = {str(horizon): Counter() for horizon in (5, 20, 60)}
    financial_counts = {name: Counter() for name in FINANCIAL}
    selected_income_types, tri_counts = Counter(), Counter()
    for partition in partitions:
        symbol, artifacts = partition["symbol"], partition["artifacts"]
        require(set(artifacts) == ARTIFACTS, "partition artifact set differs")
        frames = {name: read_artifact(directory, artifact) for name, artifact in artifacts.items() if name != "source_audit"}
        audit_path = _source_path(directory, artifacts["source_audit"]["path"])
        require(sha256(audit_path) == artifacts["source_audit"]["sha256"], "source audit changed")
        audit = _json(audit_path)
        require(audit["symbol"] == symbol, "source audit security differs")
        qlib_audit = audit["market"]["qlib"]["fields_sha256"]
        for field, fingerprint in qlib_audit.items():
            require(sha256(qlib_root / "features" / symbol.lower() / (field + ".day.bin")) == fingerprint, "raw market binary differs")
        raw = read_qlib_daily(qlib_root, symbol, calendar).set_index("trade_date")
        raw_open = (raw.open / raw.factor.where(raw.factor.gt(0))).round(2)
        counts = validate_frames(frames, symbol=symbol, observed=observed, definitions=definitions,
            calendar=calendar, as_of=(_eod(contract["timing"]["data_as_of"])
                if len(contract["timing"]["data_as_of"]) == 10 else _time(contract["timing"]["data_as_of"])), raw_opens=raw_open,
            events={name: grouped[symbol] for name, grouped in events.items()})
        totals.update({name: value for name, value in counts.items() if name.endswith("checks") or name.endswith("rows")})
        context = frames["context"]
        for name in FINANCIAL:
            financial_counts[name].update(frames["financial"][name + "__status"])
        lineage = frames["financial_lineage"]
        selected_income_types.update(lineage.loc[lineage.evidence_kind.eq("recovered-income-version"), "selected_report_type"])
        tri_counts.update(context.tri_status)
        require(set(context.instrument_scope) == {audit["instrument_scope"]}, "source scope and context differ")
        scopes[audit["instrument_scope"]] += 1
        ordinary_dates = set(context.loc[context.cohort_eligible, "forecast_date"])
        for view, frame in (("all_requested", frames["features"]),
                ("historical_ordinary_a", frames["features"][frames["features"].forecast_date.isin(ordinary_dates)])):
            for name, group in frame.groupby("factor_id"):
                feature_counts[view][name].update(group.feature_status)
        for horizon, counts_by_status in counts["label_status_counts"].items():
            label_counts[horizon].update(counts_by_status)
        cohort.update(all_requested_rows=len(context), historical_member_rows=int(context.historical_member.sum()),
            ordinary_member_rows=int(context.cohort_eligible.sum()),
            common16_ordinary_member_rows=int((context.cohort_eligible & context.common16_feature_eligible).sum()))
    feature_counts = {view: {name: dict(counts) for name, counts in rows.items()} for view, rows in feature_counts.items()}
    label_counts = {name: dict(counts) for name, counts in label_counts.items()}
    require(feature_counts == summary["feature_status_counts"], "feature coverage differs from declared census")
    require(label_counts == summary["label_status_counts"], "label coverage differs from declared census")
    require(dict(scopes) == summary["instrument_scope_counts"] and dict(cohort) == summary["cohort_coverage"], "cohort census differs")
    require(sha256(summary_path) == summary_hash, "summary changed during independent acceptance")
    require(sha256(Path(__file__)) == verifier_hash, "independent verifier changed during run")
    require(all(sha256(_source_path(ROOT, name)) == fingerprint for name, fingerprint in versions["source_sha256"].items()),
            "materialization source changed during acceptance")
    result = dict(passed=True, summary_sha256=summary_hash, run_signature=summary["run_signature"], verifier_sha256=verifier_hash,
        scope=dict(requested_symbols=len(requested), observations=len(observed), factors=factors, horizons=[5, 20, 60]),
        checked_counts=dict(totals, partitions=len(partitions), partition_artifacts=len(partitions) * 6),
        coverage=dict(feature_status_counts=feature_counts, label_status_counts=label_counts,
            instrument_scope_counts=dict(scopes), cohort_coverage=dict(cohort),
            financial_status_counts={name: dict(counts) for name, counts in financial_counts.items()},
            selected_income_component_types=dict(selected_income_types), tri_status_counts=dict(tri_counts)),
        computed_ic=False, computed_models=False, computed_strategy_returns=False, outer_test_metrics_released=False,
        limitations=["通过仅表示所声明历史CSI800输入范围、可见日和同源版本经济算术验收，不认证完整发行人披露历史。",
            "此入口逐格独立重算6项财务ratio、TTM与标签财富；10项非ratio算子的数值依赖既有算子测试和真实市场/TRI小样本审查，本入口核其完整网格、有限值状态及窗口批次时点，不声称逐格独立重算其值。",
            "财务原件认证仅限既有gold review明确列出的2018H1/Q3五字段；其余lineage为供应商版本算术，三组件同合并范围未获全域原件认证。",
            "市场批次沿用16:00上海时区B级假设；价格/TRI独立小样本审查另存，不把供应商未来复权因子当执行价格。",
            "标签为不再投资的毛经济财富；锁定和未知可卖状态保留，未认证执行、税费、容量或净账户收益。",
            "blocked、not_matured、CDR及非成员保留完整请求网格；验收不授权从外层成绩重新选择信号。"])
    _write(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=data_path("quant-research/experiments/factor-research/initial-panel"))
    parser.add_argument("--gross-dir", type=Path)
    parser.add_argument("--symbols", nargs="+", help="显式验收物化子集；默认严格完整1403证券")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output if args.output is not None else args.input / "acceptance.json"
    try:
        result = verify(args.input, gross_dir=args.gross_dir, symbols=args.symbols, output=output)
    except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError, InvalidOperation):
        # 不输出原始金额、异常repr、标签统计或个人环境；覆盖旧通过标记。
        result = dict(passed=False, summary_sha256=sha256(args.input / "summary.json") if (args.input / "summary.json").is_file() else None,
                      run_signature=None, scope=None, checked_counts={}, limitations=["输入完整性、时点或独立算术未通过；未输出结果值。"])
        _write(output, result)
        print(json.dumps(result, ensure_ascii=False))
        return 1
    print(json.dumps({key: result[key] for key in ("passed", "summary_sha256", "run_signature", "scope", "checked_counts")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
