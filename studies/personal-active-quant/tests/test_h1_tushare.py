"""兼容中转适配器的安全和原始事件链测试；全部使用本地假响应。"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "h1_tushare.py"
SECRET = "mock-private-token-do-not-persist"


@pytest.fixture
def module():
    spec = importlib.util.spec_from_file_location("personal_h1_tushare", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class Reply:
    def __init__(self, payload=None, status=200, body=None):
        self.status_code = status
        self.body = body if body is not None else json.dumps(payload).encode()
        self.closed = False

    def iter_content(self, chunk_size):
        yield self.body

    def close(self):
        self.closed = True


def response(fields=None, items=None):
    return Reply({"code": 0, "msg": "", "data": {
        "fields": fields or ["ts_code", "ann_date", "end_date"],
        "items": items or [],
    }})


def client(module, tmp_path, transport, **kwargs):
    return module.TushareClient(
        "https://mock.example/api", SECRET, cache_dir=tmp_path,
        transport=transport, limiter=lambda: None, sleep=lambda _: None, **kwargs)


PARAMS = {"ts_code": "002415.SZ", "start_date": "20240101", "end_date": "20251231"}


@pytest.mark.parametrize("endpoint", [
    "http://mock.example", "https://u:p@mock.example", "https://mock.example?token=x",
    "https://mock.example#fragment", "https://mock.example?", "https://mock.example/#",
])
def test_reject_unsafe_endpoint_without_request(module, tmp_path, endpoint):
    with pytest.raises(ValueError):
        module.TushareClient(endpoint, SECRET, cache_dir=tmp_path)


def test_tls_redirect_and_standard_json_contract(module, tmp_path):
    calls = []
    reply = response()

    def transport(url, **kwargs):
        calls.append((url, kwargs))
        return reply

    result = client(module, tmp_path, transport).fetch("express", PARAMS)
    url, options = calls[0]
    assert url == "https://mock.example/api"
    assert options["allow_redirects"] is False and options["verify"] is True
    assert options["stream"] is True
    assert options["json"] == {"api_name": "express", "token": SECRET,
                               "params": PARAMS, "fields": ""}
    assert result["status"] == "empty" and reply.closed
    assert SECRET not in json.dumps(result)
    assert SECRET not in "".join(p.read_text() for p in tmp_path.glob("*.json"))


def test_explicit_original_income_request_does_not_change_default_collection_types(module, tmp_path):
    calls = []
    def transport(url, **kwargs):
        calls.append(kwargs["json"]["params"])
        return response()
    out = client(module, tmp_path, transport).fetch("income", dict(PARAMS, report_type="5"))
    assert out["status"] == "empty" and calls[0]["report_type"] == "5"


def test_default_transport_disables_implicit_environment_credentials(module, tmp_path, monkeypatch):
    import types

    sessions = []

    class Session:
        def __init__(self):
            self.trust_env, self.closed = True, False
            sessions.append(self)

        def post(self, *args, **kwargs):
            assert self.trust_env is False
            return response()

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "requests", types.SimpleNamespace(Session=Session))
    result = module.TushareClient("https://mock.example", SECRET, cache_dir=tmp_path,
                                  limiter=lambda: None).fetch("express", PARAMS)
    assert result["status"] == "empty" and sessions[0].closed


@pytest.mark.parametrize("mode,status", [("exception", "network_error"),
                                         ("provider", "provider_error"),
                                         ("redirect", "redirect_rejected")])
def test_provider_errors_and_credentials_never_escape(module, tmp_path, mode, status):
    def transport(*args, **kwargs):
        if mode == "exception":
            raise RuntimeError("headers/body token=" + SECRET)
        if mode == "redirect":
            return Reply(status=302, body=SECRET.encode())
        return Reply({"code": -2001, "msg": "permission denied token=" + SECRET})

    result = client(module, tmp_path, transport, max_attempts=2).fetch("express", PARAMS)
    assert result["status"] == status
    assert SECRET not in json.dumps(result)
    assert SECRET not in "".join(p.read_text() for p in tmp_path.glob("*.json"))
    assert "headers/body" not in json.dumps(result)


def test_success_payload_is_redacted_too(module, tmp_path):
    result = client(module, tmp_path, lambda *a, **kw: response(
        ["ts_code", "remark"], [["002415.SZ", SECRET]])).fetch("express", PARAMS)
    assert result["items"][0][1] == "[REDACTED]"
    assert SECRET not in json.dumps(result)


def test_quoted_token_cannot_bypass_redaction(module, tmp_path):
    secret = 'quoted-"-token-\\-value'
    transport = lambda *a, **kw: response(["remark"], [["prefix:" + secret]])
    result = module.TushareClient("https://mock.example", secret, cache_dir=tmp_path,
                                  transport=transport, limiter=lambda: None).fetch("express", PARAMS)
    assert result["items"] == [["prefix:[REDACTED]"]]
    assert secret not in str(result)
    assert "quoted-" not in "".join(p.read_text() for p in tmp_path.glob("*.json"))


def test_cache_resume_and_failed_requests_are_retryable(module, tmp_path):
    calls = []

    def transport(*a, **kw):
        calls.append(kw["json"])
        return response()

    first = client(module, tmp_path, transport).fetch("express", PARAMS)
    second = client(module, tmp_path, transport).fetch("express", PARAMS)
    assert first == second and len(calls) == 1
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert first["fetched_at_utc"].endswith("+00:00")
    assert first["params"] == PARAMS


def test_failed_cache_is_not_treated_as_empty_or_success(module, tmp_path):
    failed = client(module, tmp_path, lambda *a, **kw: Reply(status=403)).fetch("express", PARAMS)
    assert failed["status"] == "http_error"
    recovered = client(module, tmp_path, lambda *a, **kw: response()).fetch("express", PARAMS)
    assert recovered["status"] == "empty"


@pytest.mark.parametrize("payload", [
    {"code": 0, "data": None}, {"code": 0, "data": {"fields": ["a"], "items": [[]]}},
    {"code": 0, "data": {"fields": ["a", "a"], "items": []}}, {"code": "0", "data": {}}
])
def test_malformed_payload_cannot_be_classified_as_empty(module, tmp_path, payload):
    result = client(module, tmp_path, lambda *a, **kw: Reply(payload)).fetch("express", PARAMS)
    assert result["status"] == "protocol_error"


def test_finite_retry_and_streamed_response_limit(module, tmp_path):
    calls = []

    def retry(*a, **kw):
        calls.append(1)
        return Reply(status=503, body=SECRET.encode())

    result = client(module, tmp_path, retry, max_attempts=3).fetch("express", PARAMS)
    assert len(calls) == 3 and result["status"] == "http_error"
    result = client(module, tmp_path, lambda *a, **kw: Reply(body=b"x" * 33),
                    max_response_bytes=32).fetch("express", PARAMS)
    assert result["status"] == "response_too_large"


@pytest.mark.parametrize("api,params", [("news", PARAMS), ("cashflow", PARAMS),
    ("income", {**PARAMS, "report_type": "2"}),
    ("express", {**PARAMS, "token": SECRET}),
    ("express", {**PARAMS, "ts_code": "anything"})])
def test_forbidden_api_or_params_never_reach_transport(module, tmp_path, api, params):
    calls = []
    with pytest.raises(ValueError):
        client(module, tmp_path, lambda *a, **kw: calls.append(1)).fetch(api, params)
    assert not calls


def test_conservative_threshold_is_flagged_without_claiming_provider_cap(module, tmp_path):
    fields = ["ts_code", "ann_date", "end_date"]
    items = [["002415.SZ", "20250222", "20241231"]] * module.SAFE_ROW_THRESHOLD
    result = client(module, tmp_path, lambda *a, **kw: response(fields, items)).fetch("express", PARAMS)
    assert result["status"] == "potential_truncation"
    assert len(result["items"]) == len(items)
    assert result["coverage"]["provider_cap"] == "unknown"


def test_collect_explicit_symbols_all_apis_and_annual_announcement_windows(module, tmp_path):
    calls, progress = [], []

    def transport(*a, **kw):
        calls.append(kw["json"])
        return response()

    result = client(module, tmp_path, transport).collect(
        ["002415.SZ"], "20240101", "20250630", workers=2, progress=progress.append,
        date_window="year")
    assert len(result) == len(calls) == 8
    assert {x["params"].get("report_type") for x in calls if x["api_name"] == "income"} == {"1", "4"}
    assert {x["params"]["end_date"] for x in calls} == {"20241231", "20250630"}
    assert len(progress) == 8 and all(set(p) == {"completed", "total", "symbol", "api", "status"} for p in progress)
    with pytest.raises(ValueError):
        client(module, tmp_path, transport).collect(["002415.SZ"], "20240101", "20250630", workers=5)


def test_default_collection_uses_four_requests_and_keeps_parent_during_split(module, tmp_path):
    calls = []

    def transport(*a, **kw):
        payload = kw["json"]
        calls.append(payload)
        if payload["params"]["start_date"] != payload["params"]["end_date"]:
            return response(["ts_code"], [["002415.SZ"]] * module.SAFE_ROW_THRESHOLD)
        return response(["ts_code"], [["002415.SZ"]])

    results = client(module, tmp_path, transport).collect(["002415.SZ"], "20240101", "20240102")
    assert len(results) == len(calls) == 12
    assert sum(r["status"] == "potential_truncation" for r in results) == 4
    assert sum(len(r["items"]) for r in results) == 4 * (module.SAFE_ROW_THRESHOLD + 2)


def test_request_budget_stops_recursive_window_expansion(module, tmp_path):
    transport = lambda *a, **kw: response(["ts_code"], [["002415.SZ"]] * module.SAFE_ROW_THRESHOLD)
    results = client(module, tmp_path, transport).collect(
        ["002415.SZ"], "20240101", "20251231", max_requests=4)
    assert len(results) == 4
    assert all(r["coverage"]["split_budget_exhausted"] for r in results)
    with pytest.raises(ValueError):
        client(module, tmp_path, transport).collect(["002415.SZ"], "20240101", "20251231", max_requests=3)


def test_normalize_preserves_all_versions_units_and_repeated_forecast(module):
    rows = [dict(ts_code="600519.SH", end_date="20241231", ann_date=d,
                 net_profit_min=8570000, net_profit_max=8570000, type="预增")
            for d in ["20250103", "20250113", "20250113"]]
    events = module.normalize_records("forecast", rows)
    assert len(events) == 3
    assert events[0]["value_lower"] == "85700000000"
    assert events[0]["raw_value_lower"] == 8570000 and events[0]["raw_unit"] == "10k-CNY"
    assert events[0]["time_precision"] == "date"
    assert events[0]["available_after"] == "2025-01-04T00:00:00+08:00"
    assert events[1]["status"] == events[2]["status"] == "repeated-information"
    assert all(not e["h1_contract_eligible"] for e in events)


def test_income_metric_scope_and_original_adjusted_versions_are_separate(module):
    rows = [dict(ts_code="002415.SZ", end_date="20240331", ann_date="20240420",
                 f_ann_date="20240420", report_type=r, update_flag="0", n_income_attr_p=v,
                 total_revenue=100, revenue=90, extra_unknown_field="preserve")
            for r, v in [("1", 1915903199.88), ("4", 2000000000)]]
    events = module.normalize_records("income", rows)
    assert len(events) == 6
    assert {e["metric"] for e in events} == {"parent_net_profit", "total_operating_income", "operating_revenue"}
    profits = [e for e in events if e["metric"] == "parent_net_profit"]
    assert [e["raw"]["report_type"] for e in profits] == ["1", "4"]
    assert all(e["raw"]["extra_unknown_field"] == "preserve" for e in events)
    assert any("version-value-conflict" in e["audit_flags"] for e in profits)


def test_express_parent_scope_is_pending_and_update_date_is_not_publication(module):
    event = module.normalize_records("express", [{
        "ts_code": "002415.SZ", "end_date": "20241231", "UPDATE_DATE": "20260121",
        "n_income": 11958811147.26}])[0]
    assert event["metric"] == "net_profit_unverified_scope"
    assert event["published_at"] is None
    assert "missing-publication-date" in event["audit_flags"]
    assert "parent-scope-requires-original" in event["audit_flags"]


def test_unknown_report_type_and_conflicting_same_day_are_audited(module):
    rows = [dict(ts_code="002415.SZ", end_date="20240331", ann_date="20240420",
                 report_type="9", n_income_attr_p=v) for v in [100, 200]]
    events = module.normalize_records("income", rows)
    assert len(events) == 2
    assert all("unknown-report-type" in e["audit_flags"] for e in events)
    assert all("version-value-conflict" in e["audit_flags"] for e in events)


def test_forecast_before_period_end_is_valid_and_income_uses_actual_pub_date(module):
    forecast = module.normalize_records("forecast", [{"ann_date": "20241215", "end_date": "20241231",
        "net_profit_min": 1, "net_profit_max": 2}])[0]
    assert not forecast["audit_flags"]
    income = module.normalize_records("income", [{"ann_date": "20240419", "f_ann_date": "20240420",
        "report_type": "1", "n_income_attr_p": 5}])[0]
    assert income["published_at"] == "2024-04-20T00:00:00+08:00"


def test_coverage_uses_due_dates_and_ipo_without_filling_values(module):
    results = [{"api_name": "income", "params": {"ts_code": "002415.SZ", "report_type": "1",
        "start_date": "20240101", "end_date": "20241030"}, "status": "success",
        "response_fields": ["end_date"], "items": [["20240331"]]}]
    report = module.coverage_report(results, ipo_dates={"002415.SZ": "20240301"})[0]
    assert report["expected_periods"] == ["20240331", "20240630"]
    assert report["missing_or_unresolved_periods"] == ["20240630"]
    assert report["ipo_date_known"]
    assert not module.coverage_report(results)[0]["ipo_date_known"]
    assert report["provider_cap"] == "unknown" and not report["complete_history_proven"]


def test_global_limiter_starts_no_more_than_two_per_second(module, monkeypatch):
    now, starts = [0.0], []
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(module.time, "sleep", lambda delay: now.__setitem__(0, now[0] + delay))
    limiter = module._RateLimiter()
    for _ in range(5):
        limiter()
        starts.append(now[0])
    assert starts == [0, .5, 1, 1.5, 2]


def dividend(**changes):
    return {"ts_code": "002415.SZ", "end_date": "20231231", "div_proc": "实施",
            "ann_date": "20240420", "imp_ann_date": "20240515", "record_date": "20240519",
            "ex_date": "20240520", "pay_date": "20240521", "div_listdate": "20240522",
            "cash_div_tax": .6, "cash_div": .48, "stk_div": .3, "stk_bo_rate": .1,
            "stk_co_rate": .2, **changes}


def test_dividend_request_is_explicit_and_never_sends_financial_date_windows(module, tmp_path):
    calls = []
    def transport(*a, **kw):
        calls.append(kw["json"])
        return response()
    adapter = client(module, tmp_path, transport)
    adapter.fetch("dividend", {"ts_code": "002415.SZ", "ex_date": "20240520"})
    with pytest.raises(ValueError):
        adapter.fetch("dividend", PARAMS)
    results = adapter.collect_dividends(["002415.SZ", "600519.SH"], max_requests=2)
    assert len(results) == 2 and len(calls) == 3
    assert all(set(c["params"]) == {"ts_code"} for c in calls[1:])
    assert results[0]["coverage"]["official_documented_cap"] == 2000
    assert results[0]["coverage"]["provider_cap"] == "unknown"
    with pytest.raises(ValueError):
        adapter.collect_dividends(["002415.SZ", "600519.SH"], max_requests=1)
    adapter.fetch("dividend", {"ex_date": "20240520"})
    with pytest.raises(ValueError):
        adapter.fetch("dividend", {})


def test_dividend_keeps_progress_chain_and_combines_pre_action_entitlements_once(module):
    report = module.normalize_dividend_records([
        dividend(div_proc="预案", imp_ann_date=None), dividend(), dividend(ann_date="20240516")])
    assert len(report["records"]) == 3 and len(report["actions"]) == 1
    assert "not-implemented" in report["records"][0]["exclusion_reasons"]
    assert "duplicate-action-version" in report["records"][2]["exclusion_reasons"]
    action = report["actions"][0]
    assert action["cash_dividend_per_pre_action_share"] == "0.6"
    assert action["share_multiplier"] == "1.3"
    assert action["cash_available_date"] == "2024-05-21"
    assert action["share_available_date"] == "2024-05-22"
    assert action["entitlement_basis"] == "pre-action-share"
    assert report["records"][0]["raw"]["cash_div"] == .48


def test_dividend_stock_tax_components_survive_and_no_par_value_is_assumed(module):
    action = module.normalize_dividend_records([dividend()])["actions"][0]
    assert action["stock_bonus_rate"] == "0.1"
    assert action["capital_conversion_rate"] == "0.2"
    assert action["bonus_tax_par_value_per_share"] is None
    assert action["bonus_tax_basis_source_ref"] is None
    assert action["source_ref"].startswith("tushare-compatible/dividend/")


def test_same_multiplier_with_different_tax_components_is_implemented_conflict(module):
    report = module.normalize_dividend_records([
        dividend(), dividend(stk_bo_rate=.2, stk_co_rate=.1)])
    assert report["actions"] == []
    assert all("implemented-action-conflict" in r["exclusion_reasons"] for r in report["records"])


def test_invalid_stock_tax_components_are_retained_and_excluded(module):
    report = module.normalize_dividend_records([dividend(stk_bo_rate=-.1)])
    assert not report["actions"]
    assert "invalid-stock-bonus-rate" in report["records"][0]["exclusion_reasons"]


@pytest.mark.parametrize("changes,bonus,conversion,derived", [
    ({"stk_bo_rate": None, "stk_co_rate": .3}, "0", "0.3", "stock_bonus_rate"),
    ({"stk_bo_rate": .1, "stk_co_rate": None}, "0.1", "0.2", "capital_conversion_rate"),
])
def test_one_missing_stock_component_is_uniquely_derived_from_known_total(module, changes, bonus, conversion, derived):
    report = module.normalize_dividend_records([dividend(**changes)])
    action = report["actions"][0]
    assert action["stock_bonus_rate"] == bonus and action["capital_conversion_rate"] == conversion
    assert action["derived_fields"] == [derived]
    assert action["stock_component_source"].startswith("derived-total-minus-")
    assert report["records"][0]["raw"]["stk_bo_rate" if derived == "stock_bonus_rate" else "stk_co_rate"] is None


def test_component_derivation_does_not_infer_cash_or_override_invalid_components(module):
    report = module.normalize_dividend_records([dividend(cash_div_tax=None,
        stk_bo_rate=None, stk_co_rate=.3)])
    assert not report["actions"]
    record = report["records"][0]
    assert record["cash_dividend_per_pre_action_share"] is None
    assert record["stock_bonus_rate"] == "0"
    assert "missing-gross-cash-dividend" in record["exclusion_reasons"]
    invalid = module.normalize_dividend_records([dividend(stk_bo_rate=-.1, stk_co_rate=.3)])
    assert not invalid["actions"] and not invalid["records"][0]["derived_fields"]
    inconsistent = module.normalize_dividend_records([dividend(stk_bo_rate=None, stk_co_rate=.4)])
    assert not inconsistent["actions"]
    assert "stock-dividend-component-conflict" in inconsistent["records"][0]["exclusion_reasons"]


def cash_evidence(**changes):
    return {("002415.SZ", "2024-05-20"): {"cash_per_share": 0, "share_multiplier": 1.3,
        "source_ref": "https://money.finance.sina.com.cn/corp/go.php/example#table", **changes}}


def displayed_cash_evidence(**changes):
    return {"cash_per_share": .251407, "share_multiplier": 1., "raw_cash_per_10": "2.51407",
        "source_unit": "gross CNY per 10 pre-action shares",
        "source_ref": "https://money.finance.sina.com.cn/corp/go.php/example#table", **changes}


def test_cash_display_precision_uses_half_last_per_ten_unit_with_absolute_cap(module):
    evidence = displayed_cash_evidence()
    check = module.cash_precision_compatibility("0.2514069", "0.251407", evidence,
                                               share_multiplier=1.)
    assert check["compatible"] and check["comparison"] == "rounded-compatible"
    assert check["difference_cny"] == "-0.0000001"
    assert check["effective_tolerance_cny"] == "0.0000005"
    assert not module.cash_precision_compatibility("0.2514064", "0.251407", evidence,
                                                   share_multiplier=1.)["compatible"]
    finer = module.cash_precision_compatibility("0.2514069", "0.251407",
        displayed_cash_evidence(raw_cash_per_10="2.514070"), share_multiplier=1.)
    assert finer["precision_evidence_valid"] and not finer["compatible"]
    assert finer["effective_tolerance_cny"] == "0.00000005"
    coarse = module.cash_precision_compatibility("0.2499994", ".25",
        displayed_cash_evidence(cash_per_share=.25, raw_cash_per_10="2.5"), share_multiplier=1.)
    assert coarse["precision_evidence_valid"] and not coarse["compatible"]
    assert coarse["effective_tolerance_cny"] == "0.0000005"


@pytest.mark.parametrize("changes", [dict(raw_cash_per_10=None), dict(source_unit="CNY per share"),
    dict(share_multiplier=1.3), dict(source_ref=""), dict(raw_cash_per_10="2.5140690")])
def test_cash_display_precision_requires_raw_unit_source_and_multiplier(module, changes):
    check = module.cash_precision_compatibility(.2514069, .251407,
        displayed_cash_evidence(**changes), share_multiplier=1.)
    assert not check["compatible"]


def test_cash_display_zero_and_special_dividends_remain_exact_or_conflicting(module):
    zero = displayed_cash_evidence(cash_per_share=0., raw_cash_per_10="0.00000")
    assert not module.cash_precision_compatibility("0.000000001", 0, zero,
                                                  share_multiplier=1.)["compatible"]
    special = displayed_cash_evidence(cash_per_share=.5, raw_cash_per_10="5.0")
    assert not module.cash_precision_compatibility(.66, .5, special,
                                                  share_multiplier=1.)["compatible"]


def test_cash_display_compatibility_keeps_original_finer_tushare_amount_and_source(module):
    evidence = displayed_cash_evidence()
    report = module.normalize_dividend_records([dividend(cash_div_tax=.2514069,
        stk_div=0, stk_bo_rate=0, stk_co_rate=0, div_listdate=None)],
        cash_evidence={("002415.SZ", "2024-05-20"): evidence})
    action = report["actions"][0]
    assert action["cash_dividend_per_pre_action_share"] == "0.2514069"
    assert action["cash_amount_source_ref"].startswith("tushare-compatible/")
    assert action["cash_evidence_status"] == "rounded-compatible"
    assert "cash-rounded-compatible" in action["audit_flags"]
    assert action["cash_precision_audit"]["difference_cny"] == "-0.0000001"


def test_cash_display_rule_also_prevents_later_compatible_version_exact_conflict(module):
    rows = [dividend(cash_div_tax=value, stk_div=0, stk_bo_rate=0, stk_co_rate=0,
                     div_listdate=None) for value in [.2514069, .251407]]
    report = module.normalize_dividend_records(rows,
        cash_evidence={("002415.SZ", "2024-05-20"): displayed_cash_evidence()})
    assert len(report["records"]) == 2 and len(report["actions"]) == 1
    assert report["actions"][0]["cash_dividend_per_pre_action_share"] == "0.2514069"
    assert all("implemented-action-conflict" not in r["exclusion_reasons"] for r in report["records"])


def test_explicit_independent_cash_zero_can_fill_unknown_with_matching_share_terms(module):
    raw = dividend(cash_div_tax=None, cash_div=None, pay_date=None, stk_bo_rate=None, stk_co_rate=.3)
    report = module.normalize_dividend_records([raw], cash_evidence=cash_evidence())
    action = report["actions"][0]
    assert action["cash_dividend_per_pre_action_share"] == "0"
    assert action["cash_amount_source_ref"].startswith("https://money.finance.sina.com.cn/")
    assert report["records"][0]["raw"]["cash_div_tax"] is None
    assert "cash_dividend_per_pre_action_share" in action["derived_fields"]


@pytest.mark.parametrize("evidence", [cash_evidence(share_multiplier=1.4),
    cash_evidence(share_multiplier=None), cash_evidence(source_ref=""),
    cash_evidence(cash_per_share=None)])
def test_unknown_cash_is_not_filled_without_explicit_source_and_matching_terms(module, evidence):
    report = module.normalize_dividend_records([dividend(cash_div_tax=None)], cash_evidence=evidence)
    assert not report["actions"]
    assert report["records"][0]["cash_dividend_per_pre_action_share"] is None


def test_independent_cash_conflict_preserves_both_values_without_overwriting(module):
    report = module.normalize_dividend_records([dividend()],
        cash_evidence=cash_evidence(cash_per_share=.7))
    assert not report["actions"]
    record = report["records"][0]
    assert record["cash_dividend_per_pre_action_share"] == "0.6"
    assert record["independent_cash_evidence"]["cash_per_share"] == .7
    assert "independent-cash-amount-conflict" in record["exclusion_reasons"]


def test_invalid_reported_cash_is_not_treated_as_missing_for_independent_fill(module):
    report = module.normalize_dividend_records([dividend(cash_div_tax=-.1)], cash_evidence=cash_evidence())
    assert not report["actions"]
    assert report["records"][0]["raw"]["cash_div_tax"] == -.1
    assert report["records"][0]["cash_dividend_per_pre_action_share"] is None


def test_tax_basis_evidence_requires_explicit_positive_par_and_source_and_keeps_conflicts(module):
    evidence = {("002415.SZ", "2024-05-20"): {"par_value_per_share": 1,
        "source_ref": "https://static.cninfo.com.cn/finalpage/2024-05-15/123.PDF"}}
    action = module.normalize_dividend_records([dividend()], tax_basis_evidence=evidence)["actions"][0]
    assert str(action["bonus_tax_par_value_per_share"]) == "1"
    assert action["bonus_tax_basis_source_ref"] == evidence[("002415.SZ", "2024-05-20")]["source_ref"]
    assert action["bonus_tax_par_value_per_share"] is not None
    conflict = module.normalize_dividend_records([dividend(bonus_tax_par_value_per_share=2,
        bonus_tax_basis_source_ref="https://example.com/original.pdf")], tax_basis_evidence=evidence)
    assert not conflict["actions"]
    assert conflict["records"][0]["bonus_tax_par_value_per_share"] == 2
    assert "bonus-tax-basis-evidence-conflict" in conflict["records"][0]["exclusion_reasons"]


def test_more_complete_compatible_dividend_version_can_supply_stock_tax_components(module):
    report = module.normalize_dividend_records([
        dividend(stk_bo_rate=None, stk_co_rate=None), dividend()])
    assert len(report["actions"]) == 1
    assert report["actions"][0]["stock_bonus_rate"] == "0.1"
    assert report["actions"][0]["capital_conversion_rate"] == "0.2"
    assert len(report["records"]) == 2


def test_offline_dividend_cache_preserves_provenance_and_missing_requests(module, tmp_path):
    public = {"api_name": "dividend", "params": {"ts_code": "002415.SZ"}, "fields": ""}
    import hashlib
    key = hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()
    raw = dividend(stk_div=None, stk_bo_rate=None, stk_co_rate=None)
    fields = list(raw)
    (tmp_path / (key + ".json")).write_text(json.dumps({**public, "status": "success",
        "fetched_at_utc": "2026-11-14T00:00:00+00:00", "response_fields": fields,
        "items": [[raw[k] for k in fields]], "coverage": {}}))
    report = module.load_dividend_cache(tmp_path, ["002415.SZ", "600519.SH"],
        share_multipliers={("002415.SZ", "2024-05-20"): "1.3"})
    assert report["actions"][0]["share_multiplier"] == "1.3"
    assert report["actions"][0]["stock_bonus_rate"] is None
    assert report["records"][0]["cache_file"] == key + ".json"
    assert report["records"][0]["cache_row_index_zero_based"] == 0
    assert report["cache_status_counts"] == {"success": 1, "missing-cache": 1}


def test_explicit_review_accepts_known_date_supplement_and_deduplicates_source_aliases(module, tmp_path):
    import hashlib
    raw = dividend()
    def save(params, status):
        public = {"api_name": "dividend", "params": params, "fields": ""}
        key = hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()
        target = tmp_path / (key + ".json")
        target.write_text(json.dumps({**public, "status": status, "response_fields": list(raw),
            "items": [list(raw.values())], "coverage": {}, "fetched_at_utc": "2026-11-14"}))
        return target
    full = save({"ts_code": "002415.SZ"}, "potential_truncation")
    save({"ts_code": "002415.SZ", "ex_date": "20240520"}, "success")
    review = {"accepted_supplements": [{"ts_code": "002415.SZ", "full_request_status": "potential_truncation",
        "full_request_rows": 1, "full_cache_sha256": hashlib.sha256(full.read_bytes()).hexdigest(),
        "validated_ex_dates": ["2024-05-20"], "check_method": "known-date independent requests",
        "request_count": 1, "all_crosschecks_match": True,
        "coverage_start": "20240101", "coverage_end": "20241231",
        "limitations": ["unknown omitted dates not excluded"]}]}
    without_review = module.load_dividend_cache(tmp_path, ["002415.SZ"], start="20240101", end="20241231")
    assert not without_review.get("accepted_supplement_count")
    report = module.load_dividend_cache(tmp_path, ["002415.SZ"], start="20240101", end="20241231",
                                        review=review)
    assert report["accepted_supplement_count"] == 1
    assert report["cache_status_counts"] == {"potential_truncation": 1}
    assert len(report["records"]) == 1 and len(report["actions"]) == 1
    assert len(report["records"][0]["cache_source_aliases"]) == 2
    assert report["cache_sources"][0]["effective_coverage_status"] == "accepted-known-date-supplement"
    review["accepted_supplements"][0]["all_crosschecks_match"] = False
    rejected = module.load_dividend_cache(tmp_path, ["002415.SZ"], start="20240101", end="20241231", review=review)
    assert not rejected["accepted_supplement_count"]


def test_review_cannot_skip_a_known_implemented_date_or_accept_stale_full_cache(module, tmp_path):
    import hashlib
    raw = dividend()
    public = {"api_name": "dividend", "params": {"ts_code": "002415.SZ"}, "fields": ""}
    key = hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()
    (tmp_path / (key + ".json")).write_text(json.dumps({**public, "status": "potential_truncation",
        "response_fields": list(raw), "items": [list(raw.values())], "coverage": {}}))
    entry = dict(ts_code="002415.SZ", full_request_status="potential_truncation", full_request_rows=1,
        validated_ex_dates=[], request_count=0, all_crosschecks_match=True, check_method="test")
    report = module.load_dividend_cache(tmp_path, ["002415.SZ"], start="20240101", end="20241231",
        review={"accepted_supplements": [entry]})
    assert not report["accepted_supplement_count"]
    assert report["cache_sources"][0]["review_rejection_reason"] == "unvalidated-known-ex-date"


@pytest.mark.parametrize("changes,reason", [
    ({"pay_date": None}, "missing-pay-date"),
    ({"div_listdate": None}, "missing-share-available-date"),
    ({"stk_div": None}, "missing-stock-dividend-rate"),
    ({"cash_div_tax": None}, "missing-gross-cash-dividend"),
    ({"stk_div": .4}, "stock-dividend-component-conflict"),
    ({"ex_date": None}, "invalid-ex-date"),
    ({"record_date": None}, "missing-record-date"),
])
def test_incomplete_dividend_is_retained_but_not_executable(module, changes, reason):
    report = module.normalize_dividend_records([dividend(**changes)])
    assert report["actions"] == []
    assert reason in report["records"][0]["exclusion_reasons"]


def test_conflicting_implemented_versions_do_not_overwrite_or_pay_twice(module):
    report = module.normalize_dividend_records([dividend(), dividend(cash_div_tax=.7)])
    assert not report["actions"]
    assert all("implemented-action-conflict" in r["exclusion_reasons"] for r in report["records"])


def test_dividend_external_multiplier_can_cross_fill_but_never_silently_override(module):
    external = {("002415.SZ", "2024-05-20"): "1.3"}
    report = module.normalize_dividend_records([dividend(stk_div=None, stk_bo_rate=None, stk_co_rate=None)],
                                               share_multipliers=external)
    assert report["actions"][0]["share_multiplier"] == "1.3"
    assert report["actions"][0]["share_multiplier_source"] == "external-crosscheck"
    report = module.normalize_dividend_records([dividend()], share_multipliers={
        ("002415.SZ", "2024-05-20"): "1.4"})
    assert not report["actions"]
    assert "external-share-multiplier-conflict" in report["records"][0]["exclusion_reasons"]


def test_dividend_ex_date_filter_is_local_and_unknown_components_are_not_zero(module):
    row = dividend(stk_bo_rate=None, stk_co_rate=None)
    report = module.normalize_dividend_records([row], start="20240521", end="20240531")
    assert not report["actions"] and len(report["records"]) == 1
    assert "outside-ex-date-range" in report["records"][0]["exclusion_reasons"]
    report = module.normalize_dividend_records([row])
    assert report["actions"][0]["share_multiplier"] == "1.3"
    assert "stock-components-unavailable" in report["records"][0]["audit_flags"]


def test_dividend_cash_only_needs_no_stock_listing_date_and_decimal_versions_match(module):
    rows = [dividend(stk_div=0, stk_bo_rate=0, stk_co_rate=0, div_listdate=None, cash_div_tax=v)
            for v in ["0.60", ".6"]]
    report = module.normalize_dividend_records(rows)
    assert len(report["actions"]) == 1
    assert report["actions"][0]["share_multiplier"] == "1"
    assert report["actions"][0]["share_available_date"] is None


def test_dividend_malformed_stock_or_earlier_availability_is_not_silently_repaired(module):
    report = module.normalize_dividend_records([dividend(stk_div=-.3)], share_multipliers={
        ("002415.SZ", "2024-05-20"): "1.3"})
    assert not report["actions"]
    assert "invalid-stock-dividend-rate" in report["records"][0]["exclusion_reasons"]
    report = module.normalize_dividend_records([dividend(pay_date="20240518")])
    assert not report["actions"]
    assert "payment-before-ex-date" in report["records"][0]["exclusion_reasons"]
