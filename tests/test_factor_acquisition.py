"""type5采集合同仅用mock测试，不调用真实接口或读取真实凭据。"""
import json
from pathlib import Path

import pytest

from quant_research.factors import acquisition as acq


SECRET = "synthetic-probe-secret-only-for-tests"
ENDPOINT = "https://example.test/api/tushare"
ROOT = Path(__file__).resolve().parents[1]


def provider(*, code=0, report_type="5", fields=None, items=None, **extra):
    names = list(acq.DEFAULT_FIELDS if fields is None else fields)
    sample = dict(ts_code="601985.SH", ann_date="20180824", f_ann_date="20181213",
                  end_date="20180630", report_type=report_type, comp_type="1",
                  revenue=1000, oper_cost=700, operate_profit=100,
                  n_income=120, n_income_attr_p=110, update_flag="0")
    rows = [[sample.get(name) for name in names]] if items is None else items
    return {"code": code, "msg": "", "data": {"fields": names, "items": rows}, **extra}


def response(payload, status=200):
    return acq.HTTPResponse(status, json.dumps(payload).encode())


class MockPost:
    def __init__(self, result):
        self.result, self.calls = result, []

    def __call__(self, url, payload, timeout, max_response_bytes):
        self.calls.append((url, payload, timeout, max_response_bytes))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def client(tmp_path, result=None, **kwargs):
    post = MockPost(response(provider()) if result is None else result)
    return acq.Type5ProbeClient(ENDPOINT, SECRET, tmp_path, transport=post, **kwargs), post


def test_exact_type5_request_and_success_do_not_claim_original_vintage(tmp_path):
    probe, post = client(tmp_path)
    result = probe.probe("601985.SH", "20180630")
    assert result["status"] == "success"
    assert result["vintage_verified"] is False
    assert result["row_count"] == 1
    sent = post.calls[0][1]
    assert sent["api_name"] == "income"
    assert sent["token"] == SECRET
    assert sent["params"] == {"ts_code": "601985.SH", "period": "20180630", "report_type": "5"}
    assert sent["fields"].split(",") == list(acq.DEFAULT_FIELDS)
    assert len(acq.DEFAULT_FIELDS) == 12


@pytest.mark.parametrize("url", [
    "http://example.test/api", "https://user:pass@example.test/api",
    "https://user@example.test/api", "https://example.test/api?token=unsafe",
    "https://example.test/api?anything=1", "https://example.test/api#secret",
    "https://example.test:bad/api",
])
def test_unsafe_or_ambiguous_endpoint_is_rejected_before_network(tmp_path, url):
    post = MockPost(response(provider()))
    with pytest.raises(ValueError):
        acq.Type5ProbeClient(url, SECRET, tmp_path, transport=post)
    assert post.calls == []


def test_endpoint_containing_the_supplied_secret_is_not_persisted(tmp_path):
    with pytest.raises(ValueError):
        acq.Type5ProbeClient("https://example.test/" + SECRET, SECRET, tmp_path)
    assert not list(tmp_path.iterdir())


def test_cache_identity_does_not_depend_on_token_and_no_echo_credentials_are_cached(tmp_path):
    names = list(acq.DEFAULT_FIELDS) + ["token", "Authorization", "Cookie"]
    original = provider()
    row = original["data"]["items"][0] + [SECRET, "Bearer " + SECRET, "session=" + SECRET]
    payload = provider(fields=names, items=[row], token=SECRET,
                       auth={"key": SECRET}, cookie=SECRET)
    payload["msg"] = "Authorization: " + SECRET
    first, _ = client(tmp_path, response(payload))
    result = first.probe("601985.SH", "20180630")
    other_secret = "different-synthetic-secret-not-a-real-key"
    no_post = MockPost(RuntimeError("must not call network"))
    second = acq.Type5ProbeClient(ENDPOINT, other_secret, tmp_path, transport=no_post)
    reused = second.probe("601985.SH", "20180630")
    assert reused["cache_id"] == result["cache_id"]
    assert reused["cache_hit"] is True
    assert no_post.calls == []
    stored = json.loads(next(tmp_path.glob("*.json")).read_text())
    content = json.dumps(stored)
    assert SECRET not in content and other_secret not in content
    assert "Authorization" not in content and "Cookie" not in content
    assert "token" not in content and "\"auth\"" not in content.lower()
    assert len(stored["response_fields"]) == 12


@pytest.mark.parametrize("change,field", [
    ({"report_type": "1"}, "report_type"),
    ({"ts_code": "600519.SH"}, "ts_code"),
    ({"end_date": "20180930"}, "end_date"),
])
def test_proxy_ignoring_exact_request_is_not_claimed_as_type5(tmp_path, change, field):
    payload = provider()
    row = payload["data"]["items"][0]
    for key, value in change.items():
        row[payload["data"]["fields"].index(key)] = value
    probe, _ = client(tmp_path, response(payload))
    result = probe.probe("601985.SH", "20180630")
    assert result["status"] == "identity_mismatch"
    assert field in result["identity_mismatch_fields"]
    assert result["items"] == []
    assert result["vintage_verified"] is False


def test_valid_empty_query_is_retained_and_never_falls_back_to_type1(tmp_path):
    probe, post = client(tmp_path, response(provider(items=[])))
    result = probe.probe("601985.SH", "20180630")
    assert result["status"] == "empty"
    assert result["row_count"] == 0
    assert len(post.calls) == 1
    assert post.calls[0][1]["params"]["report_type"] == "5"


def test_missing_nonidentity_columns_are_pending_without_fabricated_values(tmp_path):
    names = [name for name in acq.DEFAULT_FIELDS if name not in {"oper_cost", "update_flag"}]
    probe, _ = client(tmp_path, response(provider(fields=names)))
    result = probe.probe("601985.SH", "20180630")
    assert result["status"] == "success"
    assert {"oper_cost", "update_flag"}.issubset(result["pending_fields"])
    assert "oper_cost" not in result["response_fields"]
    assert len(result["items"][0]) == len(names)


def test_missing_amount_and_publication_values_stay_unknown(tmp_path):
    payload = provider()
    for field in ["n_income", "f_ann_date"]:
        payload["data"]["items"][0][payload["data"]["fields"].index(field)] = None
    probe, _ = client(tmp_path, response(payload))
    result = probe.probe("601985.SH", "20180630")
    assert result["status"] == "success"
    assert {"n_income", "f_ann_date"}.issubset(result["pending_fields"])
    assert result["items"][0][result["response_fields"].index("n_income")] is None


@pytest.mark.parametrize("payload", [
    {"code": 0, "data": {"fields": ["ts_code"], "items": [["601985.SH"]]}},
    {"code": 0, "data": {"fields": ["ts_code", "ts_code"], "items": [["601985.SH", "601985.SH"]]}},
    {"code": 0, "data": {"fields": ["ts_code"], "items": [{}]}},
    {"code": 0, "data": {"fields": ["ts_code"], "items": [["601985.SH", "extra"]]}},
    {"code": 0, "data": {"fields": [], "items": "not-a-list"}},
])
def test_invalid_response_row_contract_has_an_explicit_state(tmp_path, payload):
    probe, _ = client(tmp_path, response(payload))
    assert probe.probe("601985.SH", "20180630")["status"] == "invalid_rows"


@pytest.mark.parametrize("raw,status", [
    (acq.HTTPResponse(200, b"not-json"), "invalid_json"),
    (acq.HTTPResponse(503, b"unavailable"), "http_error"),
    (acq.HTTPResponse(403, b"denied"), "permission_denied"),
    (response({"code": 2002, "msg": "secret=" + SECRET}), "permission_denied"),
    (response({"code": 9876, "msg": "secret=" + SECRET}), "api_error"),
    (response({"code": False, "data": None}), "invalid_response"),
])
def test_transport_and_api_statuses_are_explicit_and_messages_are_not_leaked(tmp_path, raw, status):
    probe, _ = client(tmp_path, raw)
    result = probe.probe("601985.SH", "20180630")
    assert result["status"] == status
    assert SECRET not in json.dumps(result)
    assert SECRET not in next(tmp_path.glob("*.json")).read_text()


def test_exception_repr_is_never_cached_or_printed(tmp_path, capsys):
    probe, _ = client(tmp_path, RuntimeError("request body contains " + SECRET))
    result = probe.probe("601985.SH", "20180630")
    assert result["status"] == "transport_error"
    assert SECRET not in next(tmp_path.glob("*.json")).read_text()
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err


def test_response_byte_limit_and_possible_row_truncation_are_not_success(tmp_path):
    probe, _ = client(tmp_path / "bytes", acq.HTTPResponse(200, b"x" * 201), max_response_bytes=200)
    assert probe.probe("601985.SH", "20180630")["status"] == "response_too_large"
    payload = provider()
    payload["data"]["items"] *= 2
    probe, _ = client(tmp_path / "rows", response(payload), max_rows=2)
    assert probe.probe("601985.SH", "20180630")["status"] == "potential_truncation"


def test_failed_cache_can_be_retried_with_new_permission_without_identity_change(tmp_path):
    first, _ = client(tmp_path, response({"code": 2002}))
    failed = first.probe("601985.SH", "20180630")
    second, post = client(tmp_path)
    success = second.probe("601985.SH", "20180630")
    assert failed["cache_id"] == success["cache_id"]
    assert success["status"] == "success" and len(post.calls) == 1


def test_tampered_cached_identity_is_not_reused(tmp_path):
    first, _ = client(tmp_path)
    first.probe("601985.SH", "20180630")
    path = next(tmp_path.glob("*.json"))
    cached = json.loads(path.read_text())
    cached["items"][0][cached["response_fields"].index("report_type")] = "1"
    path.write_text(json.dumps(cached))
    second, post = client(tmp_path)
    result = second.probe("601985.SH", "20180630")
    assert result["status"] == "success" and len(post.calls) == 1


@pytest.mark.parametrize("symbol,period,fields", [
    ("*", "20180630", None), ("601985.SH", "20180230", None),
    ("601985.SH", "20180630", "ts_code,end_date,report_type"),
    ("601985.SH", "20180630", ""),
])
def test_invalid_request_never_reaches_network(tmp_path, symbol, period, fields):
    probe, post = client(tmp_path)
    with pytest.raises(ValueError):
        probe.probe(symbol, period, fields=fields) if fields is not None else probe.probe(symbol, period)
    assert post.calls == []


def test_request_budget_has_no_automatic_retry_or_broad_grab(tmp_path):
    probe, post = client(tmp_path, max_requests=1)
    probe.probe("601985.SH", "20180630")
    with pytest.raises(ValueError, match="budget"):
        probe.probe("601985.SH", "20180930")
    assert len(post.calls) == 1


def test_tracked_plan_has_exactly_six_data_selected_samples_and_manual_vintage_gate():
    plan = acq.load_probe_plan(ROOT / "studies/factor-research/type5-probe-plan.json")
    assert len(plan["probes"]) == plan["max_requests"] == 6
    assert {(p["ts_code"], p["period"]) for p in plan["probes"]} == {
        ("601985.SH", "20180630"), ("601985.SH", "20180930"),
        ("600143.SH", "20180331"), ("600143.SH", "20181231"),
        ("603019.SH", "20180331"), ("603019.SH", "20181231"),
    }
    assert plan["live_request_performed"] is False
    assert plan["status"] == "mock-tested-not-live-probed"
    assert plan["vintage_verified"] is False


def test_cli_uses_dedicated_environment_and_prints_only_safe_summaries(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(acq.TOKEN_ENV, SECRET)
    post = MockPost(response(provider(items=[])))
    monkeypatch.setattr(acq, "_https_post", post)
    exit_code = acq.main(["--execute", "--endpoint", ENDPOINT, "--cache-dir", str(tmp_path)])
    assert exit_code == 0 and len(post.calls) == 6
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err
    assert "empty" in captured.out


def test_cli_without_execute_only_shows_plan_and_does_not_read_secrets(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(acq.TOKEN_ENV, raising=False)
    def forbidden(*args, **kwargs):
        raise AssertionError("planning must not read credentials or post")
    monkeypatch.setattr(acq.getpass, "getpass", forbidden)
    monkeypatch.setattr(acq, "_https_post", forbidden)
    assert acq.main(["--cache-dir", str(tmp_path)]) == 0
    assert not list(tmp_path.iterdir())
    assert "601985.SH" in capsys.readouterr().out


def test_cli_does_not_echo_unsupported_token_arguments(capsys):
    with pytest.raises(SystemExit):
        acq.main(["--token", SECRET])
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err


@pytest.mark.parametrize("data", [None, {"fields": [], "items": []}])
def test_explicit_zero_data_response_is_empty_not_a_type1_substitute(tmp_path, data):
    probe, post = client(tmp_path, response({"code": 0, "data": data}))
    result = probe.probe("601985.SH", "20180630")
    assert result["status"] == "empty" and result["vintage_verified"] is False
    assert len(post.calls) == 1


def test_standard_library_transport_posts_json_once_with_redirects_disabled(tmp_path, monkeypatch):
    observed = {}
    raw = json.dumps(provider()).encode()
    class Opened:
        status = 200
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self, count):
            observed["read_count"] = count
            return raw
    class Opener:
        def open(self, request, timeout):
            observed["request"] = request
            return Opened()
    def opener(*handlers):
        assert any(isinstance(handler, acq._NoRedirect) for handler in handlers)
        return Opener()
    monkeypatch.setattr(acq.urllib.request, "build_opener", opener)
    probe = acq.Type5ProbeClient(ENDPOINT, SECRET, tmp_path)
    assert probe.probe("601985.SH", "20180630")["status"] == "success"
    request = observed["request"]
    assert request.get_method() == "POST" and request.full_url == ENDPOINT
    assert json.loads(request.data)["token"] == SECRET
    assert observed["read_count"] == probe.max_response_bytes + 1
    assert acq._NoRedirect().redirect_request(None, None, 307, "", {}, "https://other.test") is None


def test_cache_hit_preserves_original_fetch_time_and_rejects_nonzero_api_code(tmp_path):
    first, _ = client(tmp_path)
    initial = first.probe("601985.SH", "20180630")
    again, post = client(tmp_path)
    cached = again.probe("601985.SH", "20180630")
    assert not post.calls
    assert cached["requested_at_utc"] == initial["requested_at_utc"]
    path = next(tmp_path.glob("*.json"))
    record = json.loads(path.read_text())
    record["api_code"] = 2002
    path.write_text(json.dumps(record))
    retry, new_post = client(tmp_path)
    assert retry.probe("601985.SH", "20180630")["status"] == "success"
    assert len(new_post.calls) == 1


def test_receipt_is_redacted_even_if_caller_supplies_bad_plan_identifiers(tmp_path):
    probe, _ = client(tmp_path, response(provider(items=[])))
    result = acq.run_probe_plan({"plan_id": SECRET, "fields": list(acq.DEFAULT_FIELDS),
        "probes": [{"id": SECRET, "ts_code": "601985.SH", "period": "20180630"}]}, probe)
    assert SECRET not in json.dumps(result)


def test_noninteractive_execute_without_private_environment_does_not_prompt(tmp_path, monkeypatch):
    monkeypatch.delenv(acq.TOKEN_ENV, raising=False)
    monkeypatch.setattr(acq.sys.stdin, "isatty", lambda: False)
    def forbidden(*args, **kwargs):
        raise AssertionError("must not prompt or access service")
    monkeypatch.setattr(acq.getpass, "getpass", forbidden)
    monkeypatch.setattr(acq, "_https_post", forbidden)
    assert acq.main(["--execute", "--endpoint", ENDPOINT, "--cache-dir", str(tmp_path)]) == 2
    assert not list(tmp_path.iterdir())
