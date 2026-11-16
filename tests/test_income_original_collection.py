"""原版补齐按固定全集请求；截断拆窗、故障停止，不以空样例淘汰证券。"""

import importlib.util
from pathlib import Path


def module():
    path = Path(__file__).resolve().parents[1] / "studies/factor-research/collect_income_originals.py"
    spec = importlib.util.spec_from_file_location("original_collection_test", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class Client:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
    def fetch(self, api, params, fields):
        self.calls.append((api, params, fields))
        return self.replies.pop(0)


def reply(status="empty"):
    return dict(status=status, response_fields=[], items=[])


def test_truncated_parent_is_not_completed_until_both_child_windows_succeed(tmp_path):
    m = module()
    client = Client([reply("potential_truncation"), reply(), reply()])
    out = m.collect(client, ["600000.SH"], "20140101", "20141231", tmp_path, workers=1, max_requests=3)
    assert out["status"] == "request-scope-complete"
    assert out["terminal_windows"] == 2 and out["requests"] == 3
    assert all(c[1]["report_type"] == "5" for c in client.calls)
    assert client.calls[1][1]["end_date"] < client.calls[2][1]["start_date"]


def test_access_failure_stops_remaining_scope_and_keeps_missing_symbols_explicit(tmp_path):
    client = Client([reply("provider_error")])
    out = module().collect(client, ["600000.SH", "000001.SZ"], "20140101", "20141231", tmp_path,
                           workers=1, max_requests=3)
    assert out["status"] == "stopped-on-input-or-access-failure"
    assert out["pending_windows"] == 1 and len(client.calls) == 1


def test_hard_request_limit_preserves_unattempted_scope(tmp_path):
    client = Client([reply(), reply()])
    out = module().collect(client, ["600000.SH", "000001.SZ"], "20140101", "20141231", tmp_path,
                           workers=1, max_requests=1)
    assert out["status"] == "request-budget-reached" and out["pending_windows"] == 1


def test_wrong_report_identity_never_becomes_a_successful_type5_window(tmp_path):
    r = reply("success")
    r.update(response_fields=["ts_code", "report_type", "ann_date", "end_date"],
             items=[["600000.SH", "1", "20140301", "20131231"]])
    client = Client([r])
    out = module().collect(client, ["600000.SH"], "20140101", "20141231", tmp_path,
                           workers=1, max_requests=1)
    assert out["status"] == "stopped-on-input-or-access-failure"
    assert out["failures"][0]["status"] == "response-identity-mismatch"
