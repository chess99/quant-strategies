"""账户完成点的原子性、完整性及全类型输入签名；只用合成数据。"""

import importlib.util
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SOURCE = Path(__file__).resolve().parents[1] / "h1_checkpoint.py"
TABLES = ("equity", "orders", "trades", "cash", "holdings", "actions", "receivables", "plans", "lifecycle")
ACCOUNT = "a" * 64


@pytest.fixture
def module():
    spec = importlib.util.spec_from_file_location("h1_checkpoint_tests", SOURCE)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def payload():
    return dict(metrics=dict(annualized_return=.01, cost_summary=dict(status="available", total_cny=5.)),
                exposure=dict(average_equity_exposure=.5),
                returns=dict(dates=["2024-01-02", "2024-01-03"], values=[0., .001]))


def exporter(account_id=ACCOUNT, callback=None):
    def export(stage):
        raw = stage / "raw" / account_id
        raw.mkdir(parents=True)
        for i, table in enumerate(TABLES):
            (raw / (table + ".csv")).write_bytes(("key,value\n" + table + "," + str(i) + "\n").encode())
        if callback:
            callback(stage)
    return export


def ready_path(store):
    return store.namespace / ACCOUNT / "ready.json"


def test_signature_stable_mapping_order_tuple_keys_and_nested_object_fields(module):
    first = {("SH600000", "2020Q1"): {"raw": [None, Decimal("1.2500"), b"source"]}, "number": 3}
    second = {"number": 3, ("SH600000", "2020Q1"): {"raw": [None, Decimal("1.2500"), b"source"]}}
    assert module.signature(first) == module.signature(second)
    frame = pd.DataFrame({"objects": [{("report", 1): [1, None]}, ("reason", "missing")],
                          "nullable": pd.Series([True, pd.NA], dtype="boolean")})
    assert module.signature({"frame": frame}) == module.signature({"frame": frame.copy(deep=True)})
    frame.at[0, "objects"] = {("report", 1): [2, None]}
    assert module.signature({"frame": frame}) != module.signature({"frame": frame.assign(objects=[{("report", 1): [1, None]}, ("reason", "missing")])})


def test_signature_covers_all_data_schema_column_row_index_and_source_changes(module):
    base = pd.DataFrame({"price": [10., 11.], "state": pd.Series([True, False], dtype="boolean")})
    original = module.signature({"frame": base, "source": b"old source"})
    changed = base.copy(); changed.loc[1, "price"] = 11.01
    named = base.copy(); named.index.name = "observation"
    attrs = base.copy(); attrs.attrs["units"] = "shares"
    alternatives = [changed, base.iloc[::-1], base[["state", "price"]], base.astype({"price": "float32"}),
                    base.rename(columns={"price": "close"}), named, attrs]
    assert all(module.signature({"frame": item, "source": b"old source"}) != original for item in alternatives)
    assert module.signature({"frame": base, "source": b"new source"}) != original


def test_signature_distinguishes_array_dtype_shape_missing_type_and_calendar_schema(module):
    candidates = [np.array([1, 2], dtype="int64"), np.array([1, 2], dtype="int32"),
                  np.array([[1, 2]], dtype="int64"), np.array([2, 1], dtype="int64")]
    assert len({module.signature({"x": value}) for value in candidates}) == len(candidates)
    assert len({module.signature({"x": value}) for value in (None, pd.NA, pd.NaT, np.nan, float("inf"), -0., 0.)}) == 7
    calendar = pd.date_range("2024-01-01", periods=3, tz="UTC", name="days")
    assert module.signature({"dates": calendar}) == module.signature({"dates": calendar.copy()})
    assert module.signature({"dates": calendar}) != module.signature({"dates": calendar.tz_localize(None)})
    assert module.signature({"dates": calendar}) != module.signature({"dates": calendar[::-1]})
    a = pd.Series(pd.Categorical(["a", "b"], categories=["a", "b"], ordered=False), name="industry")
    b = a.cat.reorder_categories(["b", "a"])
    assert module.signature({"x": a}) != module.signature({"x": b})
    assert module.signature({"x": a}) != module.signature({"x": a.rename("sector")})


def test_signature_handles_empty_arrays_multi_indexes_and_nullable_frames(module):
    frames = [pd.DataFrame(), pd.DataFrame({"value": pd.Series([], dtype="float64")}),
              pd.DataFrame({"value": pd.Series([1, pd.NA], dtype="Int64"),
                            "label": pd.Series(["a", pd.NA], dtype="string")})]
    for frame in frames:
        assert module.signature({"frame": frame}) == module.signature({"frame": frame.copy()})
    for shape in [(0,), (0, 3), (2, 0)]:
        value = np.empty(shape, dtype="float64")
        assert module.signature({"array": value}) == module.signature({"array": value.copy()})
    index = pd.MultiIndex.from_tuples([("a", 1), ("b", 2)], names=["symbol", "period"])
    assert module.signature({"x": index}) != module.signature({"x": index[::-1]})
    cycle = []; cycle.append(cycle)
    with pytest.raises(TypeError, match="cyclic"):
        module.signature({"x": cycle})


def test_signature_handles_datetime_timedelta_scalars_arrays_and_pandas_timestamps(module):
    samples = [np.datetime64("2024-01-02", "D"), np.timedelta64(3, "D"),
        np.array(["2024-01-02", "2024-01-03"], dtype="datetime64[ns]"),
        np.array([1, 2], dtype="timedelta64[ns]"),
        pd.Timestamp("2024-01-02 01:02:03.123456789", tz="Asia/Shanghai"),
        pd.Timedelta("1 days 00:00:00.000000003"), np.datetime64("NaT")]
    for value in samples:
        assert module.signature({"x": value}) == module.signature({"x": value.copy() if isinstance(value, np.ndarray) else value})
    a = np.array(["2024-01-02"], dtype="datetime64[D]")
    assert module.signature({"x": a}) != module.signature({"x": a.astype("datetime64[ns]")})
    assert module.signature({"x": np.datetime64("2024-01-02", "ns")}) != module.signature({"x": np.datetime64("2024-01-03", "ns")})
    assert module.signature({"x": samples[4]}) != module.signature({"x": samples[4].tz_convert("UTC")})
    text = np.array(["财务", "event"], dtype="U5")
    assert module.signature({"x": text}) == module.signature({"x": text.copy()})


@pytest.mark.parametrize("value", [object(), Path("relative/file"), np.array([object()], dtype=object)])
def test_signature_unsupported_values_fail_closed_without_repr_fallback(module, value):
    with pytest.raises((TypeError, ValueError), match="unsupported"):
        module.signature({"x": value})


def test_signature_rejects_masked_array_subclasses_instead_of_dropping_the_mask(module):
    with pytest.raises(TypeError, match="unsupported"):
        module.signature({"x": np.ma.array([1., 2.], mask=[False, True])})


def test_fast_scalar_encoding_matches_retained_slow_reference_bytes(module, monkeypatch):
    samples = [None, pd.NA, pd.NaT, True, False, 0, -4, 10**30, 0., -0.,
               float("nan"), float("inf"), "cash\n元", "", np.float32(1.25),
               pd.Timestamp("2024-01-02 00:00:00.000000001", tz="UTC"), Decimal(".1250")]
    objects = np.empty((3, len(samples)), dtype=object)
    for row in objects:
        row[:] = samples
    parts = dict(objects=objects, financial={('600000.SH', '2020Q1'): [dict(
        source="forecast", publication="2020-04-15", lower=-12., upper=5., reason=None)]},
        frame=pd.DataFrame({"text": ["cash\n元", None], "number": [1., np.nan],
                            "state": pd.Series([True, pd.NA], dtype="boolean")}),
        code=b"frozen source", long_text="财" * 5000)
    optimized = module.signature(parts)
    monkeypatch.setattr(module, "_simple_token", lambda value: None)
    module._string_key_digest.cache_clear()
    assert module.signature(parts) == optimized


def test_repeated_string_token_cache_remains_bounded(module):
    module.signature({"strings": [str(i) for i in range(5000)]})
    assert module._string_value_token.cache_info().currsize <= 4096


def test_checkpoint_commits_only_after_export_and_restores_original_file_bytes(module, tmp_path):
    run_signature = module.signature({"source": b"frozen"})
    store = module.CheckpointStore(tmp_path / "checkpoints", run_signature)
    assert store.load(ACCOUNT) is None
    def before_commit(stage):
        assert not ready_path(store).exists()
        assert store.load(ACCOUNT) is None
    saved = store.save(ACCOUNT, payload(), exporter(callback=before_commit))
    restored = store.load(ACCOUNT)
    assert restored["payload"] == saved["payload"] == payload()
    assert restored["raw"] == store.namespace / ACCOUNT / "raw" / ACCOUNT
    for i, table in enumerate(TABLES):
        assert (restored["raw"] / (table + ".csv")).read_bytes() == ("key,value\n" + table + "," + str(i) + "\n").encode()
    text = ready_path(store).read_text()
    assert str(tmp_path) not in text
    assert all(not Path(item["path"]).is_absolute() for item in json.loads(text)["files"])
    assert module.CheckpointStore(tmp_path / "checkpoints", "b" * 64).load(ACCOUNT) is None


def test_interrupted_export_and_stray_partial_directories_never_become_ready(module, tmp_path):
    store = module.CheckpointStore(tmp_path, "1" * 64)
    def interrupted(stage):
        raw = stage / "raw" / ACCOUNT; raw.mkdir(parents=True)
        (raw / "equity.csv").write_text("partial")
        raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError, match="interrupted"):
        store.save(ACCOUNT, payload(), interrupted)
    assert store.load(ACCOUNT) is None and not list(tmp_path.rglob("ready.json"))
    partial = store.namespace / (".partial-" + ACCOUNT); partial.mkdir(parents=True, exist_ok=True)
    (partial / "ready.json").write_text("{}")
    assert store.load(ACCOUNT) is None


@pytest.mark.parametrize("target", ["raw", "payload", "summary-sha", "signature", "account-id", "schema", "extra-file", "missing-ready"])
def test_completed_corrupt_checkpoint_raises_and_is_not_silently_reused(module, tmp_path, target):
    store = module.CheckpointStore(tmp_path, "2" * 64)
    loaded = store.save(ACCOUNT, payload(), exporter())
    ready = ready_path(store); manifest = json.loads(ready.read_text())
    if target == "raw":
        (loaded["raw"] / "trades.csv").write_text("tampered")
    elif target == "payload":
        (ready.parent / "payload.json").write_text('{"metrics":{}}')
    elif target == "summary-sha":
        manifest["payload_sha256"] = "0" * 64
    elif target == "signature":
        manifest["run_signature"] = "3" * 64
    elif target == "account-id":
        manifest["account_id"] = "other"
    elif target == "schema":
        manifest["schema_version"] = 0
    elif target == "extra-file":
        (ready.parent / "unexpected.csv").write_text("untracked")
    if target == "missing-ready":
        ready.unlink()
    else:
        ready.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checkpoint"):
        store.load(ACCOUNT)


@pytest.mark.parametrize("relative", ["../outside", "/tmp/outside", "raw/../../outside", "raw\\outside"])
def test_checkpoint_manifest_paths_cannot_escape_the_account_package(module, tmp_path, relative):
    store = module.CheckpointStore(tmp_path, "4" * 64)
    store.save(ACCOUNT, payload(), exporter())
    ready = ready_path(store); manifest = json.loads(ready.read_text())
    manifest["files"][0]["path"] = relative; ready.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checkpoint"):
        store.load(ACCOUNT)


def test_checkpoint_rejects_symlinks_minimal_exports_and_non_json_payload(module, tmp_path):
    store = module.CheckpointStore(tmp_path / "cache", "5" * 64)
    def minimal(stage):
        raw = stage / "raw" / ACCOUNT; raw.mkdir(parents=True)
        (raw / "equity.csv").write_text("minimal")
    with pytest.raises(ValueError, match="checkpoint"):
        store.save(ACCOUNT, payload(), minimal)
    with pytest.raises((ValueError, TypeError), match="JSON"):
        store.save(ACCOUNT, {"bad": np.nan}, exporter())
    loaded = store.save(ACCOUNT, payload(), exporter())
    target = loaded["raw"] / "trades.csv"; target.unlink()
    outside = tmp_path / "outside.csv"; outside.write_text("outside unchanged")
    target.symlink_to(outside)
    with pytest.raises(ValueError, match="checkpoint"):
        store.load(ACCOUNT)
    assert outside.read_text() == "outside unchanged"


def test_existing_valid_checkpoint_is_idempotent_but_payload_disagreement_is_rejected(module, tmp_path):
    store = module.CheckpointStore(tmp_path, "6" * 64)
    first = store.save(ACCOUNT, payload(), exporter())
    def should_not_export(stage):
        pytest.fail("a valid identical checkpoint must not be overwritten")
    assert store.save(ACCOUNT, payload(), should_not_export) == first
    changed = payload(); changed["metrics"]["annualized_return"] = .02
    with pytest.raises(ValueError, match="checkpoint"):
        store.save(ACCOUNT, changed, should_not_export)


@pytest.mark.parametrize("account_id", ["../outside", "/absolute", ".", "raw/account", "a\\b", ""])
def test_checkpoint_account_ids_are_single_safe_components(module, tmp_path, account_id):
    store = module.CheckpointStore(tmp_path, "7" * 64)
    with pytest.raises(ValueError, match="checkpoint"):
        store.load(account_id)
