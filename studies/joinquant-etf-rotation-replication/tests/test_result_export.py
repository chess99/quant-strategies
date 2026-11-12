import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd


def test_etf_export_updates_metrics_without_snapshot_or_private_path(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'run_backtest.py'
    spec = importlib.util.spec_from_file_location('etf_result_export_test', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'prepare_result_directory', lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(module, 'build_report', lambda *args: 'ETF comparison')
    store = SimpleNamespace(manifest_path=lambda name: tmp_path / 'private' / (name + '.json'),
                            read_manifest=lambda name: {'provider': 'public-daily', 'row_count': 1, 'source_files': [{'path': str(tmp_path / 'private-source')} ]})
    frame = pd.DataFrame({'nav': [100.]}, index=pd.to_datetime(['2020-01-02']))
    empty = pd.DataFrame()
    args = [store, frame, empty, frame, frame, empty, frame, [], {}]
    for value in [.05, .06]:
        assert module.archive(*args, {'total_return': value}, 'fixed-rule', '2026-11-13') == tmp_path
    metadata = json.loads((tmp_path / 'manifest.json').read_text())
    assert metadata['local_metrics']['total_return'] == .06
    assert metadata['source']['kind'] == 'local-reference'
    assert str(tmp_path) not in json.dumps(metadata)
    assert not {'source.py', 'engine.py'} & {p.name for p in tmp_path.iterdir()}
