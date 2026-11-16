"""续跑仍须验证当前冻结输入，不能用旧成功清单遮蔽输入变更。"""

import importlib.util
import json
from pathlib import Path
import sys

import pytest

from quant_research.data.store import sha256_file


def fixture(tmp_path):
    here=Path(__file__).resolve().parents[1]/'studies/factor-research'
    sys.path.insert(0,str(here))
    spec=importlib.util.spec_from_file_location('factor_matrix_gate_test',here/'run_account_matrix.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    cp=tmp_path/'contract.json';cp.write_text('{}')
    fixed={};summaries={}
    for name in ('trading','scores','benchmark'):
        folder=tmp_path/name;folder.mkdir();p=folder/'a';p.write_text(name)
        s={'artifacts':{'a':{'path':p.name,'sha256':sha256_file(p)}}}
        if name=='trading':s['model_input_signature']='fixed-model'
        if name=='scores':s.update(input_signature='fixed-model',strategy_contract_sha256=sha256_file(cp))
        (folder/'summary.json').write_text(json.dumps(s));fixed[{'trading':'trading_dir','scores':'scores_dir','benchmark':'benchmark_dir'}[name]]=folder
        summaries[name]=s
    c={'freeze_binding':{'initial_panel_signature':'fixed-model',
        'trading_summary_sha256':sha256_file(fixed['trading_dir']/'summary.json'),
        'benchmark_summary_sha256':sha256_file(fixed['benchmark_dir']/'summary.json')}}
    return m,fixed,c,cp


def test_resuming_does_not_skip_changed_benchmark_or_raw_artifact(tmp_path):
    m,fixed,c,cp=fixture(tmp_path)
    assert 'benchmark_summary_sha256' in m.verify_bound_inputs(fixed,c,cp)
    p=fixed['benchmark_dir']/'summary.json';original=p.read_text();p.write_text(original+'\n')
    with pytest.raises(ValueError,match='benchmark'):m.verify_bound_inputs(fixed,c,cp)
    p.write_text(original);(fixed['trading_dir']/'a').write_text('changed')
    with pytest.raises(ValueError,match='artifact'):m.verify_bound_inputs(fixed,c,cp)


def test_current_score_identity_cannot_be_replaced_under_old_success(tmp_path):
    m,fixed,c,cp=fixture(tmp_path)
    p=fixed['scores_dir']/'summary.json';s=json.loads(p.read_text());s['input_signature']='other-model';p.write_text(json.dumps(s))
    with pytest.raises(ValueError,match='identity'):m.verify_bound_inputs(fixed,c,cp)
