"""未完成交易规则不得释放外层结果；不同源/数据版本须显式处理。"""

import json
import pytest
from quant_research.factors.strategy_contract import REQUIRED_SOURCES,digest,load_frozen_contract


def fixture(tmp_path):
    sources={}
    for name in REQUIRED_SOURCES:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic fixed source\n')
        sources[name]=digest(p)
    c=dict(schema_version=1,status='frozen-before-outer-evaluation',evaluation={'outer_statistics_allowed':True},
           freeze_binding=dict(algorithm_sources=sources,initial_panel_signature='fixed-input',
                               trading_summary_sha256='execution-input',benchmark_summary_sha256='benchmark-input'))
    p=tmp_path/'contract.json';p.write_text(json.dumps(c));return p,c


def test_draft_and_incomplete_source_binding_cannot_release_outer(tmp_path):
    p,c=fixture(tmp_path);c['status']='draft-not-released';p.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='frozen'):load_frozen_contract(p,repo_root=tmp_path)
    c['status']='frozen-before-outer-evaluation';c['freeze_binding']['algorithm_sources'].pop(REQUIRED_SOURCES[-1]);p.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='source'):load_frozen_contract(p,repo_root=tmp_path)


def test_actual_source_and_input_signature_must_match(tmp_path):
    p,c=fixture(tmp_path)
    assert load_frozen_contract(p,repo_root=tmp_path,input_signature='fixed-input')==c
    with pytest.raises(ValueError,match='input'):load_frozen_contract(p,repo_root=tmp_path,input_signature='other')
    (tmp_path/REQUIRED_SOURCES[0]).write_text('# changed model\n')
    with pytest.raises(ValueError,match='changed'):load_frozen_contract(p,repo_root=tmp_path,input_signature='fixed-input')
