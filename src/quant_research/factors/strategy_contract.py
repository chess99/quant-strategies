"""外层运行绑定已完成的固定交易规则；不决定资金采用或修改数据。"""

import hashlib
import json
from pathlib import Path


REQUIRED_SOURCES=(
    'src/quant_research/factors/combinations.py','src/quant_research/factors/rolling.py',
    'src/quant_research/factors/portfolio.py','src/quant_research/factors/execution.py',
    'src/quant_research/factors/strategy_contract.py',
    'src/quant_research/factors/total_return.py',
    'studies/personal-active-quant/account.py','studies/personal-active-quant/h1_validate.py',
    'studies/personal-active-quant/h1_market.py','src/quant_research/backtest.py',
    'studies/factor-research/build_trading_inputs.py','studies/factor-research/build_benchmark_inputs.py',
    'studies/factor-research/generate_outer_scores.py','studies/factor-research/run_strategy_accounts.py',
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frozen_contract(path,*,repo_root,input_signature=None):
    root=Path(repo_root).resolve();path=Path(path)
    contract=json.loads(path.read_text())
    if (contract.get('schema_version')!=1 or contract.get('status')!='frozen-before-outer-evaluation'
            or contract.get('evaluation',{}).get('outer_statistics_allowed') is not True):
        raise ValueError('complete strategy contract must be frozen before outer evaluation')
    binding=contract.get('freeze_binding',{})
    sources=binding.get('algorithm_sources',{})
    if not set(REQUIRED_SOURCES).issubset(sources):
        raise ValueError('frozen contract lacks completed execution or model source bindings')
    for name,expected in sources.items():
        target=(root/name).resolve()
        if not target.is_relative_to(root) or not target.is_file() or digest(target)!=expected:
            raise ValueError('frozen strategy source changed: '+name)
    if not binding.get('initial_panel_signature') or (input_signature is not None
            and binding['initial_panel_signature']!=input_signature):
        raise ValueError('strategy uses a different accepted model input version')
    if not all(binding.get(key) for key in ('trading_summary_sha256','benchmark_summary_sha256')):
        raise ValueError('frozen contract lacks execution and benchmark input versions')
    return contract
