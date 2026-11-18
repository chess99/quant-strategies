"""离线独立验收终态 cap 的正面披露时点及经济输入。

不导入 terminal timing builder；独立反查每个 cap 原件的全部 ordinal，
核共同查询域的原件多重集及金额一致性，再以纯元数据复核网格、公式和时点。
不读取 labels，不认证完整财务版本、历史或发行人 vintage。
"""

import argparse
from collections import Counter, defaultdict
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILDER = HERE / 'build_economic_terminal_timing_panel.py'
IDENTITY = ('ts_code', 'ann_date', 'f_ann_date', 'end_date', 'report_type',
            'comp_type', 'update_flag')
AMOUNTS = {'balancesheet': ('total_assets',), 'cashflow': ('n_cashflow_act', 'net_profit')}
EVIDENCE_NAME = 'cap-timing-evidence.json'
SCHEMA_VERSION = 1


def imported(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _modules():
    # All adaptations below live on freshly loaded objects, never on a shared
    # verifier or on the financial/economic computation modules.
    base = imported('terminal_timing_private_input_verifier', HERE / 'verify_economic_inputs.py')
    operating = imported('terminal_timing_independent_source_reader', HERE / 'build_economic_operating_panel.py')
    return base, operating.engine()


def _source(base, reader, anchor, ranged, contract):
    required = {'plan', 'anchor_binding', 'range_plan', 'range_binding', 'operator_mode'}
    base.require(required <= set(contract), 'explicit terminal source contract required')
    base.require(set(contract) <= required | {'operator_plan', 'operator_lease'}, 'unknown source contract key')
    base.require(type(contract['operator_mode']) is bool, 'source operator mode must be explicit boolean')
    symbols = [reader.full.old._symbol(s) for s in contract['plan']['symbols']]
    return reader.load_combined_snapshot(anchor, ranged, contract['plan'], symbols,
        anchor_binding=contract['anchor_binding'], range_plan=contract['range_plan'],
        range_binding=contract['range_binding'], operator_mode=contract['operator_mode'],
        operator_plan=contract.get('operator_plan'), operator_lease=contract.get('operator_lease'))


def _metadata(base, identity):
    period = base.day(identity['end_date'])
    ann = base.day(identity['ann_date'])
    f_ann = identity['f_ann_date']
    actual = ann if f_ann is None or f_ann == '' else base.day(f_ann)
    base.require(base.pd.notna(period) and base.pd.notna(ann) and base.pd.notna(actual),
        'cap timing has unresolved financial date')
    public = max(ann, actual)
    kind = base.code(identity['report_type'])
    base.require(kind in {'1', '4', '5'} and period <= ann and period <= public,
        'cap timing type/publication identity invalid')
    return dict(period=period, ann=ann, public=public, kind=kind,
        standard=period.strftime('%m%d') in {'0331', '0630', '0930', '1231'})


def _check_cap_source_consistency(base, reader, anchor, ranged):
    """只用原件核共同查询域的实体多重集；不把 cap 金额作为模型输入。"""
    qualified = defaultdict(list)
    caps = []
    for dataset, directory in (('anchor', Path(anchor)), ('range', Path(ranged))):
        for node in reader.full.read_json(directory / 'request-windows.json'):
            complete = node['state'] == 'complete'
            candidate = (node['state'] == 'failed' if dataset == 'anchor' else
                node['state'] == 'unresolved' and node.get('status') == 'unresolved-cap')
            if not (complete or candidate) or not node.get('response_sha256'):
                continue
            key, public = node['request_id'], node['public']
            base.require(node.get('parent') is None and not node.get('children')
                and 'period' not in public['params'], 'source consistency requires actual parent queries')
            base.require(reader.core.base.request_id(public) == key, 'source consistency request identity mismatch')
            cache_path = directory / 'cache' / (key + '.json')
            base.require(base.sha(cache_path) == node['response_sha256'], 'source consistency cache SHA mismatch')
            if dataset == 'anchor':
                cached = reader.full.complement.DefaultPageClient.checked_cache(
                    SimpleNamespace(output=directory), cache_path, public)
            else:
                cached = reader.core.Client.checked_cache(SimpleNamespace(output=directory,
                    validate=reader.core.request_validator([public])), cache_path, public)
            raw_path = base.inside(directory, cached['source_response_path'])
            raw_sha = base.sha(raw_path)
            base.require(raw_sha == cached['source_response_sha256'], 'source consistency raw SHA mismatch')
            raw = reader.full.read_json(raw_path)
            base.require(raw['request'] == public and raw.get('request_id') == key,
                'source consistency raw request mismatch')
            normalized = reader.core.normalized_status(raw)
            if not complete and normalized != reader.core.CAP:
                base.require(dataset == 'anchor', 'unresolved source consistency response is not a cap')
                continue
            if complete:
                base.require(cached['status'] in {'success', 'empty'} and normalized in reader.core.OBSERVED,
                    'source consistency qualified response is not usable')
            base.require(raw.get('body_read_complete') is True and raw.get('response_closed_at_utc')
                and not raw.get('close_exception_type'), 'source consistency response was not read and closed')
            api = public['api_name']
            base.require(api in AMOUNTS, 'source consistency statement is unsupported')
            fields, items = raw['response_fields'], raw['items']
            base.require(isinstance(fields, list) and len(fields) == len(set(fields))
                and isinstance(items, list) and (not items or set(fields) == set(IDENTITY + AMOUNTS[api]))
                and type(raw.get('row_count')) is int and raw['row_count'] == len(items),
                'source consistency row schema/count mismatch')
            rows = []
            for values in items:
                base.require(isinstance(values, list) and len(values) == len(fields),
                    'source consistency entity row shape mismatch')
                row = dict(zip(fields, values))
                timing = _metadata(base, row)
                base.require(row['ts_code'] == public['params']['ts_code']
                    and timing['kind'] == base.code(public['params']['report_type']),
                    'source consistency row security/report type mismatch')
                rows.append(row)
            canonical_public = dict(public, params={k: v for k, v in public['params'].items()
                if k not in {'start_date', 'end_date'}})
            canonical = reader.core.base.request_id(canonical_public)
            response = dict(public=public, statement=api, rows=rows)
            if complete:
                qualified[canonical].append(response)
            else:
                caps.append((canonical, response))
            base.require(base.sha(raw_path) == raw_sha and base.sha(cache_path) == node['response_sha256'],
                'source consistency original changed while reading')

    checks = 0
    for canonical, parent in caps:
        for child in qualified.get(canonical, []):
            bounds = [response['public']['params'] for response in (parent, child)]
            lows = [base.day(params['start_date']) for params in bounds if params.get('start_date')]
            highs = [base.day(params['end_date']) for params in bounds if params.get('end_date')]
            low, high = (max(lows) if lows else None), (min(highs) if highs else None)
            base.require(all(base.pd.notna(day) for day in lows + highs),
                'source consistency query window is invalid')
            def common_rows(response):
                return [row for row in response['rows']
                    if (low is None or base.day(row['ann_date']) >= low)
                    and (high is None or base.day(row['ann_date']) <= high)]
            parent_rows, child_rows = common_rows(parent), common_rows(child)
            fields = IDENTITY + AMOUNTS[parent['statement']]
            # Preserve all entity scalars and duplicate multiplicity. No amount
            # normalisation or compensation across different source versions.
            def entity_counter(rows):
                return Counter(base.identity([row[field] for field in fields]) for row in rows)
            base.require(not (entity_counter(parent_rows) - entity_counter(child_rows)),
                'cap source entity multiset is not contained in qualified common query domain')
            def amounts_by_identity(rows):
                grouped = defaultdict(set)
                for row in rows:
                    grouped[base.identity({field: row[field] for field in IDENTITY})].add(
                        base.identity([row[field] for field in AMOUNTS[parent['statement']]]))
                return grouped
            left, right = amounts_by_identity(parent_rows), amounts_by_identity(child_rows)
            base.require(all(left[key] == right[key] for key in left.keys() & right.keys()),
                'cap source shared identity has conflicting qualified amount sets')
            checks += 1
    return checks


def _expected_entries(base, reader, anchor, ranged):
    """重读实际父请求及原件；不根据报告期推算任何子请求身份。"""
    entries = []
    for dataset, directory in (('anchor', Path(anchor)), ('range', Path(ranged))):
        windows = reader.full.read_json(directory / 'request-windows.json')
        for node in windows:
            eligible = (node['state'] == 'failed' if dataset == 'anchor' else
                node['state'] == 'unresolved' and node.get('status') == 'unresolved-cap')
            if not eligible or not node.get('response_sha256'):
                continue
            key, public = node['request_id'], node['public']
            base.require(node.get('parent') is None and not node.get('children')
                and 'period' not in public['params'], 'cap source must be an actual registered parent request')
            base.require(reader.core.base.request_id(public) == key, 'cap actual request identity mismatch')
            cache_path = directory / 'cache' / (key + '.json')
            base.require(base.sha(cache_path) == node['response_sha256'], 'cap cache SHA mismatch')
            if dataset == 'anchor':
                cached = reader.full.complement.DefaultPageClient.checked_cache(
                    SimpleNamespace(output=directory), cache_path, public)
            else:
                cached = reader.core.Client.checked_cache(SimpleNamespace(output=directory,
                    validate=reader.core.request_validator([public])), cache_path, public)
            raw_path = base.inside(directory, cached['source_response_path'])
            raw_sha = base.sha(raw_path)
            base.require(raw_sha == cached['source_response_sha256'], 'cap original response SHA mismatch')
            raw = reader.full.read_json(raw_path)
            base.require(raw['request'] == public and raw.get('request_id') == key,
                'cap raw request identity mismatch')
            normalized = reader.core.normalized_status(raw)
            if dataset == 'anchor' and normalized != reader.core.CAP:
                continue
            base.require(normalized == reader.core.CAP, 'timing evidence source is not a normalized cap')
            base.require(raw.get('body_read_complete') is True and raw.get('response_closed_at_utc')
                and not raw.get('close_exception_type'), 'cap response was not completely read and closed')
            api = public['api_name']
            base.require(api in AMOUNTS, 'unsupported cap timing statement')
            fields, items = raw['response_fields'], raw['items']
            base.require(isinstance(fields, list) and len(fields) == len(set(fields))
                and set(fields) == set(IDENTITY + AMOUNTS[api]) and isinstance(items, list)
                and type(raw.get('row_count')) is int and raw['row_count'] == len(items),
                'cap original schema/count mismatch')
            canonical_public = dict(public, params={k: v for k, v in public['params'].items()
                if k not in {'start_date', 'end_date'}})
            canonical = reader.core.base.request_id(canonical_public)
            for ordinal, values in enumerate(items):
                base.require(isinstance(values, list) and len(values) == len(fields), 'cap row schema mismatch')
                original = dict(zip(fields, values))
                identity = {field: original[field] for field in IDENTITY}
                timing = _metadata(base, identity)
                base.require(identity['ts_code'] == public['params']['ts_code']
                    and timing['kind'] == base.code(public['params']['report_type']),
                    'cap row security/report type mismatch')
                evidence_id = '/'.join((dataset, api, key, raw_sha, str(ordinal)))
                entries.append(dict(dataset=dataset, statement=api, request_id=key,
                    canonical_request_id=canonical, source_response_path=cached['source_response_path'],
                    source_response_sha256=raw_sha, ordinal=ordinal, identity=identity,
                    normalized_report_type=timing['kind'], evidence_id=evidence_id,
                    source_ref='cap-timing/' + evidence_id, used_for_timing=timing['standard'],
                    reason='standard-period' if timing['standard'] else 'non-standard-fiscal-period'))
            base.require(base.sha(raw_path) == raw_sha and base.sha(cache_path) == node['response_sha256'],
                'cap source changed during timing reconstruction')
    return sorted(entries, key=lambda row: (row['dataset'], row['request_id'], row['ordinal']))


def _expanded_table(base, original_raw_table, frame, table, symbol, entries):
    metadata = original_raw_table(frame, table, symbol)
    covered_identities = {base.row_id({field: row[field] for field in IDENTITY})
        for row in frame.to_dict('records')}
    stubs = []
    for entry in entries:
        if (not entry['used_for_timing'] or entry['statement'] != table
                or entry['identity']['ts_code'] != symbol[2:] + '.' + symbol[:2]):
            continue
        timing = _metadata(base, entry['identity'])
        raw = dict(entry['identity'], source_ref=entry['source_ref'])
        if timing['kind'] == '1':
            # An original notice only advances known P / original-ann barrier;
            # its later f_ann must not become a revision floor or a version.
            row = dict(timing, raw=raw, ids=set(), timing_only=True)
            metadata['rows'].append(row)
            metadata['notices'][(timing['period'], timing['ann'])].append(row)
            continue
        if base.row_id(entry['identity']) in covered_identities:
            # A later qualified response may carry the very same seven-field
            # identity. Its admitted body is audited separately; the cap does
            # not turn that recoverable version into an unknown stub.
            continue
        raw.update({field: None for field in AMOUNTS[table]})
        raw['source_record_id'] = 'cap-timing/' + entry['evidence_id']
        row = dict(timing, raw=raw, ids={base.row_id(raw)}, timing_only=True)
        metadata['rows'].append(row)
        stubs.append(row)
    if not stubs:
        return metadata
    groups = defaultdict(list)
    for row in metadata['rows']:
        if row['standard'] and not (row.get('timing_only') and row['kind'] == '1'):
            groups[(row['period'], row['public'])].append(row)
    for (period, public), rows in groups.items():
        if not any(row.get('timing_only') for row in rows):
            continue
        chosen = [row for row in rows if row['kind'] == '4'] or rows
        if not any(row.get('timing_only') for row in chosen):
            continue
        retained = [v for v in metadata['versions'][period] if v['public'] != public]
        retained.append(dict(public=public, kind='+'.join(sorted({r['kind'] for r in chosen})),
            chosen=chosen, status='unrecoverable_disclosed_period', value=np.nan))
        metadata['versions'][period] = sorted(retained, key=lambda value: value['public'])
    return metadata


def _check_retained_raw(base, directory, summary, source, entries):
    cap_requests = {entry['request_id'] for entry in entries}
    for partition in summary['partitions']:
        symbol = partition['symbol']
        for table in AMOUNTS:
            frame = base.read_artifact(directory, partition['artifacts']['raw_' + table])
            raw_rows = frame.to_dict('records')
            base.require(all(not row['source_record_id'].startswith('cap-timing/')
                and not row['source_ref'].startswith('cap-timing/') for row in raw_rows),
                'cap timing metadata was persisted as qualified raw amounts')
            if symbol in source['rows']:
                expected = source['rows'][symbol][table]
                originals = {row['source_record_id']: row for row in expected}
                base.require(len(originals) == len(expected) and len(raw_rows) == len(originals)
                    and {row['source_record_id'] for row in raw_rows} == set(originals),
                    'qualified source row registry changed during timing extension')
                for row in raw_rows:
                    base.require(base.row_id(originals[row['source_record_id']])
                        in base.raw_identity_candidates(row, AMOUNTS[table]),
                        'retained raw differs from independently audited qualified source')
            else:
                base.require(all(row['source_record_id'].split(':')[0] not in cap_requests for row in raw_rows),
                    'cap original amounts entered a non-complement raw partition')


def verify(directory, *, initial, acceptance, corrections, anchor_snapshot, range_snapshot,
           source_contract, output=None):
    """只验显式终态来源；output 可选，指定时写 acceptance.json。"""
    directory, anchor_snapshot, range_snapshot = map(Path, (directory, anchor_snapshot, range_snapshot))
    base, reader = _modules()
    own_sha, base_sha = base.sha(Path(__file__)), base.sha(HERE / 'verify_economic_inputs.py')
    summary_path = directory / 'summary.json'
    summary_sha = base.sha(summary_path)
    summary = base.read_json(summary_path)
    source = _source(base, reader, anchor_snapshot, range_snapshot, source_contract)
    consistency_checks = _check_cap_source_consistency(base, reader, anchor_snapshot, range_snapshot)
    entries = _expected_entries(base, reader, anchor_snapshot, range_snapshot)
    evidence_path = directory / EVIDENCE_NAME
    evidence_sha, entries_sha = base.sha(evidence_path), base.identity(entries)
    expected_evidence = dict(schema_version=SCHEMA_VERSION, scope='terminal-cap-positive-timing-only',
        baseline_source_fingerprints=source['fingerprints'], entries=entries)
    base.require(base.read_json(evidence_path) == expected_evidence,
        'cap timing evidence differs from full original ordinal reconstruction')
    artifact = dict(path=EVIDENCE_NAME, sha256=evidence_sha, entries_sha256=entries_sha,
        schema_version=SCHEMA_VERSION)
    base.require(summary.get('cap_timing_evidence') == artifact, 'cap timing artifact binding mismatch')
    complement = dict(summary['versions']['complement'])
    tag = complement.pop('terminal_cap_timing', None)
    expected_tag = dict(schema_version=SCHEMA_VERSION, entries_sha256=entries_sha,
        entry_count=len(entries), builder_sha256=base.sha(BUILDER))
    base.require(tag == expected_tag and complement == source['fingerprints'],
        'terminal timing/baseline source fingerprint mismatch')
    base.require(summary['request_coverage']['complement'] == source['coverage'],
        'cap timing extension changed source coverage/status')
    for relative, digest in summary['versions']['source_sha256'].items():
        base.require(base.sha(base.inside(ROOT, relative)) == digest, 'bound economic runtime source changed')
    _check_retained_raw(base, directory, summary, source, entries)
    original_raw_table = base.raw_table
    base.raw_table = lambda frame, table, symbol: _expanded_table(
        base, original_raw_table, frame, table, symbol, entries)
    proof = base.verify(directory, initial=initial, acceptance=acceptance, corrections=corrections)
    final_source = _source(base, reader, anchor_snapshot, range_snapshot, source_contract)
    base.require(final_source['fingerprints'] == source['fingerprints']
        and final_source['coverage'] == source['coverage']
        and _check_cap_source_consistency(base, reader, anchor_snapshot, range_snapshot) == consistency_checks
        and _expected_entries(base, reader, anchor_snapshot, range_snapshot) == entries
        and base.sha(summary_path) == summary_sha and base.sha(evidence_path) == evidence_sha
        and base.sha(BUILDER) == expected_tag['builder_sha256'] and base.sha(Path(__file__)) == own_sha
        and base.sha(HERE / 'verify_economic_inputs.py') == base_sha,
        'source or verifier changed during independent terminal timing verification')
    proof.update(verifier_sha256=own_sha, base_verifier_sha256=base_sha,
        verifier_kind='terminal-cap-timing-extension', cap_timing_evidence=artifact,
        cap_timing_entries=len(entries), used_cap_timing_entries=sum(e['used_for_timing'] for e in entries),
        terminal_source_fingerprints_sha256=base.identity(source['fingerprints']),
        source_coverage_unchanged=True, cap_amounts_read_as_inputs=False,
        cap_source_consistency_checked=True, cap_qualified_common_domain_checks=consistency_checks,
        scope='given generated grid, independently audited terminal source, cap ordinal metadata, supplied component versions, arithmetic and causal dependency times only')
    proof['limitations'].append('cap仅提供已见原件的披露时点；未把截断页金额或未观测记录恢复为可用输入。')
    if output is not None:
        output = Path(output)
        protected = tuple(Path(p).resolve() for p in
            (directory, initial, anchor_snapshot, range_snapshot))
        base.require(not any(output.resolve().is_relative_to(p) or p.is_relative_to(output.resolve())
            for p in protected), 'verification output overlaps frozen source')
        base.write_json(output / 'acceptance.json', proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    for name in ('input', 'initial', 'acceptance', 'corrections', 'anchor-snapshot',
                 'range-snapshot', 'source-contract', 'output'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    if not args.execute:
        print('{"status":"terminal-cap-timing-verification-plan","read_label_tables":false,"network_performed":false}')
        return 0
    base = imported('terminal_timing_cli_helpers', HERE / 'verify_economic_inputs.py')
    base.require(all(getattr(args, name) is not None for name in
        ('input', 'initial', 'acceptance', 'corrections', 'anchor_snapshot',
         'range_snapshot', 'source_contract', 'output')), 'explicit frozen sources, source contract and output required')
    proof = verify(args.input, initial=args.initial, acceptance=args.acceptance, corrections=args.corrections,
        anchor_snapshot=args.anchor_snapshot, range_snapshot=args.range_snapshot,
        source_contract=base.read_json(args.source_contract), output=args.output)
    print(base.json.dumps(proof, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
