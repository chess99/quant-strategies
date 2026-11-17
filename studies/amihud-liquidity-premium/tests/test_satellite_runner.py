"""授权与登记边界在输入加载和资金回放前检查。"""

import importlib.util
import gzip
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd

import pytest


@pytest.fixture
def runner():
    path=Path(__file__).resolve().parents[1]/"run_satellite_matrix.py"
    spec=importlib.util.spec_from_file_location("capital_runner_tests",path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module


@pytest.fixture
def frozen_protocol(runner,tmp_path,monkeypatch):
    plan=json.loads((runner.HERE/"satellite-capital-plan.json").read_text())
    contract={key:plan[key] for key in runner.FREEZE.CONTRACT_KEYS}
    hashes={path.relative_to(runner.ROOT).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
            for path in runner.FREEZE.code_files()}
    evidence=tmp_path/"evidence";evidence.mkdir()
    proofs={}
    for name in runner.FREEZE.VERIFICATION_FILES:
        path=evidence/name
        path.write_text(json.dumps(dict(status="passed",execution_source_window_sha256=hashes)))
        proofs[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    protocol=dict(new_account_limit=41,all_entries=42,cases=runner.FREEZE.registry(contract),
        execution_authorized=False,frozen_source_sha256=hashes,investment_contract=contract,
        contract_sha256=runner.INPUTS.canonical_digest(contract),verification_evidence_sha256=proofs,
        frozen_inputs={"fixed-input":True})
    path=tmp_path/"protocol.json";path.write_text(json.dumps(protocol))
    monkeypatch.setattr(runner,"HERE",evidence)
    return path,protocol


def test_no_execution_before_explicit_source_review_authorization(runner,frozen_protocol):
    path,_=frozen_protocol
    assert runner.read_protocol(path)["execution_authorized"] is False
    with pytest.raises(ValueError,match="explicit source-review"):
        runner.read_protocol(path,execute=True)


def test_duplicate_case_or_reference_inflation_rejected(runner,frozen_protocol):
    path,protocol=frozen_protocol
    protocol["cases"][1]["id"]=protocol["cases"][0]["id"]
    protocol["execution_authorized"]=True;path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError,match="identity or reference"):
        runner.read_protocol(path,execute=True)


def test_contract_tamper_without_source_change_is_rejected(runner,frozen_protocol):
    path,protocol=frozen_protocol
    protocol["investment_contract"]["capital"]["joint_initial_cash_cny"]+=1
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError,match="contract digest"):
        runner.read_protocol(path)


@pytest.mark.parametrize("field",["joint-cash","phase","reference","common-start","priming-cash"])
def test_recomputed_contract_digest_still_requires_matching_each_case(runner,frozen_protocol,field):
    path,protocol=frozen_protocol
    contract=protocol["investment_contract"]
    if field=="joint-cash":contract["capital"]["joint_initial_cash_cny"]+=1
    elif field=="phase":contract["registered_scope_proposal"]["phases"][-1]=26
    elif field=="reference":contract["registered_scope_proposal"]["standalone_existing_reference"]["source"]="other-reference.json"
    elif field=="common-start":contract["smallcap_style_extension"]["fixed_common_start"]="2017-01-04"
    else:contract["smallcap_style_extension"]["stock_signal_priming"]["nominal_planning_capital_cny"]+=1
    protocol["contract_sha256"]=runner.INPUTS.canonical_digest(contract)
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError,match="case differs from frozen contract"):
        runner.read_protocol(path)


@pytest.mark.parametrize("mutation",["case-field","reuse-swap","extra-case-field","non-boolean-run-flag"])
def test_every_registered_case_must_match_the_frozen_contract(runner,frozen_protocol,mutation):
    path,protocol=frozen_protocol
    if mutation=="case-field":protocol["cases"][1]["stock_slippage_bps"]=17
    elif mutation=="extra-case-field":protocol["cases"][1]["unregistered_rule"]=True
    elif mutation=="non-boolean-run-flag":protocol["cases"][1]["run_required"]=1
    else:
        protocol["cases"][0]["run_required"]=True
        protocol["cases"][1]["run_required"]=False
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError,match="case differs from frozen contract"):
        runner.read_protocol(path)


def test_validation_evidence_tamper_without_source_change_is_rejected(runner,frozen_protocol):
    path,_=frozen_protocol
    proof=runner.HERE/runner.FREEZE.VERIFICATION_FILES[0]
    proof.write_text(proof.read_text()+" ")
    with pytest.raises(ValueError,match="verification evidence changed"):
        runner.read_protocol(path)


def test_updated_evidence_digest_cannot_hide_a_stale_proof_source(runner,frozen_protocol):
    path,protocol=frozen_protocol
    name=runner.FREEZE.VERIFICATION_FILES[0];proof=runner.HERE/name
    value=json.loads(proof.read_text())
    relative=next(iter(value["execution_source_window_sha256"]))
    value["execution_source_window_sha256"][relative]="0"*64
    proof.write_text(json.dumps(value));protocol["verification_evidence_sha256"][name]=hashlib.sha256(proof.read_bytes()).hexdigest()
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError,match="calibrated source changed"):
        runner.read_protocol(path)


@pytest.mark.parametrize("section",["frozen_source_sha256","verification_evidence_sha256"])
def test_binding_manifest_cannot_drop_a_required_file(runner,frozen_protocol,section):
    path,protocol=frozen_protocol
    protocol[section].pop(next(iter(protocol[section])))
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError,match="binding coverage"):
        runner.read_protocol(path)


def test_read_only_input_verification_never_runs_an_account(runner,frozen_protocol,monkeypatch):
    _,protocol=frozen_protocol
    monkeypatch.setattr(runner.INPUTS,"prepare",lambda **kwargs:SimpleNamespace(binding=dict(protocol["frozen_inputs"])))
    def forbidden(*args,**kwargs):raise AssertionError("input-only verification ran an account")
    monkeypatch.setattr(runner.CONTROLLER,"run_joint_account",forbidden)
    assert runner.verify_inputs(protocol).binding==protocol["frozen_inputs"]
    monkeypatch.setattr(runner.INPUTS,"prepare",lambda **kwargs:SimpleNamespace(binding={"changed":True}))
    with pytest.raises(ValueError,match="frozen input version changed"):
        runner.verify_inputs(protocol)


@pytest.mark.parametrize("with_inputs",[False,True])
def test_cli_states_its_exact_read_only_verification_scope(runner,frozen_protocol,monkeypatch,capsys,with_inputs):
    path,protocol=frozen_protocol
    calls=[]
    def prepare(**kwargs):
        calls.append(kwargs);return SimpleNamespace(binding=protocol["frozen_inputs"])
    monkeypatch.setattr(runner.INPUTS,"prepare",prepare)
    monkeypatch.setattr(sys,"argv",["runner","--protocol",str(path)]+(["--verify-inputs"] if with_inputs else []))
    runner.main()
    result=json.loads(capsys.readouterr().out)
    assert result["status"]=="frozen-protocol-verified-no-execution"
    assert result["executed_accounts"]==0 and result["computed_returns"] is False
    assert result["input_binding_verified"] is with_inputs
    assert ("full-prepared-input-binding" in result["verified"]) is with_inputs
    assert calls==([{"include_smallcap":True}] if with_inputs else [])


def test_synthetic_case_exports_then_independently_reads_the_published_bundle(runner,tmp_path,monkeypatch):
    inputs,spec=synthetic_case(runner,monkeypatch)
    captured={};original=runner.CONTROLLER.run_joint_account
    def capture(*args,**kwargs):
        captured.update(original(*args,**kwargs));return captured
    monkeypatch.setattr(runner.CONTROLLER,"run_joint_account",capture)
    physical=runner.CONTROLLER.STRICT.VALIDATE.validate_account
    def physical_from_published(*args,**kwargs):
        context=kwargs["execution_context"]
        assert context["native_events"] is not captured["native_events"]
        for name in ("target_intents","funding_plans","stock_signal_targets","capital_plans"):
            assert context[name] is not captured[name]
        return physical(*args,**kwargs)
    monkeypatch.setattr(runner.CONTROLLER.STRICT.VALIDATE,"validate_account",physical_from_published)
    capital=runner.AUDIT.validate_satellite
    def capital_from_published(*args,**kwargs):
        assert not set(runner.AUDIT.PLAN_NAMES).intersection(kwargs)
        return capital(*args,**kwargs)
    monkeypatch.setattr(runner.AUDIT,"validate_satellite",capital_from_published)
    folder=tmp_path/"case";folder.mkdir()
    result=runner.joint_case(inputs,spec,folder)
    assert result["status"]=="passed-independent-joint-account"
    assert (folder/"raw/native-events.jsonl.gz").is_file()
    capital_result=json.loads((folder/"capital-validation.json").read_text())
    physical_result=json.loads((folder/"physical-validation.json").read_text())
    manifest=json.loads((folder/"manifest.json").read_text())
    assert capital_result["all_passed"]
    assert capital_result["published_bundle"]==physical_result["published_bundle"]==manifest["published_bundle"]
    for name,digest in manifest["published_bundle"]["uncompressed_content_sha256"].items():
        with gzip.open(folder/"raw"/name,"rb") as stream:assert hashlib.sha256(stream.read()).hexdigest()==digest
    assert manifest["audit_artifact_sha256"]=={name:hashlib.sha256((folder/name).read_bytes()).hexdigest()
        for name in ("physical-validation.json","capital-validation.json")}


def test_raw_change_after_all_audits_cannot_be_sealed_as_passed(runner,tmp_path,monkeypatch):
    inputs,spec=synthetic_case(runner,monkeypatch)
    audit=runner.AUDIT.validate_satellite
    def change_after_capital(*args,**kwargs):
        checked=audit(*args,**kwargs)
        assert checked["all_passed"]
        with gzip.open(Path(args[0])/"cash.csv.gz","at") as stream:stream.write("changed-after-audit\n")
        return checked
    monkeypatch.setattr(runner.AUDIT,"validate_satellite",change_after_capital)
    folder=tmp_path/"case";folder.mkdir()
    result=runner.joint_case(inputs,spec,folder)
    assert result["status"]=="input-or-ledger-failed"
    assert not (folder/"raw").exists() and not (folder/"manifest.json").exists()
    failure=json.loads((folder/"failure.json").read_text())
    assert "published-bundle" in failure["publication_error"]


@pytest.mark.parametrize("smallcap",[False,True])
def test_five_etf_inputs_do_not_expand_market_account_instrument_declarations(runner,tmp_path,monkeypatch,smallcap):
    inputs,spec=synthetic_case(runner,monkeypatch)
    extra=inputs.bars[inputs.bars.symbol.eq("SH510300")].copy()
    extra["symbol"]="SH512100"
    inputs.bars=pd.concat([inputs.bars,extra],ignore_index=True)
    if smallcap:spec["weights_within_satellite"]={"SH512100":.99}
    folder=tmp_path/"case";folder.mkdir()
    result=runner.joint_case(inputs,spec,folder)
    assert result["status"]=="passed-independent-joint-account"
    rules=pd.read_csv(folder/"raw/instrument_rules.csv.gz")
    expected=set(runner.CONTROLLER.CORE_WEIGHTS)|({"SH512100"} if smallcap else set(runner.CONTROLLER.MARKET_WEIGHTS))
    assert set(rules.symbol)==expected
    audit=json.loads((folder/"physical-validation.json").read_text())
    assert audit["all_passed"] and audit["filled_orders"]>0


def test_pure_core_cash_dividend_survives_production_publish_and_full_capital_audit(runner,tmp_path,monkeypatch):
    inputs,spec=synthetic_case(runner,monkeypatch)
    spec.update(id="synthetic-pure-core-cash",mode="core")
    ex,pay=inputs.full_calendar[25],inputs.full_calendar[27]
    inputs.actions=pd.DataFrame([dict(symbol="SH510300",ex_date=ex,pay_date=pay,cash_per_share=.1,
        share_multiplier=1.,source_ref="official/synthetic-etf-cash")])
    inputs.bars.loc[inputs.bars.symbol.eq("SH510300")&inputs.bars.trade_date.ge(ex),["open","close"]]=9.9
    folder=tmp_path/"case";folder.mkdir()
    result=runner.joint_case(inputs,spec,folder)
    if result["status"]!="passed-independent-joint-account":
        failed=json.loads((folder/"failure.json").read_text())
        assert failed["physical"]["all_passed"]
        pytest.fail("capital failure: "+str(failed["capital"]["issues"]))
    master=pd.read_csv(folder/"raw/receivables.csv.gz")
    owned=pd.read_csv(folder/"raw/sleeve_claims.csv.gz")
    assert not master.empty and "claim_kind" not in master and "record_date" not in master
    assert owned.claim_kind.eq("cash_dividend").all()
    assert json.loads((folder/"capital-validation.json").read_text())["all_passed"]
    with gzip.open(folder/"raw/native-events.jsonl.gz","rt") as stream:
        events=[json.loads(line) for line in stream]
    manifest=json.loads((folder/"manifest.json").read_text())
    physical=json.loads((folder/"physical-validation.json").read_text())
    for field,value in (("amount",owned.amount.iloc[0]+1.),
                        ("qualification_weight",owned.qualification_weight.iloc[0]+1.),
                        ("paid_date","2099-01-01"),("claim_kind","stock_bonus_tax")):
        damaged=owned.copy();damaged.loc[0,field]=value
        damaged.to_csv(folder/"raw/sleeve_claims.csv.gz",index=False)
        rejected=runner.AUDIT.validate_satellite(folder/"raw",folder/"raw",events,
            initial_weights={"core":1.,"satellite":0.},stock_symbols=[],raw_bars=inputs.bars,
            mode="core",parameters=manifest["parameters"],physical_audit=physical,
            source_actions=inputs.actions,full_calendar=inputs.full_calendar,phase=0,require_intents=True)
        assert not rejected["all_passed"] and "claim-attribution" in {r["code"] for r in rejected["issues"]}
    owned.to_csv(folder/"raw/sleeve_claims.csv.gz",index=False)


def synthetic_case(runner,monkeypatch):
    path=Path(__file__).resolve().parent/"test_satellite_controller.py"
    spec=importlib.util.spec_from_file_location("runner_fake_source",path)
    fake=importlib.util.module_from_spec(spec);spec.loader.exec_module(fake)
    full,bars=fake.sample(43)
    stock=SimpleNamespace(market=SimpleNamespace(symbols=[]),bars=bars.iloc[:0],
        actions=pd.DataFrame(),unresolved_actions=[],lifecycle_events=pd.DataFrame())
    inputs=SimpleNamespace(stock=stock,bars=bars,actions=pd.DataFrame(),full_calendar=full,binding={})
    empty=lambda *args,**kwargs:pd.DataFrame()
    for name in ("audit_held_action_conflicts","audit_held_lifecycle_events","audit_executed_quote_validity"):
        monkeypatch.setattr(runner.INPUTS.MATRIX.RUNNER.MARKET,name,empty)
    return inputs,dict(id="synthetic-market",mode="market",group="joint-controls",
        period=dict(start=str(full[21].date()),end=str(full[-1].date())))


@pytest.mark.parametrize("name",["target_intents","stock_signal_targets","capital_plans","funding_plans","execution_gates","signal_priming"])
@pytest.mark.parametrize("damage",["missing-file","missing-row","missing-column","empty-value","broken-json"])
def test_published_plan_damage_is_rejected_even_when_memory_is_correct(runner,tmp_path,monkeypatch,name,damage):
    inputs,spec=synthetic_case(runner,monkeypatch)
    read=runner.read_published_bundle
    def damage_only_the_csv(raw,expected):
        path=raw/(name+".csv.gz")
        if damage=="missing-file":path.unlink()
        else:
            with gzip.open(path,"rt") as stream:content=stream.read()
            lines=content.splitlines(keepends=True)
            if damage=="missing-row":content="".join(lines[:-1])
            elif damage=="missing-column":content="".join(line.split(",",1)[-1] for line in lines)
            elif damage=="empty-value":content=content.replace(",",",,",1)
            else:content=content+"{broken-json\n"
            with gzip.open(path,"wt") as stream:stream.write(content)
        return read(raw,expected)
    monkeypatch.setattr(runner,"read_published_bundle",damage_only_the_csv)
    folder=tmp_path/"case";folder.mkdir()
    result=runner.joint_case(inputs,spec,folder)
    assert result["status"]=="input-or-ledger-failed"
    assert not (folder/"raw").exists()
    assert not (folder/"manifest.json").exists()
    failure=json.loads((folder/"failure.json").read_text())
    assert failure["publication_error"].startswith("published-bundle-")


def test_registry_storage_order_cannot_jump_registered_execution_gates(runner):
    rows=[dict(id="joint",group="joint-original-period"),dict(id="common",group="common-listed-period"),
          dict(id="stock",group="standalone-stock"),dict(id="control",group="joint-controls")]
    assert [row["id"] for row in runner.execution_order(rows)]==["stock","control","joint","common"]


@pytest.mark.parametrize("kind",["unheld-unknown","held-unknown","documented-exchange"])
def test_stock_lifecycle_execution_is_documented_only_but_full_held_audit_is_preserved(runner,tmp_path,monkeypatch,kind):
    path=Path(__file__).resolve().parent/"test_strict_replay.py"
    spec=importlib.util.spec_from_file_location("runner_lifecycle_synthetic_market",path)
    fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
    market=fixture.SyntheticMarket(sessions=45);full=market.calendar
    model=market.policies.load_models()["low_touch"]
    code=model.build_plan(market.base,200000.)["names"][0]
    old=("SH" if code.endswith(".XSHG") else "SZ")+code[:6]
    stock=market.bars()
    unknown=dict(symbol=old if kind=="held-unknown" else "SZ999999",new_symbol=None,kind="delisted",
        resolution_status="unresolved",last_quote_date=full[24],event_date=full[25],source_ref="synthetic/unknown-exit")
    rows=[unknown]
    if kind=="documented-exchange":
        new="SZ003999";market.removed_code=code;market.removed_from=full[27]
        stock=stock[~(stock.symbol.eq(old)&stock.trade_date.ge(full[27]))].copy()
        heir=pd.DataFrame(dict(symbol=new,trade_date=full,open=8.,close=8.,volume=10000000.,
            paused=False,buy_blocked=False,sell_blocked=False,is_st=False,state_known=True,high_limit=100.,low_limit=1.))
        stock=pd.concat([stock,heir],ignore_index=True)
        rows.append(dict(symbol=old,new_symbol=new,kind="share-exchange",resolution_status="documented-share-exchange",
            last_quote_date=full[26],event_date=full[27],exchange_date=full[27],record_date=full[26],
            share_available_date=full[30],source_publication_date=full[22],ratio="1.2345",
            source_ref="https://www.sse.com.cn/disclosure/synthetic-exchange",conversion_id="synthetic-conversion",
            fractional_policy="floor-whole-shares-conservative"))
    lifecycle=pd.DataFrame(rows);original=lifecycle.copy(deep=True)
    etfs=pd.DataFrame([dict(symbol=symbol,trade_date=day,open=10.,close=10.,volume=1000000.,
        paused=False,buy_blocked=False,sell_blocked=False,is_st=False,state_known=True,high_limit=100.,low_limit=1.)
        for symbol in set(runner.CONTROLLER.CORE_WEIGHTS)|set(runner.CONTROLLER.MARKET_WEIGHTS) for day in full])
    inputs=SimpleNamespace(bars=pd.concat([stock,etfs],ignore_index=True),actions=pd.DataFrame(),full_calendar=full,binding={},
        stock=SimpleNamespace(market=market,bars=stock,actions=pd.DataFrame(),unresolved_actions=[],lifecycle_events=lifecycle))
    received={};execute=runner.CONTROLLER.run_joint_account
    def capture(*args,**kwargs):
        received["execution"]=kwargs["lifecycle_events"].copy(deep=True)
        return execute(*args,**kwargs)
    monkeypatch.setattr(runner.CONTROLLER,"run_joint_account",capture)
    audit=runner.INPUTS.MATRIX.RUNNER.MARKET.audit_held_lifecycle_events
    def full_audit(holdings,events,*args,**kwargs):
        pd.testing.assert_frame_equal(events,original)
        received["full_audit"]=True
        return audit(holdings,events,*args,**kwargs)
    monkeypatch.setattr(runner.INPUTS.MATRIX.RUNNER.MARKET,"audit_held_lifecycle_events",full_audit)
    case=dict(id="synthetic-lifecycle",group="joint-original-period",mode="low_touch",phase=0,stock_slippage_bps=30,
        initial_cash=1000000,period=dict(start=str(full[21].date()),end=str(full[-1].date())),run_required=True)
    folder=tmp_path/"case";folder.mkdir()
    result=runner.joint_case(inputs,case,folder)
    assert received["full_audit"]
    assert received["execution"].resolution_status.eq("documented-share-exchange").all()
    pd.testing.assert_frame_equal(lifecycle,original)
    if kind=="held-unknown":
        assert result["status"]=="input-or-ledger-failed"
        failure=json.loads((folder/"failure.json").read_text())
        assert len(failure["lifecycle_conflicts"])>0 and not (folder/"raw").exists()
    else:
        assert result["status"]=="passed-independent-joint-account"
        if kind=="documented-exchange":
            executed=pd.read_csv(folder/"raw/lifecycle.csv.gz")
            assert executed.conversion_id.eq("synthetic-conversion").any() and executed.new_shares_issued.gt(0).any()


@pytest.mark.parametrize("mode",["core","market"])
def test_stock_execution_routing_does_not_change_control_lifecycle_argument(runner,tmp_path,monkeypatch,mode):
    inputs,spec=synthetic_case(runner,monkeypatch);spec["mode"]=mode
    life=pd.DataFrame([dict(symbol="SZ999999",new_symbol=None,resolution_status="unresolved",kind="delisted",
        last_quote_date=inputs.full_calendar[23],event_date=inputs.full_calendar[24])])
    inputs.stock.lifecycle_events=life
    run=runner.CONTROLLER.run_joint_account
    def same_control_path(*args,**kwargs):
        assert kwargs["lifecycle_events"] is life
        return run(*args,**kwargs)
    monkeypatch.setattr(runner.CONTROLLER,"run_joint_account",same_control_path)
    folder=tmp_path/"case";folder.mkdir()
    assert runner.joint_case(inputs,spec,folder)["status"]=="passed-independent-joint-account"


@pytest.mark.parametrize("changed",["manifest.json","physical-validation.json","capital-validation.json","raw/cash.csv.gz"])
def test_preserved_controls_require_original_seal_source_and_every_file(runner,tmp_path,changed):
    case=dict(id="preserved-control",group="joint-controls",run_required=True)
    folder=tmp_path/case["id"];(folder/"raw").mkdir(parents=True)
    document=dict(status="passed-independent-joint-account",execution_source_sha256={"original":"source"},published_bundle={"original":"bundle"})
    for name,value in (("manifest.json",document),("physical-validation.json",{"all_passed":True}),("capital-validation.json",{"all_passed":True})):
        (folder/name).write_text(json.dumps(value))
    (folder/"raw/cash.csv.gz").write_bytes(b"original-bytes")
    record={name.replace(".json","").replace("-","_")+"_sha256":hashlib.sha256((folder/name).read_bytes()).hexdigest()
        for name in ("manifest.json","physical-validation.json","capital-validation.json")}
    record.update(execution_source_window_sha256=runner.INPUTS.canonical_digest(document["execution_source_sha256"]),
        published_bundle=document["published_bundle"],raw_artifact_sha256={"cash.csv.gz":hashlib.sha256((folder/"raw/cash.csv.gz").read_bytes()).hexdigest()})
    protocol=dict(cases=[case],source_correction=dict(preserved_control_accounts={case["id"]:record}))
    runner.require_prior_groups(dict(group="joint-original-period"),protocol,tmp_path)
    (folder/changed).write_bytes((folder/changed).read_bytes()+b" ")
    with pytest.raises(ValueError,match="preserved control"):
        runner.require_prior_groups(dict(group="joint-original-period"),protocol,tmp_path)


@pytest.mark.parametrize("changed",["manifest.json","validation.json","execution-audit.json"])
def test_preserved_success_requires_exact_original_manifest_audits_and_source(runner,tmp_path,changed):
    stock=dict(id="preserved-stock",group="standalone-stock",run_required=True)
    folder=tmp_path/stock["id"];folder.mkdir()
    document=dict(status="passed-private-account",execution_source_sha256={"original-stock-source":"old-sha"})
    (folder/"manifest.json").write_text(json.dumps(document))
    for name in ("validation.json","execution-audit.json"):
        (folder/name).write_text(json.dumps(dict(all_passed=True,scope="full-ledger")))
    preserved={name.replace(".json","").replace("-","_")+"_sha256":hashlib.sha256((folder/name).read_bytes()).hexdigest()
               for name in ("manifest.json","validation.json","execution-audit.json")}
    preserved["execution_source_window_sha256"]=runner.INPUTS.canonical_digest(document["execution_source_sha256"])
    protocol=dict(cases=[stock],source_correction=dict(preserved_standalone_accounts={stock["id"]:preserved}))
    candidate=dict(group="joint-controls")
    runner.require_prior_groups(candidate,protocol,tmp_path)
    (folder/changed).write_text((folder/changed).read_text()+" ")
    with pytest.raises(ValueError,match="preserved original"):
        runner.require_prior_groups(candidate,protocol,tmp_path)
