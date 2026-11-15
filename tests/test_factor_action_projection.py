"""有源证据与独立typed approval之间的毛经济行动投影边界。"""

from copy import deepcopy
import json

import pandas as pd
import pytest

from quant_research.factors.action_projection import (
    base_action_digest, project_gross_actions, review_digest,
)


def raw(symbol="600000.SH", ex="20240104", cash=None):
    return dict(ts_code=symbol, end_date="20231231", ann_date="20240101",
                div_proc="实施", stk_div=0.5, stk_bo_rate=None, stk_co_rate=0.5,
                cash_div=cash, cash_div_tax=cash, record_date="20240103",
                ex_date=ex, pay_date=None, div_listdate="20240104", imp_ann_date="20240101")


def base(**changes):
    row = dict(symbol="SH600000", ex_date="2024-01-04", record_date=None,
               cash_per_share=None, share_multiplier=1.5, share_available_date=None,
               source_ref="legacy/combined", global_share_unit_multiplier=1.5)
    row.update(changes)
    return row


def candidate(version=None, **changes):
    row = dict(symbol="SH600000", ex_date="2024-01-04", record_date="2024-01-03",
               reasons=["vendor-unknown-or-invalid-terms"],
               vendor_versions=[dict(raw=raw() if version is None else version)])
    row.update(changes)
    return row


def reviews():
    return dict(original=dict(schema_version=1, events=[]),
                cash=dict(schema_version=1, runtime_projection_approved=False,
                          source_documents=[], entries=[]),
                reorganization=dict(schema_version=1, runtime_projection_approved=False,
                                    source_documents=[], events=[]))


def cash_entry():
    return dict(id="cash-one", symbol="SH600000", ex_date="2024-01-04", source_ids=["doc"],
        disposition="replace-one-combined-event-from-official-original",
        observed_inputs=dict(raw_vendor_versions=[raw(cash=0.2)]),
        canonical_action=dict(symbol="SH600000", action_type="distribution",
            ex_date="2024-01-04", record_date="2024-01-03", cash_per_share="1.20",
            share_multiplier="1", stock_bonus_rate="0", capital_conversion_rate="0",
            share_available_date=None, source_ref="https://example.org/official.pdf",
            source_publication_date="2024-01-01", cash_tax_basis="gross-before-tax",
            cash_components=[dict(kind="annual", cash_per_share="1.00"),
                             dict(kind="special", cash_per_share="0.20")]))


def with_cash():
    out = reviews()
    out["cash"]["entries"] = [cash_entry()]
    out["cash"]["source_documents"] = [dict(id="doc", url="https://example.org/official.pdf",
        publication_date="2024-01-01")]
    return out


def third_party():
    return dict(symbol="SH600000", vendor_event_date="2024-01-04",
        classification="third-party-capitalization", raw_vendor_signatures=[raw()],
        source_document_ids=["reorg-doc"], ordinary_holder=dict(ordinary_new_share_increment="0"),
        runtime_action=None, dates=dict(record_date="2024-01-03"))


def with_reorg():
    out = reviews()
    out["reorganization"]["events"] = [third_party()]
    out["reorganization"]["source_documents"] = [dict(document_id="reorg-doc",
        source_ref="https://example.org/reorg.pdf", source_publication_date="2024-01-01")]
    return out


def approval(source_reviews, *, cash=(), original=(), reorganization=(), base_revisions=()):
    allowed = dict(cash=list(cash), original=list(original), reorganization=list(reorganization))
    return dict(schema_version=1, scope="gross-economic-information",
        reviews={name:dict(sha256=review_digest(review), allowed_entry_ids=allowed[name])
                 for name,review in source_reviews.items()}, base_revisions=list(base_revisions))


def project(source_reviews=None, *, actions=None, unresolved=None, permit=None):
    source_reviews = reviews() if source_reviews is None else source_reviews
    return project_gross_actions([] if actions is None else actions,
        [] if unresolved is None else unresolved,
        original_review=source_reviews["original"], cash_review=source_reviews["cash"],
        reorganization_review=source_reviews["reorganization"], approval=permit)


def test_source_review_false_or_true_is_never_itself_runtime_authority():
    source = with_cash()
    for value in [False, True]:
        source["cash"]["runtime_projection_approved"] = value
        with pytest.raises(ValueError, match="approval"):
            project(source, actions=[base()])
    with pytest.raises(ValueError, match="scope"):
        project(source, permit=source["cash"])


@pytest.mark.parametrize("change", ["scope", "hash", "unknown-entry"])
def test_typed_scope_hash_and_entry_id_are_required(change):
    source = with_cash()
    permit = approval(source, cash=["cash-one"])
    if change == "scope":permit["scope"] = "broker-execution"
    elif change == "hash":permit["reviews"]["cash"]["sha256"] = "0" * 64
    else:permit["reviews"]["cash"]["allowed_entry_ids"] = ["not-in-source"]
    with pytest.raises(ValueError):
        project(source, actions=[base()], permit=permit)


def test_independent_approval_replaces_one_combined_event_not_its_components_twice():
    source = with_cash()
    original = [base(cash_per_share=0.2), base(symbol="SZ000001", cash_per_share=None)]
    result = project(source, actions=original, unresolved=[candidate(raw(cash=0.2))],
                     permit=approval(source, cash=["cash-one"]))
    assert len(result.actions) == 2
    row = result.actions[result.actions.symbol.eq("SH600000")].iloc[0]
    assert row.cash_per_share == "1.20" and row.share_multiplier == "1"
    assert row.record_date == pd.Timestamp("2024-01-03")
    assert row.global_share_unit_multiplier == 1.5
    assert result.actions[result.actions.symbol.eq("SZ000001")].iloc[0].cash_per_share is None
    assert not result.unresolved
    assert result.audit["scope"] == "gross-economic-information"
    assert result.audit["market_price_or_volume_units_modified"] is False
    assert original[0]["cash_per_share"] == 0.2


def test_unapproved_cash_entry_does_not_apply_source_only_canonical_terms():
    source = with_cash()
    result = project(source, actions=[base(cash_per_share=0.2)],
                     unresolved=[candidate()], permit=approval(source))
    assert result.actions.iloc[0].cash_per_share == 0.2
    assert result.unresolved
    assert any(item["kind"] == "entry-not-approved" for item in result.uncertainty)


@pytest.mark.parametrize("change", ["cash-sum", "cash-none", "share-sum", "source", "source-date"])
def test_canonical_amount_components_and_sources_are_not_relaxed(change):
    source = with_cash()
    action = source["cash"]["entries"][0]["canonical_action"]
    if change == "cash-sum":action["cash_per_share"] = "1.200000000001"
    elif change == "cash-none":action["cash_per_share"] = None
    elif change == "share-sum":action["share_multiplier"] = "1.1"
    elif change == "source":action["source_ref"] = "https://example.org/unreviewed.pdf"
    else:action["source_publication_date"] = "2024-01-02"
    with pytest.raises(ValueError):
        project(source, actions=[base()], permit=approval(source, cash=["cash-one"]))


def test_canonical_replacement_does_not_erase_unrelated_lifecycle_problem():
    source = with_cash()
    result = project(source, actions=[base()],
        unresolved=[candidate(reasons=["unresolved-lifecycle"])],
        permit=approval(source, cash=["cash-one"]))
    assert result.actions.iloc[0].cash_per_share == "1.20"
    assert len(result.unresolved) == 1
    assert "unresolved-lifecycle" in result.unresolved[0]["reasons"]


def test_ghost_rejection_requires_full_raw_dictionary_and_keeps_other_versions():
    source = reviews()
    ghost = raw(ex=None, cash=0.20737)
    source["cash"]["entries"] = [dict(id="ghost", symbol="SH600000", ex_date=None,
        disposition="reject-exact-vendor-row-as-ordinary-distribution", canonical_action=None,
        source_ids=["doc"], observed_inputs=dict(raw_vendor_versions=[ghost]))]
    source["cash"]["source_documents"] = [dict(id="doc", url="https://example.org/official.pdf",
                                               publication_date="2024-01-01")]
    changed = dict(ghost, cash_div_tax=0.0)
    missing_field = dict(ghost);missing_field.pop("cash_div")
    problem = candidate(ex_date=None, reasons=["vendor-invalid-ex-date"],
        vendor_versions=[dict(raw=ghost), dict(raw=changed), dict(raw=missing_field)])
    untouched = deepcopy(problem)
    result = project(source, unresolved=[problem], permit=approval(source, cash=["ghost"]))
    assert result.actions.empty and len(result.rejected_versions) == 1
    assert result.rejected_versions[0]["raw"] == ghost
    assert [v["raw"] for v in result.unresolved[0]["vendor_versions"]] == [changed, missing_field]
    assert problem == untouched


def test_ghost_removes_only_its_exact_raw_event_not_company_or_year():
    source = reviews()
    ghost = raw(ex=None, cash=0.20737)
    source["cash"].update(source_documents=[dict(id="doc", url="https://example.org/a.pdf",
        publication_date="2024-01-01")], entries=[dict(id="ghost", symbol="SH600000", ex_date=None,
        disposition="reject-exact-vendor-row-as-ordinary-distribution", canonical_action=None,
        source_ids=["doc"], observed_inputs=dict(raw_vendor_versions=[ghost]))])
    result = project(source, unresolved=[candidate(ghost, ex_date=None,
        reasons=["vendor-invalid-ex-date"]), candidate()], permit=approval(source, cash=["ghost"]))
    assert len(result.unresolved) == 1 and result.unresolved[0]["ex_date"] == "2024-01-04"
    assert result.actions.empty


def test_third_party_version_rejection_never_creates_ordinary_zero_action():
    source = with_reorg()
    result = project(source, unresolved=[candidate()],
                     permit=approval(source, reorganization=["SH600000@2024-01-04"]))
    assert result.actions.empty and not result.unresolved
    assert len(result.rejected_versions) == 1
    assert result.rejected_versions[0]["raw"]["cash_div_tax"] is None


def test_third_party_base_action_needs_a_separate_exact_base_revision():
    source = with_reorg()
    result = project(source, actions=[base()], unresolved=[candidate()],
                     permit=approval(source, reorganization=["SH600000@2024-01-04"]))
    assert len(result.actions) == 1 and result.actions.iloc[0].share_multiplier == 1.5
    assert result.unresolved
    assert any("base-action-revision-not-approved" in x["reasons"] for x in result.unresolved)
    assert len(result.rejected_versions) == 1


def test_exact_base_revision_deletes_only_approved_row_and_detects_amount_changes():
    source = with_reorg()
    row = base()
    revision = dict(review="reorganization", entry_id="SH600000@2024-01-04",
        operation="remove-exact-base-action", base_action_sha256=base_action_digest(row))
    permit = approval(source, reorganization=["SH600000@2024-01-04"], base_revisions=[revision])
    result = project(source, actions=[row], unresolved=[candidate()], permit=permit)
    assert result.actions.empty and not result.unresolved
    assert result.audit["removed_base_action_count"] == 1
    with pytest.raises(ValueError, match="base"):
        project(source, actions=[base(cash_per_share=0.0)], unresolved=[candidate()], permit=permit)
    assert base_action_digest(row) != base_action_digest(base(cash_per_share=0.0))


def test_exact_third_party_rejection_does_not_swallow_another_raw_version():
    source = with_reorg()
    alternate = raw(cash=0.0)
    result = project(source, unresolved=[candidate(vendor_versions=[dict(raw=raw()), dict(raw=alternate)])],
                     permit=approval(source, reorganization=["SH600000@2024-01-04"]))
    assert len(result.rejected_versions) == 1
    assert result.unresolved[0]["vendor_versions"][0]["raw"] == alternate


def test_original_conditional_metadata_is_reattached_without_old_frozen_proof():
    source = reviews()
    window = dict(start="2024-01-02", end="2024-01-03")
    source["original"]["events"] = [dict(symbol="SH600000", ex_date="2024-01-04",
        eligibility_no_acquisition_window=window, eligibility_model_scope="ordinary unit only",
        source_ref="https://example.org/original.pdf", source_publication_date="2024-01-01",
        frozen_schedule_scope_proof=dict(possible_window_buys=0))]
    original = base(frozen_schedule_scope_proof=dict(possible_window_buys=0))
    result = project(source, actions=[original], permit=approval(source,
        original=["SH600000@2024-01-04"]))
    row = result.actions.iloc[0].to_dict()
    assert row["eligibility_no_acquisition_window"] == window
    assert row["conditional_entitlement"] is True
    assert "frozen_schedule_scope_proof" not in row
    assert "frozen_scope_proof" not in row
    assert original["frozen_schedule_scope_proof"] == {"possible_window_buys":0}


@pytest.mark.parametrize("symbol,no_ex", [("SZ002326", False), ("SZ300116", True)])
def test_source_known_conditional_reorganization_stays_unresolved_without_invented_terms(symbol,no_ex):
    source = reviews()
    source["reorganization"]["events"] = [dict(symbol=symbol, vendor_event_date="2024-01-04",
        classification="conditional-ordinary-right", raw_vendor_signatures=[raw()],
        no_ex_rights=no_ex, ordinary_holder=dict(cash_per_share=None, excluded_holders=["controller"]),
        dates=dict(official_ex_date=None, ordinary_share_available_date=None), source_document_ids=[])]
    result = project(source, permit=approval(source, reorganization=[symbol+"@2024-01-04"]))
    assert result.actions.empty and len(result.unresolved) == 1
    known = result.unresolved[0]["known_source_evidence"]
    assert known["no_ex_rights"] == no_ex
    assert known["ordinary_holder"]["cash_per_share"] is None
    assert "conditional-source-not-runtime-projected" in result.unresolved[0]["reasons"]


def test_file_review_hash_is_exact_bytes_and_cannot_be_reused_after_edit(tmp_path):
    source = with_cash()
    path = tmp_path/"cash-review.json"
    path.write_text(json.dumps(source["cash"],ensure_ascii=False,indent=2))
    source["cash"] = path
    permit = approval(source,cash=["cash-one"])
    assert review_digest(path) != review_digest(json.loads(path.read_text()))
    result = project(source,actions=[base()],permit=permit)
    assert result.actions.iloc[0].cash_per_share == "1.20"
    path.write_text(path.read_text()+"\n")
    with pytest.raises(ValueError,match="hash"):
        project(source,actions=[base()],permit=permit)


def test_duplicate_base_event_cannot_be_silently_kept_last():
    source=reviews()
    with pytest.raises(ValueError,match="duplicate"):
        project(source,actions=[base(),base()],permit=approval(source))


def test_exact_raw_rejection_does_not_remove_an_unrelated_problem_on_same_event():
    source = with_reorg()
    result = project(source, unresolved=[candidate(reasons=["unresolved-lifecycle"])],
                     permit=approval(source,reorganization=["SH600000@2024-01-04"]))
    assert len(result.rejected_versions) == 1
    assert len(result.unresolved) == 1
    assert result.unresolved[0]["vendor_versions"] == []
    assert result.unresolved[0]["reasons"] == ["unresolved-lifecycle"]


def test_unapproved_original_condition_is_explicitly_unresolved_not_silently_ordinary():
    source = reviews()
    source["original"]["events"] = [dict(symbol="SH600000",ex_date="2024-01-04",
        eligibility_no_acquisition_window=dict(start="2024-01-02",end="2024-01-03"))]
    result=project(source,actions=[base()],permit=approval(source))
    assert len(result.unresolved)==1
    assert "conditional-metadata-not-approved" in result.unresolved[0]["reasons"]
    assert "eligibility_no_acquisition_window" not in result.actions.columns


def test_unapproved_canonical_review_does_not_turn_unflagged_base_into_approved_fact():
    source=with_cash()
    result=project(source,actions=[base()],permit=approval(source))
    assert result.unresolved
    assert "entry-not-approved" in result.unresolved[0]["reasons"]


@pytest.mark.parametrize("kind",["ghost","third-party"])
def test_raw_rejection_also_requires_bound_document_ids_and_public_source(kind):
    if kind=="third-party":
        source=with_reorg();source["reorganization"]["source_documents"]=[]
        permit=approval(source,reorganization=["SH600000@2024-01-04"])
    else:
        source=reviews()
        source["cash"]["entries"]=[dict(id="ghost",symbol="SH600000",ex_date=None,
            disposition="reject-exact-vendor-row-as-ordinary-distribution",canonical_action=None,
            source_ids=["missing-doc"],observed_inputs=dict(raw_vendor_versions=[raw(ex=None)]))]
        permit=approval(source,cash=["ghost"])
    with pytest.raises(ValueError,match="source"):
        project(source,unresolved=[candidate()],permit=permit)


def test_canonical_disposition_is_not_an_arbitrary_authorized_operation():
    source=with_cash();source["cash"]["entries"][0]["disposition"]="arbitrary-rewrite"
    with pytest.raises(ValueError,match="disposition"):
        project(source,actions=[base()],permit=approval(source,cash=["cash-one"]))


@pytest.mark.parametrize("field",["raw_open","volume","global_share_unit_multiplier"])
def test_gross_approval_does_not_authorize_market_price_or_volume_field_overwrite(field):
    source=with_cash();source["cash"]["entries"][0]["canonical_action"][field]=99
    with pytest.raises(ValueError,match="canonical field"):
        project(source,actions=[base()],permit=approval(source,cash=["cash-one"]))


def test_approval_can_be_separate_json_file(tmp_path):
    source=with_cash();permit=approval(source,cash=["cash-one"])
    path=tmp_path/"approval.json";path.write_text(json.dumps(permit))
    out=project(source,actions=[base()],permit=path)
    assert out.actions.iloc[0].cash_per_share=="1.20"
