"""时间隔离必须发生在股票行划分和标签成熟判断之前。"""

import copy

import pandas as pd
import pytest

from quant_research.factors.validation import (
    purged_date_split,
    validate_evaluation_contract,
    validate_fit_metadata,
)


def contract():
    return {
        "schema_version": 1,
        "split_unit": "date",
        "split_method": "purged_walk_forward",
        "min_train_months": 36,
        "validation_months": 24,
        "outer_test_months": 12,
        "refit_frequency": "annual",
        "label_maturity": "label_end_strictly_before_cutoff",
        "feature_availability": "available_at_not_after_decision_at",
        "selection_scope": "past_training_validation_only",
        "random_row_cv": False,
        "history_scope": "time_isolated_retrospective",
        "fit_metadata_required": True,
    }


def panel():
    dates = ["2018-10-31", "2018-12-14", "2019-09-30", "2019-12-31",
             "2020-01-31", "2020-12-31"]
    frame = pd.DataFrame({
        "symbol": ["A", "B", "A", "B", "A", "B"],
        "forecast_date": pd.to_datetime(dates),
        "decision_at": pd.to_datetime(dates) + pd.Timedelta(days=1),
        "available_at": pd.to_datetime(dates) + pd.Timedelta(hours=15),
        "label_start": pd.to_datetime([
            "2018-11-01 09:30", "2018-12-17 09:30", "2019-10-08 09:30",
            "2020-01-02 09:30", "2020-02-03 09:30", "2021-01-04 09:30"]),
        "label_end": pd.to_datetime([
            "2018-11-29 09:30", "2019-01-01 00:00", "2019-11-04 09:30",
            "2020-02-13 09:30", "2020-03-02 09:30", "2021-02-04 09:30"]),
        "matured": [True, True, True, True, True, False],
        "status": ["ok", "ok", "ok", "ok", "ok", "not_matured"],
    }, index=[99, 7, 13, 21, 14, 6])
    return frame


def split(frame=None, **kwargs):
    options = dict(train_start="2018-01-01", valid_start="2019-01-01",
                   test_start="2020-01-01", test_end="2020-12-31",
                   fit_cutoff="2020-01-01", test_as_of="2021-01-01")
    options.update(kwargs)
    return purged_date_split(panel() if frame is None else frame, **options)


def test_actual_label_end_is_purged_at_each_boundary_and_indices_are_iloc_positions():
    result = split()
    assert result.train_indices == (0,)
    assert result.valid_indices == (2,)
    assert result.test_indices == (4, 5)
    assert result.test_score_indices == (4,)
    assert "label_crosses_validation_boundary" in result.audit.iloc[1].reason_codes
    assert "label_not_mature_at_fit" in result.audit.iloc[3].reason_codes
    assert "test_label_not_mature" in result.audit.iloc[5].reason_codes
    assert result.coverage["input_rows"] == 6
    assert result.coverage["retained_rows"]["test"] == 2
    assert result.coverage["scored_test_rows"] == 1


def test_date_groups_are_disjoint_even_when_rows_are_shuffled_and_symbols_repeat():
    frame = pd.concat([panel(), panel().assign(symbol="C")]).sample(frac=1, random_state=7)
    result = split(frame)
    groups = [set(frame.iloc[list(indices)].forecast_date)
              for indices in (result.train_indices, result.valid_indices, result.test_indices)]
    assert all(not left & right for i, left in enumerate(groups) for right in groups[i + 1:])
    assert len(result.test_indices) == 4
    assert result.coverage["retained_months"] == {"train": 1, "validation": 1, "test": 2}


def test_different_horizons_are_purged_by_their_own_real_endpoints():
    frame = pd.concat([panel().iloc[[1]].assign(horizon=5),
                       panel().iloc[[1]].assign(horizon=60)], ignore_index=True)
    frame.loc[0, "label_end"] = pd.Timestamp("2018-12-24 09:30")
    result = split(frame)
    assert result.train_indices == (0,)
    assert result.audit.iloc[1].split == "train"
    assert "label_crosses_validation_boundary" in result.audit.iloc[1].reason_codes


def test_decision_timestamp_is_required_instead_of_using_observation_midnight():
    with pytest.raises(ValueError, match="decision_at"):
        split(panel().drop(columns="decision_at"))


def test_same_date_after_close_information_is_allowed_only_before_explicit_decision():
    frame = panel()
    frame.loc[99, "available_at"] = pd.Timestamp("2018-10-31 23:59:59")
    assert split(frame).train_indices == (0,)
    frame.loc[99, "available_at"] = pd.Timestamp("2018-11-01 00:00:01")
    result = split(frame)
    assert result.train_indices == ()
    assert "feature_not_available_at_decision" in result.audit.iloc[0].reason_codes


def test_timestamps_are_compared_in_one_explicit_local_timezone_without_flooring():
    frame = panel().astype({"available_at": "object"})
    frame.loc[99, "available_at"] = "2018-10-31T16:00:00+00:00"
    assert split(frame).train_indices == (0,)
    frame.loc[99, "available_at"] = "2018-10-31T16:00:01+00:00"
    assert split(frame).train_indices == ()


def test_same_decision_price_cannot_be_used_as_a_forward_execution_label():
    frame = panel()
    frame.loc[99, "label_start"] = frame.loc[99, "decision_at"]
    result = split(frame)
    assert result.train_indices == ()
    assert "label_start_not_after_decision" in result.audit.iloc[0].reason_codes


def test_training_status_and_maturity_are_required_even_if_timestamp_looks_old():
    frame = panel()
    frame.loc[99, ["status", "matured"]] = ["blocked", False]
    result = split(frame)
    assert result.train_indices == ()
    assert "label_status_blocked" in result.audit.iloc[0].reason_codes
    assert result.audit.iloc[0].input_index == 99


def test_future_outcome_failure_does_not_remove_a_legal_test_prediction():
    frame = panel()
    frame.loc[14, ["status", "matured"]] = ["blocked", False]
    frame.loc[14, "label_end"] = pd.NaT
    result = split(frame)
    assert result.test_indices == (4, 5)
    assert result.test_score_indices == ()
    assert result.audit.iloc[4].prediction_eligible
    assert not result.audit.iloc[4].score_eligible
    assert "label_status_blocked" in result.audit.iloc[4].reason_codes


def test_source_reason_strings_cannot_cancel_a_structural_time_violation():
    frame = panel()
    frame["reason_codes"] = [()] * len(frame)
    frame.at[99, "label_end"] = pd.Timestamp("2019-01-01")
    frame.at[99, "reason_codes"] = ("label_crosses_validation_boundary",)
    assert split(frame).train_indices == ()


def test_missing_status_is_a_coverage_reason_instead_of_an_ambiguous_boolean():
    frame = panel().astype({"status": "object"})
    frame.at[14, "status"] = pd.NA
    result = split(frame)
    assert result.test_indices == (4, 5)
    assert result.test_score_indices == ()


def test_global_test_as_of_does_not_replace_historical_model_fit_cutoff():
    result = split(test_as_of="2022-01-01")
    assert result.valid_indices == (2,)
    assert "label_not_mature_at_fit" in result.audit.iloc[3].reason_codes


def test_test_scoring_requires_explicit_as_of_and_does_not_trust_matured_flag_alone():
    result = split(test_as_of=None)
    assert result.test_indices == (4, 5)
    assert result.test_score_indices == ()
    assert "test_as_of_not_specified" in result.audit.iloc[4].reason_codes
    frame = panel()
    frame.loc[6, ["status", "matured"]] = ["ok", True]
    result = split(frame)
    assert result.test_score_indices == (4,)
    assert "label_not_mature_at_test_as_of" in result.audit.iloc[5].reason_codes


def test_a_prediction_itself_cannot_exist_before_its_decision_as_of():
    result = split(test_as_of="2020-12-31 23:59:59")
    assert result.test_indices == (4,)
    assert "decision_after_test_as_of" in result.audit.iloc[5].reason_codes


def test_empty_input_and_future_return_values_do_not_create_or_select_samples():
    empty = split(panel().iloc[:0])
    assert empty.coverage["input_rows"] == 0
    assert empty.train_indices == empty.valid_indices == empty.test_indices == ()
    first = split(panel().assign(gross_return=100.))
    second = split(panel().assign(gross_return=-100.))
    assert first.train_indices == second.train_indices
    assert first.valid_indices == second.valid_indices
    assert first.test_score_indices == second.test_score_indices


def test_feature_date_alias_is_supported_but_conflicting_dates_are_rejected():
    assert split(panel().rename(columns={"forecast_date": "feature_date"})).train_indices == (0,)
    frame = panel().assign(feature_date=lambda data: data.forecast_date)
    frame.loc[99, "feature_date"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="conflicting"):
        split(frame)


def test_non_date_observation_keys_and_later_than_first_test_fit_are_rejected():
    frame = panel()
    frame.loc[99, "forecast_date"] += pd.Timedelta(hours=15)
    with pytest.raises(ValueError, match="date-only"):
        split(frame)
    with pytest.raises(ValueError, match="first test decision"):
        split(fit_cutoff="2020-02-02")
    with pytest.raises(ValueError, match="ordered"):
        split(valid_start="2020-01-01")


def test_invalid_dates_and_missing_maturity_stay_in_full_coverage_audit():
    frame = panel()
    frame.loc[99, "label_end"] = pd.NaT
    frame.loc[13, "available_at"] = pd.NaT
    frame.loc[7, "forecast_date"] = pd.NaT
    result = split(frame)
    assert len(result.audit) == len(frame)
    assert result.train_indices == ()
    assert result.valid_indices == ()
    assert "missing_label_end" in result.audit.iloc[0].reason_codes
    assert "missing_available_at" in result.audit.iloc[2].reason_codes
    assert "invalid_forecast_date" in result.audit.iloc[1].reason_codes


@pytest.mark.parametrize("position", [0, 4])
def test_missing_feature_status_blocks_fit_and_prediction_even_with_finite_availability(position):
    frame = panel().assign(value=1., feature_status="ok")
    frame.iloc[position, frame.columns.get_loc("feature_status")] = "missing_input"
    result = split(frame)
    assert position not in result.train_indices
    assert position not in result.test_indices
    assert "feature_status_not_ok" in result.audit.iloc[position].reason_codes
    assert not result.coverage["content_validity_not_supplied"]


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_declared_long_feature_cannot_enter_train_or_test(bad_value):
    frame = panel().assign(value=1., feature_status="ok")
    frame.loc[[99, 14], "value"] = bad_value
    result = split(frame)
    assert result.train_indices == ()
    assert 4 not in result.test_indices
    assert "nonfinite_feature_value" in result.audit.iloc[0].reason_codes


@pytest.mark.parametrize("eligible", [False, None, 1, "true"])
def test_explicit_feature_eligibility_requires_a_real_true_boolean(eligible):
    frame = panel().assign(feature_eligible=True).astype({"feature_eligible": "object"})
    frame.at[99, "feature_eligible"] = eligible
    result = split(frame)
    assert result.train_indices == ()
    assert "feature_not_eligible" in result.audit.iloc[0].reason_codes


def test_timing_only_input_explicitly_reports_unverified_feature_content():
    result = split()
    assert result.train_indices == (0,)
    assert result.coverage["content_validity_not_supplied"] is True
    assert result.coverage["fit_readiness"] == "timing_only_content_unverified"


def test_wide_feature_checks_are_explicit_and_never_scan_future_return_columns():
    frame = panel().assign(alpha=1., feature_status="ok", gross_return=float("nan"))
    result = split(frame, feature_columns=["alpha"])
    assert result.train_indices == (0,)
    frame.at[99, "alpha"] = float("nan")
    assert split(frame, feature_columns=["alpha"]).train_indices == ()
    with pytest.raises(ValueError, match="outcome"):
        split(frame, feature_columns=["gross_return"])


def test_evaluation_contract_preserves_extra_experiment_fields_without_mutation():
    original = contract()
    original["primary_horizon"] = 20
    before = copy.deepcopy(original)
    assert validate_evaluation_contract(original) == before
    assert original == before


@pytest.mark.parametrize("key,value", [
    ("split_unit", "row"), ("split_method", "random_kfold"),
    ("random_row_cv", True), ("selection_scope", "full_sample"),
    ("history_scope", "independent_oos"), ("fit_metadata_required", False),
    ("label_maturity", "label_start_before_cutoff"),
    ("feature_availability", "as_of_current_download"),
    ("min_train_months", 0), ("validation_months", True),
    ("outer_test_months", 1.5),
])
def test_evaluation_contract_rejects_leaky_or_ambiguous_choices(key, value):
    candidate = contract()
    candidate[key] = value
    with pytest.raises(ValueError):
        validate_evaluation_contract(candidate)


def fit_step(**changes):
    step = {
        "name": "training-median-imputer",
        "operation": "imputation",
        "fit_scope": "training",
        "fit_dates": ["2018-10-31"],
        "max_input_available_at": "2018-11-01",
        "uses_labels": False,
    }
    step.update(changes)
    return step


def metadata(steps, **kwargs):
    options = dict(fit_cutoff="2019-01-01", allowed_fit_dates=["2018-10-31"])
    options.update(kwargs)
    return validate_fit_metadata(steps, **options)


def test_fit_metadata_accepts_only_declared_past_fit_inputs():
    steps = [fit_step(), fit_step(name="sign-estimation", operation="sign_selection",
                                 uses_labels=True, max_label_end="2018-11-29 09:30")]
    assert len(metadata(steps)) == 2


def test_fit_feature_availability_allows_equality_but_label_maturity_is_strict():
    at_cutoff = "2018-12-31T16:00:00+00:00"  # 上海2019-01-01 00:00。
    assert len(metadata([fit_step(max_input_available_at=at_cutoff)])) == 1
    with pytest.raises(ValueError, match="unavailable"):
        metadata([fit_step(max_input_available_at="2018-12-31T16:00:00.000001+00:00")])
    with pytest.raises(ValueError, match="strictly mature"):
        metadata([fit_step(operation="sign_selection", uses_labels=True,
                           max_label_end=at_cutoff)])


@pytest.mark.parametrize("changes", [
    {"fit_scope": "full_sample"},
    {"fit_scope": "test"},
    {"fit_scope": "validation"},
    {"fit_dates": ["2018-10-31", "2019-09-30"]},
    {"max_input_available_at": "2019-01-01 00:00:01"},
    {"uses_labels": True},
    {"uses_labels": True, "max_label_end": "2019-01-01"},
    {"uses_labels": "false"},
])
def test_fit_metadata_rejects_future_imputation_sign_selection_or_unreported_targets(changes):
    with pytest.raises(ValueError):
        metadata([fit_step(**changes)])


def test_validation_refit_must_be_explicit_and_bound_to_its_actual_allowed_dates():
    step = fit_step(fit_scope="training_validation", fit_dates=["2018-10-31", "2019-09-30"],
                    max_input_available_at="2019-10-01")
    with pytest.raises(ValueError, match="fit_scope"):
        metadata([step], fit_cutoff="2020-01-01")
    assert len(metadata([step], fit_cutoff="2020-01-01",
                        allowed_fit_dates=["2018-10-31", "2019-09-30"],
                        allowed_scopes=("training_validation",))) == 1


def test_fixed_prior_has_no_fitted_history_or_labels_and_cannot_disguise_full_sample_signs():
    step = {"name": "paper-direction", "operation": "sign_selection",
            "fit_scope": "fixed_prior", "uses_labels": False,
            "selection_basis": "registered-economic-prior", "fit_dates": []}
    assert len(metadata([step])) == 1
    with pytest.raises(ValueError):
        metadata([{**step, "uses_labels": True, "max_label_end": "2018-01-01"}])
    with pytest.raises(ValueError):
        metadata([{**step, "selection_basis": "full_sample_ic"}])
    with pytest.raises(ValueError):
        metadata([{**step, "fit_dates": ["2018-10-31"]}])
