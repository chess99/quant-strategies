"""登记组合的标签隔离、日期权重及训练内选择；只用合成数据。"""

import numpy as np
import pandas as pd
import pytest

from quant_research.factors.combinations import (
    CombinationFit, RankedFeatures, cluster_representatives, estimate_signs,
    date_weights, fit_combinations, outer_refit, predict_combinations,
    prepare_features, representative_statistics, select_model, training_sample,
)
from quant_research.factors.experiment import load_experiment


DEFINITIONS = load_experiment().factors
IDS = [item.id for item in DEFINITIONS]
DATES = pd.bdate_range("2020-01-02", periods=6)


def inputs(counts=(60, 60, 60, 60, 60, 60)):
    rng = np.random.default_rng(2701)
    features, context, labels = [], [], []
    for day, count in zip(DATES, counts):
        values = rng.normal(size=(count, 16))
        for number in range(count):
            symbol = "S" + str(number).zfill(4)
            decision = day.tz_localize("Asia/Shanghai") + pd.Timedelta(days=1)
            context.append(dict(symbol=symbol, forecast_date=day, cohort_eligible=True))
            for column, factor in enumerate(IDS):
                features.append(dict(symbol=symbol, forecast_date=day, factor_id=factor,
                    value=values[number, column], feature_status="ok", feature_eligible=True,
                    available_at=day.tz_localize("Asia/Shanghai")+pd.Timedelta(hours=16), decision_at=decision))
            labels.append(dict(symbol=symbol, forecast_date=day, horizon=20, status="ok",
                matured=True, gross_return=values[number, 0]+values[number, 5]*.1))
    return pd.DataFrame(features), pd.DataFrame(context), pd.DataFrame(labels)


def ranked():
    features, context, labels = inputs()
    return prepare_features(features, context, DEFINITIONS), labels


def fit():
    frame, labels = ranked()
    return fit_combinations(frame.subset(DATES[:4]), labels[labels.forecast_date.isin(DATES[:4])],
        frame.subset(DATES[4:]), labels[labels.forecast_date.isin(DATES[4:])], DEFINITIONS)


def test_family_ablation_keeps_full_common_input_cohort_and_only_removes_registered_family():
    frame, labels = ranked()
    before = frame.values.copy()
    family = 'trading-activity'
    fitted = fit_combinations(frame.subset(DATES[:4]), labels[labels.forecast_date.isin(DATES[:4])],
        frame.subset(DATES[4:]), labels[labels.forecast_date.isin(DATES[4:])], DEFINITIONS,
        excluded_families=[family])
    assert all(fitted.factor_families[name] != family for name in fitted.representatives)
    assert fitted.audit['excluded_families'] == [family]
    pd.testing.assert_frame_equal(frame.values,before)
    output = predict_combinations(fitted,frame)
    assert len(output) == len(frame.eligibility)
    refitted=outer_refit(fitted,frame,labels)
    assert refitted.representatives == fitted.representatives
    assert refitted.audit['excluded_families'] == [family]


def test_family_ablation_rejects_unknown_or_empty_predictor_specification():
    frame, labels = ranked()
    train=frame.subset(DATES[:4]);valid=frame.subset(DATES[4:])
    y1=labels[labels.forecast_date.isin(DATES[:4])];y2=labels[labels.forecast_date.isin(DATES[4:])]
    for excluded in (['invented'],sorted({d.family for d in DEFINITIONS})):
        with pytest.raises(ValueError,match='family'):
            fit_combinations(train,y1,valid,y2,DEFINITIONS,excluded_families=excluded)


def test_future_missing_labels_never_change_x_percentile_ranks():
    frame, labels = ranked()
    labels.loc[labels.symbol.eq("S0000"), "gross_return"] = np.nan
    x, y, weights = training_sample(frame, labels)
    pd.testing.assert_frame_equal(x, frame.values.loc[x.index])
    assert x[IDS[0]].min() >= 1/60
    assert not x.index.get_level_values("symbol").isin(["S0000"]).any()
    assert weights.mean() == pytest.approx(1.) and y.between(0, 1).all()


def test_complete_visible16_cohort_is_ranked_before_any_label_join():
    features, context, labels = inputs()
    one = features.symbol.eq("S0000") & features.factor_id.eq(IDS[0])
    features.loc[one, "available_at"] += pd.Timedelta(days=2)
    frame = prepare_features(features, context, DEFINITIONS)
    assert len(frame.values) == 6*59
    assert frame.values.groupby(level="forecast_date").min().eq(1/59).all().all()
    assert not frame.eligibility.loc[frame.eligibility.symbol.eq("S0000"), "feature_eligible"].any()
    with pytest.raises(ValueError, match="label"):
        prepare_features(features.merge(labels, on=["symbol", "forecast_date"]), context, DEFINITIONS)
    features["decision_at"] += pd.Timedelta(days=2)
    with pytest.raises(ValueError, match="decision_at"):
        prepare_features(features, context, DEFINITIONS)


def test_ties_use_average_percentile_ranks_and_no_missing_factor_imputation():
    features, context, _ = inputs()
    features.loc[features.factor_id.eq(IDS[0]), "value"] = 1.
    features = features[~(features.symbol.eq("S0000") & features.factor_id.eq(IDS[1]))]
    frame = prepare_features(features, context, DEFINITIONS)
    assert frame.values[IDS[0]].eq(30/59).all()
    assert len(frame.values) == 59*6


def test_microsecond_timestamp_storage_preserves_the_actual_decision_boundary():
    features, context, _ = inputs()
    for field in ("available_at", "decision_at"):
        features[field] = pd.DatetimeIndex(features[field]).as_unit("us")
    assert prepare_features(features, context, DEFINITIONS).eligibility.feature_eligible.all()


def test_date_weight_totals_are_equal_with_unequal_cross_sections():
    features, context, labels = inputs(counts=(50, 100, 60, 70, 80, 90))
    frame = prepare_features(features, context, DEFINITIONS)
    _, _, weights = training_sample(frame, labels)
    totals = weights.groupby(level="forecast_date").sum()
    assert totals.max() == pytest.approx(totals.min())
    assert weights.mean() == pytest.approx(1.)
    pd.testing.assert_series_equal(weights, date_weights(weights.index))


def test_train_only_signs_refit_freezes_choices_and_predictions_never_read_labels():
    frame, labels = ranked()
    fitted = fit()
    assert fitted.signs[IDS[0]] == 1
    original_signs, representatives = dict(fitted.signs), tuple(fitted.representatives)
    changed = labels.copy()
    changed["gross_return"] *= -1
    refitted = outer_refit(fitted, frame, changed)
    assert refitted.signs == original_signs and tuple(refitted.representatives) == representatives
    assert refitted.selected_model == fitted.selected_model
    first = predict_combinations(refitted, frame)
    changed["gross_return"] = np.arange(len(changed))*999.
    pd.testing.assert_frame_equal(first, predict_combinations(refitted, frame))
    assert {"simple", "selected", fitted.selected_model}.issubset(first)
    assert set(refitted.models) == {fitted.selected_model}


def test_validation_outcomes_never_reselect_training_signs_clusters_or_representatives():
    frame, labels = ranked()
    train = labels[labels.forecast_date.isin(DATES[:4])]
    valid = labels[labels.forecast_date.isin(DATES[4:])].copy()
    first = fit_combinations(frame.subset(DATES[:4]), train, frame.subset(DATES[4:]), valid, DEFINITIONS)
    valid["gross_return"] *= -1
    second = fit_combinations(frame.subset(DATES[:4]), train, frame.subset(DATES[4:]), valid, DEFINITIONS)
    assert first.signs == second.signs
    assert first.representatives == second.representatives
    assert first.audit["clusters"] == second.audit["clusters"]


def test_registered_models_use_row_scaled_ridge_and_exact_boosting_configuration():
    fitted = fit()
    n = fitted.audit["training_rows"]
    for value in (.01, .1, 1.):
        assert fitted.models[f"ridge:{value:g}"].alpha == pytest.approx(value*n)
    boost = fitted.models["shallow-gradient-boosting"]
    params = boost.get_params()
    assert {key: params[key] for key in ("max_leaf_nodes", "max_iter", "learning_rate", "l2_regularization", "random_state", "early_stopping")} == {
        "max_leaf_nodes": 7, "max_iter": 100, "learning_rate": .05,
        "l2_regularization": 1., "random_state": 20261116, "early_stopping": False}


def test_unidentified_sign_defaults_positive_and_undefined_validation_selects_no_winner():
    frame, labels = ranked()
    labels["gross_return"] = 0.
    signs, audit = estimate_signs(frame.subset(DATES[:4]), labels, DEFINITIONS)
    assert set(signs.values()) == {1} and all(not row["identified"] for row in audit.values())
    fitted = fit_combinations(frame.subset(DATES[:4]), labels[labels.forecast_date.isin(DATES[:4])],
        frame.subset(DATES[4:]), labels[labels.forecast_date.isin(DATES[4:])], DEFINITIONS)
    assert fitted.selected_model is None and fitted.selection_status == "not-identifiable"
    prediction = predict_combinations(fitted, frame)
    assert prediction.simple.notna().all() and prediction.selected.isna().all()
    with pytest.raises(ValueError, match="unidentified"):
        outer_refit(fitted, frame, labels)


def test_registered_priors_override_training_direction_and_zero_mean_is_unidentified():
    features, context, labels = inputs()
    labels["gross_return"] = labels.symbol.str[-4:].astype(int)
    labels.loc[labels.forecast_date.isin(DATES[2:4]), "gross_return"] *= -1
    features.loc[features.factor_id.eq(IDS[0]), "value"] = features.loc[
        features.factor_id.eq(IDS[0]), "symbol"].str[-4:].astype(int)
    frame = prepare_features(features, context, DEFINITIONS).subset(DATES[:4])
    signs, audit = estimate_signs(frame, labels, DEFINITIONS)
    assert signs[IDS[0]] == 1 and audit[IDS[0]]["mean_ic"] == 0.
    assert not audit[IDS[0]]["identified"]
    definitions = [item.as_dict() for item in DEFINITIONS]
    definitions[0]["expected_direction"] = "negative"
    definitions[1]["expected_direction"] = "positive"
    signs, audit = estimate_signs(frame, labels, definitions)
    assert signs[IDS[0]] == -1 and signs[IDS[1]] == 1
    assert audit[IDS[0]]["origin"] == "registered-prior"


def test_no_valid_future_targets_is_a_reported_unidentified_selection_not_a_default_model():
    frame, labels = ranked()
    valid = labels[labels.forecast_date.isin(DATES[4:])].copy()
    valid["gross_return"] = np.nan
    fitted = fit_combinations(frame.subset(DATES[:4]), labels[labels.forecast_date.isin(DATES[:4])],
        frame.subset(DATES[4:]), valid, DEFINITIONS)
    assert fitted.selected_model is None
    assert fitted.validation_by_date.n_pairs.eq(0).all()


def test_validation_ties_prefer_stronger_ridge_then_ridge_over_boosting():
    assert select_model({"ridge:0.01": .2, "ridge:0.1": .2, "ridge:1": .2, "shallow-gradient-boosting": .2000008}) == "ridge:1"
    assert select_model({"ridge:0.01": .2, "ridge:0.1": .19, "ridge:1": .18, "shallow-gradient-boosting": .200002}) == "shallow-gradient-boosting"
    assert select_model({"ridge:1": np.nan, "shallow-gradient-boosting": np.nan}) is None


def test_coverage_precedes_turnover_then_finite_turnover_and_lexical_order():
    features, context, _ = inputs()
    left = features.loc[features.factor_id.eq(IDS[0]), KEYS_FOR_TEST + ["value"]]
    lookup = left.set_index(KEYS_FOR_TEST).value
    where = features.factor_id.eq(IDS[1])
    features.loc[where, "value"] = [lookup.loc[(row.forecast_date, row.symbol)]
        for row in features.loc[where].itertuples()]
    frame = prepare_features(features, context, DEFINITIONS).subset(DATES[:4])
    stats = {name: dict(coverage=1., turnover=.5) for name in IDS}
    stats[IDS[0]], stats[IDS[1]] = dict(coverage=.9, turnover=.9), dict(coverage=.8, turnover=.1)
    _, clusters = cluster_representatives(frame, DEFINITIONS, stats)
    cluster = next(row for row in clusters if IDS[0] in row["members"])
    assert set(cluster["members"]) == {IDS[0], IDS[1]} and cluster["representative"] == IDS[0]
    stats[IDS[0]], stats[IDS[1]] = dict(coverage=1., turnover=None), dict(coverage=1., turnover=.9)
    _, clusters = cluster_representatives(frame, DEFINITIONS, stats)
    assert next(row for row in clusters if IDS[0] in row["members"])["representative"] == IDS[1]
    stats[IDS[0]], stats[IDS[1]] = dict(coverage=1., turnover=None), dict(coverage=1., turnover=None)
    _, clusters = cluster_representatives(frame, DEFINITIONS, stats)
    assert next(row for row in clusters if IDS[0] in row["members"])["representative"] == min(IDS[:2])


KEYS_FOR_TEST = ["forecast_date", "symbol"]


def test_complete_link_does_not_chain_merge_or_cross_economic_families():
    features, context, _ = inputs(counts=(300,)*6)
    rng = np.random.default_rng(304)
    a = rng.normal(size=300)
    b = a + .5*rng.normal(size=300)
    c = b + .5*rng.normal(size=300)
    for name, values in ((IDS[0], a), (IDS[1], b), (IDS[2], c), (IDS[10], a)):
        features.loc[features.factor_id.eq(name), "value"] = np.tile(values, 6)
    frame = prepare_features(features, context, DEFINITIONS).subset(DATES[:4])
    stats = {name: dict(coverage=1., turnover=0.) for name in IDS}
    _, clusters = cluster_representatives(frame, DEFINITIONS, stats)
    assert all(not set(IDS[:3]).issubset(row["members"]) for row in clusters)
    assert any(len(set(IDS[:3]).intersection(row["members"])) == 2 for row in clusters)
    assert all(not {IDS[0], IDS[10]}.issubset(row["members"]) for row in clusters)


def test_own_coverage_is_date_equal_and_top_turnover_does_not_fill_empty_transitions():
    features, context, _ = inputs(counts=(50, 100, 60, 60, 60, 60))
    mask = features.forecast_date.eq(DATES[0]) & features.symbol.lt("S0025") & features.factor_id.eq(IDS[0])
    features.loc[mask, "value"] = np.nan
    frame = prepare_features(features, context, DEFINITIONS).subset(DATES[:2])
    stats = representative_statistics(frame, {name: 1 for name in IDS})
    assert stats[IDS[0]]["coverage"] == .75
    frame, _ = ranked()
    own = frame.own_ranks.copy()
    for number, day in enumerate(DATES):
        values = np.arange(1, 61)/60
        own.loc[day, IDS[0]] = .5 if number == 3 else values[::-1] if number == 2 else values
    frame = RankedFeatures(frame.values, own, frame.eligibility, frame.coverage)
    stats = representative_statistics(frame, {name: 1 for name in IDS})
    assert stats[IDS[0]]["turnover_transitions"] == 3
    assert stats[IDS[0]]["turnover"] == pytest.approx(1/3)


def test_simple_baseline_weights_families_equally_and_keeps_the_full_prediction_grid():
    frame, _ = ranked()
    reps = (IDS[0], IDS[1], IDS[10])
    fitted = CombinationFit({name: 1 for name in IDS}, reps,
        {IDS[0]: "first", IDS[1]: "first", IDS[10]: "second"}, {}, None,
        "not-identifiable", pd.DataFrame(), {})
    prediction = predict_combinations(fitted, frame).set_index(KEYS_FOR_TEST)
    expected = ((frame.values[IDS[0]]+frame.values[IDS[1]])/2+frame.values[IDS[10]])/2
    np.testing.assert_allclose(prediction.simple, expected)
    fitted.signs[IDS[0]] = -1
    prediction = predict_combinations(fitted, frame).set_index(KEYS_FOR_TEST)
    expected = ((1-frame.values[IDS[0]]+frame.values[IDS[1]])/2+frame.values[IDS[10]])/2
    np.testing.assert_allclose(prediction.simple, expected)
