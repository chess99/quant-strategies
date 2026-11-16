"""登记首批组合的最小实现；只接受调用方已purge且成熟的训练/验证窗口。

全16可见特征先独立构造共同截面秩，再关联未来标签。各因子自身覆盖与头组
换手只用于训练内代表选择。学习输入保持原始百分位秩，simple按训练方向作
经济家族等权；预测不接受标签。外层重拟合冻结方向、代表及已选超参数。
"""

from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits


KEYS = ["forecast_date", "symbol"]
LABEL_FIELDS = frozenset({"gross_return", "label_start", "label_end", "matured", "horizon"})
RIDGE_GRID = (.01, .1, 1.)
BOOST = "shallow-gradient-boosting"
MIN_PAIRS = 50


@dataclass(frozen=True)
class RankedFeatures:
    values: pd.DataFrame
    own_ranks: pd.DataFrame
    eligibility: pd.DataFrame
    coverage: pd.DataFrame

    def subset(self, dates):
        dates = pd.DatetimeIndex(dates)
        return RankedFeatures(self.values.loc[self.values.index.get_level_values("forecast_date").isin(dates)],
            self.own_ranks.loc[self.own_ranks.index.get_level_values("forecast_date").isin(dates)],
            self.eligibility.loc[self.eligibility.forecast_date.isin(dates)].copy(),
            self.coverage.loc[self.coverage.forecast_date.isin(dates)].copy())


@dataclass(frozen=True)
class CombinationFit:
    signs: dict
    representatives: tuple
    factor_families: dict
    models: dict
    selected_model: str | None
    selection_status: str
    validation_by_date: pd.DataFrame
    audit: dict


def _definitions(definitions):
    rows = [item.as_dict() if hasattr(item, "as_dict") else dict(item) for item in definitions]
    if len(rows) != 16 or len({item["id"] for item in rows}) != 16:
        raise ValueError("initial combination requires exactly the declared16 factors")
    return rows


def _keys(frame):
    frame = frame.copy()
    dates = pd.DatetimeIndex(pd.to_datetime(frame.forecast_date))
    if dates.tz is not None or dates.hasnans or not dates.equals(dates.normalize()):
        raise ValueError("forecast_date must be explicit date-only keys")
    frame["forecast_date"] = dates
    if frame.symbol.isna().any() or frame.symbol.astype(str).str.strip().eq("").any():
        raise ValueError("missing combination symbol")
    frame["symbol"] = frame.symbol.astype(str).str.strip().str.upper()
    return frame


def _true(series):
    return series.map(lambda value: isinstance(value, (bool, np.bool_)) and bool(value))


def prepare_features(features_long, context, definitions):
    """只读特征及当期基础池；返回完整资格表，缺未来Y永远不改变X的秩。"""
    definitions = _definitions(definitions)
    names = [item["id"] for item in definitions]
    features, context = pd.DataFrame(features_long), pd.DataFrame(context)
    if LABEL_FIELDS.intersection(features) or LABEL_FIELDS.intersection(context):
        raise ValueError("prepare_features must run before joining any future label columns")
    if set(KEYS + ["cohort_eligible"]).difference(context):
        raise ValueError("context requires date/symbol/cohort_eligible")
    required = KEYS + ["factor_id", "value", "feature_status", "feature_eligible", "available_at", "decision_at"]
    if set(required).difference(features):
        raise ValueError("feature inputs lack accepted visibility metadata")
    features, context = _keys(features), _keys(context)
    if context.duplicated(KEYS).any() or features.duplicated(KEYS + ["factor_id"]).any():
        raise ValueError("duplicate combination feature or context keys")
    if not set(features.factor_id).issubset(names):
        raise ValueError("feature outside registered combination batch")
    index = pd.MultiIndex.from_frame(context[KEYS]).sort_values()
    if not pd.MultiIndex.from_frame(features[KEYS]).isin(index).all():
        raise ValueError("feature keys fall outside declared observation cohort")
    numeric = pd.to_numeric(features.value, errors="coerce")
    known = pd.to_datetime(features.available_at, utc=True)
    decision = pd.to_datetime(features.decision_at, utc=True)
    expected = pd.DatetimeIndex(features.forecast_date).tz_localize("Asia/Shanghai") + pd.Timedelta(days=1)
    if not decision.notna().all() or not np.array_equal(pd.DatetimeIndex(decision).as_unit("ns").asi8,
                                                        expected.tz_convert("UTC").as_unit("ns").asi8):
        raise ValueError("decision_at differs from the registered next-day00:00 batch")
    visible = (features.feature_status.eq("ok") & _true(features.feature_eligible)
               & np.isfinite(numeric) & known.notna() & decision.notna() & known.le(decision))
    features = features.assign(_value=numeric.where(visible))
    wide = features.pivot(index=KEYS, columns="factor_id", values="_value").reindex(index=index, columns=names)
    wide.columns.name = None
    base = _true(context.set_index(KEYS).reindex(index).cohort_eligible)
    own = wide.loc[base]
    own_ranks = own.groupby(level="forecast_date").rank(method="average", pct=True)
    complete = base & wide.notna().all(axis=1)
    ranked = wide.loc[complete].groupby(level="forecast_date").rank(method="average", pct=True)
    eligibility = index.to_frame(index=False)
    eligibility["feature_eligible"] = complete.to_numpy()
    eligibility["prediction_status"] = np.where(complete, "ok", np.where(base, "incomplete_features", "outside_cohort"))
    coverage = []
    for day in sorted(context.forecast_date.unique()):
        cells = own.loc[own.index.get_level_values("forecast_date") == day]
        for name in names:
            visible_count = int(cells[name].notna().sum())
            coverage.append(dict(forecast_date=day, factor_id=name, n_requested=len(cells),
                n_visible=visible_count, fraction=visible_count/len(cells) if len(cells) else np.nan))
    return RankedFeatures(ranked, own_ranks, eligibility, pd.DataFrame(coverage))


def date_weights(index):
    """每个日期总权相等，并将训练行权重归一到均值1。"""
    if not len(index):
        raise ValueError("cannot weight an empty training sample")
    days = pd.Series(index.get_level_values("forecast_date"), index=index)
    counts = days.groupby(days).transform("size")
    return (len(index)/(days.nunique()*counts)).rename("row_weight")


def training_sample(features, labels, *, allow_empty=False):
    """Y只在既有完整X截面中取成熟有效20日结果；绝不重新排序或缩放X。"""
    labels = pd.DataFrame(labels)
    if set(KEYS + ["horizon", "status", "matured", "gross_return"]).difference(labels):
        raise ValueError("labels require explicit20-session maturity/status metadata")
    labels = _keys(labels.loc[labels.horizon.eq(20)])
    if labels.duplicated(KEYS).any():
        raise ValueError("duplicate20-session label keys")
    values = pd.to_numeric(labels.gross_return, errors="coerce")
    good = labels.status.eq("ok") & _true(labels.matured) & np.isfinite(values)
    y = pd.Series(values.where(good).to_numpy(), index=pd.MultiIndex.from_frame(labels[KEYS]))
    y = y.reindex(features.values.index)
    x, y = features.values.loc[y.notna()].copy(), y.loc[y.notna()]
    if x.empty and not allow_empty:
        raise ValueError("no mature finite training/validation targets")
    y = y.groupby(level="forecast_date").rank(method="average", pct=True).rename("target_rank")
    weights = date_weights(x.index) if len(x) else pd.Series(index=x.index, dtype=float, name="row_weight")
    return x, y, weights


def _date_ic(x, y, dates):
    paired = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    rows = []
    for day in dates:
        frame = paired.loc[paired.index.get_level_values("forecast_date") == day]
        usable = len(frame) >= MIN_PAIRS and frame.x.nunique() > 1 and frame.y.nunique() > 1
        rows.append(dict(forecast_date=day, n_pairs=len(frame),
            ic=frame.x.corr(frame.y, method="spearman") if usable else np.nan))
    return pd.DataFrame(rows)


def estimate_signs(features, labels, definitions):
    """方向只由训练common16样本的raw20期均IC或目录先验决定。"""
    x, y, _ = training_sample(features, labels)
    dates = sorted(features.eligibility.forecast_date.unique())
    signs, audit = {}, {}
    for item in _definitions(definitions):
        name, prior = item["id"], item["expected_direction"]
        if prior in {"positive", "negative"}:
            signs[name] = 1 if prior == "positive" else -1
            audit[name] = dict(origin="registered-prior", prior=prior, identified=True)
        else:
            ic = _date_ic(x[name], y, dates)
            mean = ic.ic.mean()
            identified = bool(np.isfinite(mean) and mean != 0)
            signs[name] = -1 if identified and mean < 0 else 1
            audit[name] = dict(origin="training-mean-raw20-IC" if identified else "unidentified-default-positive",
                mean_ic=float(mean) if np.isfinite(mean) else None, dates=int(ic.ic.notna().sum()), identified=identified)
    return signs, audit


def representative_statistics(features, signs):
    """先逐日own-visible覆盖；符号化own秩头20%相邻期等权股票半L1换手。"""
    dates = sorted(features.coverage.forecast_date.unique())
    coverage = features.coverage.groupby("factor_id").fraction.mean()
    result = {}
    for name in features.values.columns:
        groups = []
        for day in dates:
            own = features.own_ranks.loc[features.own_ranks.index.get_level_values("forecast_date") == day, name].dropna()
            aligned = own if signs[name] > 0 else 1-own
            selected = aligned[aligned.gt(.8)]
            groups.append(pd.Series(1/len(selected), index=selected.index.get_level_values("symbol"))
                          if len(selected) else None)
        turns = []
        for previous, current in zip(groups, groups[1:]):
            if previous is not None and current is not None:
                union = previous.index.union(current.index)
                turns.append(float((previous.reindex(union, fill_value=0)-current.reindex(union, fill_value=0)).abs().sum()/2))
        result[name] = dict(coverage=float(coverage[name]), turnover=float(np.mean(turns)) if turns else None,
                            turnover_transitions=len(turns))
    return result


def cluster_representatives(features, definitions, statistics):
    """训练日期绝对Spearman的中位数，族内complete-link，阈值0.85。"""
    families = {}
    for item in _definitions(definitions):
        families.setdefault(item["family"], []).append(item["id"])
    clusters, representatives = [], []
    for family, members in sorted(families.items()):
        members = sorted(members)
        distance = np.ones((len(members), len(members)))
        np.fill_diagonal(distance, 0.)
        for left, right in combinations(range(len(members)), 2):
            correlations = []
            for _, frame in features.values.groupby(level="forecast_date"):
                value = frame[members[left]].corr(frame[members[right]], method="spearman")
                if np.isfinite(value):
                    correlations.append(abs(value))
            distance[left, right] = distance[right, left] = 1-float(np.median(correlations)) if correlations else 1.
        labels = (fcluster(linkage(squareform(distance, checks=False), method="complete"),
                           t=1-.85, criterion="distance") if len(members) > 1 else [1])
        for label in sorted(set(labels)):
            group = tuple(name for name, value in zip(members, labels) if value == label)

            def priority(name):
                stats = statistics[name]
                coverage, turnover = stats["coverage"], stats["turnover"]
                return (-coverage if np.isfinite(coverage) else np.inf,
                        turnover is None or not np.isfinite(turnover),
                        turnover if turnover is not None and np.isfinite(turnover) else np.inf, name)

            representative = min(group, key=priority)
            representatives.append(representative)
            clusters.append(dict(family=family, members=group, representative=representative))
    return tuple(representatives), clusters


def _models():
    models = {f"ridge:{value:g}": Ridge(alpha=value) for value in RIDGE_GRID}
    models[BOOST] = HistGradientBoostingRegressor(max_leaf_nodes=7, max_iter=100,
        learning_rate=.05, l2_regularization=1., random_state=20261116, early_stopping=False)
    return models


def _fit(models, x, y, weights):
    with threadpool_limits(limits=1):
        for name, model in models.items():
            if name.startswith("ridge:"):
                model.set_params(alpha=float(name.split(":")[1])*len(x))
            model.fit(x, y, sample_weight=weights)
    return models


def select_model(means):
    """只比较学习候选；simple始终独立保留。1e-6内优先更强ridge，再优于树。"""
    finite = {name: value for name, value in means.items() if np.isfinite(value)}
    if not finite:
        return None
    best = max(finite.values())
    preference = {name: index for index, name in enumerate(("ridge:1", "ridge:0.1", "ridge:0.01", BOOST))}
    return min((name for name, value in finite.items() if best-value <= 1e-6), key=preference.__getitem__)


def fit_combinations(train_X, train_labels, valid_X, valid_labels, definitions, *, excluded_families=()):
    definitions = _definitions(definitions)
    excluded=tuple(sorted(set(excluded_families)))
    known_families={row['family'] for row in definitions}
    if set(excluded).difference(known_families) or set(excluded)==known_families:
        raise ValueError('family ablation must leave registered predictor families')
    if set(train_X.eligibility.forecast_date).intersection(valid_X.eligibility.forecast_date):
        raise ValueError("train and validation dates must be disjoint")
    if train_X.eligibility.forecast_date.max() >= valid_X.eligibility.forecast_date.min():
        raise ValueError("training must precede validation dates")
    signs, sign_audit = estimate_signs(train_X, train_labels, definitions)
    stats = representative_statistics(train_X, signs)
    representatives, clusters = cluster_representatives(train_X, definitions, stats)
    families={row['id']:row['family'] for row in definitions}
    representatives=tuple(name for name in representatives if families[name] not in excluded)
    clusters=[row for row in clusters if row['family'] not in excluded]
    x, y, weights = training_sample(train_X, train_labels)
    models = _fit(_models(), x.loc[:, representatives], y, weights)
    valid, target, _ = training_sample(valid_X, valid_labels, allow_empty=True)
    dates = sorted(valid_X.eligibility.forecast_date.unique())
    outputs, means = [], {}
    with threadpool_limits(limits=1):
        for name, model in models.items():
            prediction = (pd.Series(model.predict(valid.loc[:, representatives]), index=valid.index)
                          if len(valid) else pd.Series(index=valid.index, dtype=float))
            table = _date_ic(prediction, target, dates)
            table["model_id"] = name
            outputs.append(table)
            means[name] = float(table.ic.mean())
    selected = select_model(means)
    return CombinationFit(signs, representatives, {item["id"]: item["family"] for item in definitions},
        models, selected, "identified" if selected is not None else "not-identifiable",
        pd.concat(outputs, ignore_index=True), dict(signs=sign_audit, representative_statistics=stats,
            clusters=clusters, excluded_families=list(excluded),
            training_rows=len(x), training_dates=x.index.get_level_values("forecast_date").nunique(),
            row_weight_mean=float(weights.mean()), validation_mean_ic=means, refitted=False,
            predictor_basis="raw-common16-average-percentile-ranks; signs-only-for-simple-and-turnover",
            caller_temporal_responsibility="Already-purged mature train/validation; this module does not infer fit cutoffs."))


def predict_combinations(fitted, features):
    """完整保留特征请求网格；无需标签，未识别学习赢家的selected保持NaN。"""
    output = features.eligibility.copy().set_index(KEYS)
    x = features.values.loc[:, fitted.representatives]
    families = {}
    for name in fitted.representatives:
        aligned = x[name] if fitted.signs[name] > 0 else 1-x[name]
        families.setdefault(fitted.factor_families[name], []).append(aligned)
    family_scores = [pd.concat(columns, axis=1).mean(axis=1) for columns in families.values()]
    output["simple"] = pd.concat(family_scores, axis=1).mean(axis=1)
    with threadpool_limits(limits=1):
        for name, model in fitted.models.items():
            output[name] = pd.Series(model.predict(x), index=x.index) if len(x) else np.nan
    output["selected"] = output[fitted.selected_model] if fitted.selected_model is not None else np.nan
    return output.reset_index()


def outer_refit(fitted, past_X, past_labels):
    """只拟合已选模型；不得因过去+验证结果重选方向、代表或超参数。"""
    if fitted.selected_model is None:
        raise ValueError("unidentified validation selection cannot be released to outer refit")
    x, y, weights = training_sample(past_X, past_labels)
    models = _fit({fitted.selected_model: _models()[fitted.selected_model]},
                  x.loc[:, fitted.representatives], y, weights)
    audit = dict(fitted.audit, refitted=True, refit_rows=len(x),
                 refit_dates=x.index.get_level_values("forecast_date").nunique())
    return replace(fitted, signs=dict(fitted.signs), representatives=tuple(fitted.representatives),
                   factor_families=dict(fitted.factor_families), models=models, audit=audit)
