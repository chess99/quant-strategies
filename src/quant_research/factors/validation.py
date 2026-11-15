"""因子研究的日期隔离、标签成熟及拟合来源合同。

行索引均为原表的 ``iloc`` 位置，不依赖可能重复的 pandas 索引。
观察日是本地 date-only 键；时点保留时分秒，在声明的时区比较，不向日期取整。
本模块不读取收益值、不选择因子，也不把时间隔离回溯称为独立样本外。
"""

from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DateSplit:
    """预测样本与可评分样本分开；缺未来结局不能删掉测试预测。"""

    train_indices: tuple
    valid_indices: tuple
    test_indices: tuple
    test_score_indices: tuple
    audit: pd.DataFrame
    coverage: dict

    @property
    def validation_indices(self):
        return self.valid_indices


def _time(value, timezone):
    if isinstance(value, (bool, int, float, np.number)):
        return pd.NaT
    try:
        stamp = pd.Timestamp(value)
        if pd.isna(stamp):
            return pd.NaT
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize(timezone)
        else:
            stamp = stamp.tz_convert(timezone)
        return stamp.tz_localize(None)
    except (TypeError, ValueError, OverflowError):
        return pd.NaT


def _required_time(value, name, timezone, *, date_only=False):
    stamp = _time(value, timezone)
    if pd.isna(stamp) or (date_only and stamp != stamp.normalize()):
        detail = "date-only" if date_only else "timestamp"
        raise ValueError(f"{name} requires a valid {detail}")
    return stamp


def _clock(timezone):
    if not isinstance(timezone, str) or not timezone.strip():
        raise ValueError("timezone must be explicit")
    try:
        pd.Timestamp("2000-01-01").tz_localize(timezone)
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError("invalid timezone") from error


def _boolean(value):
    return bool(value) if isinstance(value, (bool, np.bool_)) else None


def _column_names(frame, columns, timezone):
    names = dict(columns or {})
    aliases = [name for name in ("forecast_date", "feature_date", "observation_date")
               if name in frame]
    if "forecast_date" not in names:
        if not aliases:
            raise ValueError("missing forecast_date or feature_date")
        names["forecast_date"] = aliases[0]
    chosen = names["forecast_date"]
    if chosen not in frame:
        raise ValueError("missing forecast date column: " + chosen)
    dates = frame[chosen].map(lambda value: _time(value, timezone))
    for alias in aliases:
        other = frame[alias].map(lambda value: _time(value, timezone))
        same = dates.eq(other) | (dates.isna() & other.isna())
        if not same.all():
            raise ValueError("conflicting forecast_date/feature_date aliases")
    for role in ("decision_at", "available_at", "label_start", "label_end", "matured", "status"):
        names.setdefault(role, role)
        if names[role] not in frame:
            raise ValueError("missing required column: " + names[role])
    if any(pd.notna(value) and value != value.normalize() for value in dates):
        raise ValueError("forecast_date must be date-only in the declared timezone")
    return names, dates


def purged_date_split(frame, *, train_start, valid_start, test_start, test_end,
                      fit_cutoff=None, test_as_of=None, columns=None, feature_columns=None,
                      timezone="Asia/Shanghai"):
    """按观察日期分桶，逐行保留输入合法性与实际标签终点的隔离原因。

    区间为 ``[train_start, valid_start)``、``[valid_start, test_start)`` 及
    ``[test_start, test_end]``。训练标签须严格早于 valid_start；验证标签须严格
    早于 fit_cutoff（默认 test_start），不能以标签起点或全局数据截至日替代。

    decision_at 必须显式给出；available_at 可以等于决策时点，成交标签必须更晚。
    测试预测只依赖合法特征，不因未来标签失败而消失。测试评分额外需要显式
    test_as_of、status=ok、matured=True、合法标签区间且 label_end<test_as_of。
    若提供 feature_status/feature_eligible，分别必须为 ok/真实布尔 True。
    长表默认核对 value 有限性；宽表通过 feature_columns 显式声明特征列。
    缺两个内容状态字段时，覆盖表明确标为内容未验收，不能据时间通过宣称可拟合。
    本函数不构造训练/测试随机行划分，不读取 gross_return 等结果列。
    """
    _clock(timezone)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    bounds = [_required_time(value, name, timezone, date_only=True)
              for name, value in (("train_start", train_start), ("valid_start", valid_start),
                                  ("test_start", test_start), ("test_end", test_end))]
    train_start, valid_start, test_start, test_end = bounds
    if not train_start < valid_start < test_start <= test_end:
        raise ValueError("split boundaries must be strictly ordered")
    cutoff = _required_time(test_start if fit_cutoff is None else fit_cutoff,
                            "fit_cutoff", timezone)
    if cutoff <= valid_start:
        raise ValueError("fit_cutoff must follow validation start")
    as_of = None if test_as_of is None else _required_time(test_as_of, "test_as_of", timezone)
    if as_of is not None and as_of < cutoff:
        raise ValueError("test_as_of cannot precede fit_cutoff")
    names, dates = _column_names(frame, columns, timezone)
    status_column = (columns or {}).get("feature_status", "feature_status")
    eligible_column = (columns or {}).get("feature_eligible", "feature_eligible")
    content_supplied = status_column in frame or eligible_column in frame
    if feature_columns is None:
        value_column = (columns or {}).get("value", "value")
        feature_columns = [value_column] if value_column in frame else []
    if (not isinstance(feature_columns, (list, tuple))
            or any(not isinstance(name, str) or not name for name in feature_columns)
            or len(set(feature_columns)) != len(feature_columns)):
        raise ValueError("feature_columns must explicitly name unique feature columns")
    outcomes = {"gross_return", "net_return", "label_return", "forward_return"}
    if set(feature_columns) & outcomes:
        raise ValueError("outcome columns cannot be declared feature columns")
    if set(feature_columns).difference(frame):
        raise ValueError("missing declared feature columns")
    finite_values = pd.Series(True, index=range(len(frame)))
    for name in feature_columns:
        numeric = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        finite_values &= np.isfinite(numeric)
    values = {role: frame[name].map(lambda value: _time(value, timezone))
              for role, name in names.items()
              if role in {"decision_at", "available_at", "label_start", "label_end"}}
    test_dates = dates.between(test_start, test_end)
    test_decisions = values["decision_at"].loc[test_dates].dropna()
    if not test_decisions.empty and cutoff > test_decisions.min():
        raise ValueError("fit_cutoff cannot follow the first test decision")

    indices = {key: [] for key in ("train", "validation", "test", "test_score")}
    records = []
    for position in range(len(frame)):
        date = dates.iloc[position]
        decision = values["decision_at"].iloc[position]
        available = values["available_at"].iloc[position]
        start = values["label_start"].iloc[position]
        end = values["label_end"].iloc[position]
        status = frame[names["status"]].iloc[position]
        mature = _boolean(frame[names["matured"]].iloc[position])
        reasons = []
        if pd.isna(date):
            bucket = "outside"
            reasons.append("invalid_forecast_date")
        elif train_start <= date < valid_start:
            bucket = "train"
        elif valid_start <= date < test_start:
            bucket = "validation"
        elif test_start <= date <= test_end:
            bucket = "test"
        else:
            bucket = "outside"
            reasons.append("outside_split_range")
        if pd.isna(decision):
            reasons.append("missing_decision_at")
        elif pd.notna(date) and decision < date:
            reasons.append("decision_precedes_forecast_date")
        if pd.isna(available):
            reasons.append("missing_available_at")
        elif pd.notna(decision) and available > decision:
            reasons.append("feature_not_available_at_decision")
        if bucket == "test" and as_of is not None and pd.notna(decision) and decision > as_of:
            reasons.append("decision_after_test_as_of")
        feature_status = frame[status_column].iloc[position] if status_column in frame else None
        feature_eligible = (_boolean(frame[eligible_column].iloc[position])
                            if eligible_column in frame else None)
        if status_column in frame and not (isinstance(feature_status, str) and feature_status == "ok"):
            reasons.append("feature_status_not_ok")
        if eligible_column in frame and feature_eligible is not True:
            reasons.append("feature_not_eligible")
        if not finite_values.iloc[position]:
            reasons.append("nonfinite_feature_value")
        feature_valid = not reasons

        label_reasons = []
        if not isinstance(status, str) or status != "ok":
            label_reasons.append("label_status_" + str(status))
        if mature is not True:
            label_reasons.append("label_maturity_not_confirmed")
        if pd.isna(start):
            label_reasons.append("missing_label_start")
        elif pd.notna(decision) and start <= decision:
            label_reasons.append("label_start_not_after_decision")
        if pd.isna(end):
            label_reasons.append("missing_label_end")
        elif pd.notna(start) and end <= start:
            label_reasons.append("label_end_not_after_start")
        if bucket == "train" and pd.notna(end) and end >= valid_start:
            label_reasons.append("label_crosses_validation_boundary")
        if bucket == "validation" and pd.notna(end) and end >= cutoff:
            label_reasons.append("label_not_mature_at_fit")
        if bucket == "test":
            if as_of is None:
                label_reasons.append("test_as_of_not_specified")
            elif pd.notna(end) and end >= as_of:
                label_reasons.append("label_not_mature_at_test_as_of")
            if (isinstance(status, str) and status == "not_matured") or mature is False:
                label_reasons.append("test_label_not_mature")
        structural_label_valid = not label_reasons
        input_reasons = frame.iloc[position].get("reason_codes", ())
        if not isinstance(input_reasons, (list, tuple)):
            input_reasons = ()
        label_reasons.extend(str(reason) for reason in input_reasons if str(reason))
        # 来源附带的诊断不自行改变标签状态，也不能抵消结构性时间错误。
        prediction = bool(feature_valid and bucket != "outside")
        score = bool(prediction and structural_label_valid)
        if bucket in {"train", "validation"}:
            prediction = score
        if prediction:
            indices[bucket].append(position)
        if bucket == "test" and score:
            indices["test_score"].append(position)
        records.append(dict(row_position=position, input_index=frame.index[position],
            forecast_date=date, decision_at=decision, available_at=available,
            label_start=start, label_end=end, split=bucket,
            feature_status=feature_status, feature_eligible=feature_eligible,
            feature_values_finite=bool(finite_values.iloc[position]) if feature_columns else None,
            prediction_eligible=prediction, score_eligible=score,
            reason_codes=tuple(dict.fromkeys(reasons + label_reasons))))
    audit = pd.DataFrame(records, columns=["row_position", "input_index", "forecast_date",
        "decision_at", "available_at", "label_start", "label_end", "split",
        "feature_status", "feature_eligible", "feature_values_finite",
        "prediction_eligible", "score_eligible", "reason_codes"])
    retained_dates = {key: sorted({dates.iloc[index].date().isoformat() for index in indices[key]})
                      for key in ("train", "validation", "test")}
    coverage = dict(input_rows=len(frame), timezone=timezone,
        raw_rows_by_split={key: int(audit.split.eq(key).sum())
                           for key in ("train", "validation", "test", "outside")},
        retained_rows={key: len(indices[key]) for key in ("train", "validation", "test")},
        retained_dates=retained_dates,
        retained_months={key: len({day[:7] for day in days}) for key, days in retained_dates.items()},
        scored_test_rows=len(indices["test_score"]),
        content_validity_not_supplied=not content_supplied,
        fit_readiness="feature_content_checked" if content_supplied else "timing_only_content_unverified",
        declared_feature_columns=list(feature_columns),
        reasons=dict(Counter(reason for row in records for reason in row["reason_codes"])),
        fit_cutoff=cutoff.isoformat(), test_as_of=None if as_of is None else as_of.isoformat())
    return DateSplit(tuple(indices["train"]), tuple(indices["validation"]),
                     tuple(indices["test"]), tuple(indices["test_score"]), audit, coverage)


def validate_evaluation_contract(contract):
    """验证 time_validation 子合同，不替研究者选择标签、股票池或资金档。"""
    if not isinstance(contract, Mapping):
        raise ValueError("evaluation contract must be a mapping")
    exact = dict(schema_version=1, split_unit="date", split_method="purged_walk_forward",
        refit_frequency="annual", label_maturity="label_end_strictly_before_cutoff",
        feature_availability="available_at_not_after_decision_at",
        selection_scope="past_training_validation_only", random_row_cv=False,
        history_scope="time_isolated_retrospective", fit_metadata_required=True)
    for key, expected in exact.items():
        if key not in contract or type(contract[key]) is not type(expected) or contract[key] != expected:
            raise ValueError("invalid evaluation contract: " + key)
    for key in ("min_train_months", "validation_months", "outer_test_months"):
        if type(contract.get(key)) is not int or contract[key] <= 0:
            raise ValueError("evaluation contract requires positive integer " + key)
    return deepcopy(dict(contract))


def validate_fit_metadata(steps, *, fit_cutoff, allowed_fit_dates,
                          allowed_scopes=("training",), timezone="Asia/Shanghai"):
    """核对填值、符号、聚类等拟合步骤声称使用的样本和信息边界。

    每个数据依赖步骤须记录 name/operation/fit_scope/fit_dates、
    max_input_available_at 和 uses_labels；用标签的步骤另须 max_label_end。
    调用者须从实际划分结果给出 allowed_fit_dates，不允许步骤自行扩大样本。
    元数据校验不能证明提供者未撒谎；仍需源数据/未来扰动及拟合调用测试。
    """
    _clock(timezone)
    cutoff = _required_time(fit_cutoff, "fit_cutoff", timezone)
    permitted = set(allowed_scopes)
    if not permitted or not permitted.issubset({"training", "training_validation"}):
        raise ValueError("invalid allowed fit_scope")
    dates = {_required_time(value, "allowed_fit_dates", timezone, date_only=True)
             for value in allowed_fit_dates}
    if any(date >= cutoff for date in dates):
        raise ValueError("allowed fit dates must precede fit_cutoff")
    rows = [steps] if isinstance(steps, Mapping) else list(steps)
    validated, names = [], set()
    for raw in rows:
        if not isinstance(raw, Mapping):
            raise ValueError("fit metadata step must be a mapping")
        step = deepcopy(dict(raw))
        for key in ("name", "operation", "fit_scope"):
            if not isinstance(step.get(key), str) or not step[key].strip():
                raise ValueError("missing fit metadata " + key)
        if step["name"] in names:
            raise ValueError("duplicate fit metadata step name")
        names.add(step["name"])
        if type(step.get("uses_labels")) is not bool:
            raise ValueError("fit metadata requires boolean uses_labels")
        fit_dates = step.get("fit_dates")
        if not isinstance(fit_dates, (list, tuple)):
            raise ValueError("fit metadata requires explicit fit_dates")
        if step["fit_scope"] == "fixed_prior":
            if (step["uses_labels"] or fit_dates
                    or step.get("max_input_available_at") is not None
                    or step.get("max_label_end") is not None
                    or step.get("selection_basis") not in
                    {"registered-economic-prior", "published-mechanism", "predeclared"}):
                raise ValueError("fixed prior cannot contain fitted history, labels or sample-selected signs")
        else:
            if step["fit_scope"] not in permitted:
                raise ValueError("fit_scope is not allowed for this fitting phase")
            used = {_required_time(value, "fit_dates", timezone, date_only=True) for value in fit_dates}
            if not used or not used.issubset(dates):
                raise ValueError("fit_dates are outside the allowed past sample")
            available = _required_time(step.get("max_input_available_at"),
                                        "max_input_available_at", timezone)
            if available > cutoff:
                raise ValueError("fitted feature input was unavailable at fit_cutoff")
            if step["uses_labels"]:
                label_end = _required_time(step.get("max_label_end"), "max_label_end", timezone)
                if label_end >= cutoff:
                    raise ValueError("fitted label is not strictly mature at fit_cutoff")
            elif step.get("max_label_end") is not None:
                raise ValueError("unsupervised step cannot silently declare fitted labels")
        validated.append(step)
    return validated
