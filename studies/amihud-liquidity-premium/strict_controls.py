"""Amihud固定控制：分层随机与规模/成交额匹配，复用冻结每日计划和严格账户。"""

import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STRICT = sys.modules.get("amihud_cases_strict_replay")
if STRICT is None:
    spec = importlib.util.spec_from_file_location("amihud_control_strict_replay", HERE / "strict_replay.py")
    STRICT = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = STRICT
    spec.loader.exec_module(STRICT)


def registered_cases():
    return [dict(id="control-" + layer.lower() + "__seed-" + str(seed), layer=layer, seed=seed)
            for layer in "USTFM" for seed in (range(10, 15) if layer == "M" else range(3))]


def control_pools(frame, model):
    required = {"code", "eligible", "tradable", "cap_lag", "amihud", "turn_cv", "amount_med20", "close"}
    if required.difference(frame) or frame.code.duplicated().any():
        raise ValueError("control cross is incomplete or duplicated")
    cap, ami, cv = (model.finite(frame[field]) for field in ("cap_lag", "amihud", "turn_cv"))
    legal = frame.eligible.fillna(False).astype(bool) & cap.gt(0)
    # 原A分母：eligible且cap>0；不因后面的共同可观测合同重算市值分位。
    size_pct = cap.loc[legal].rank(pct=True, method="average").reindex(frame.index)
    common = (legal & frame.tradable.fillna(False).astype(bool) & ami.notna() & cv.notna()
        & model.finite(frame.amount_med20).gt(0) & model.finite(frame.close).gt(0))
    u = frame.loc[common].copy()
    s = frame.loc[common & size_pct.between(.1, .4)].copy()
    # CV与AMI分位同在S计算，不能先CV筛选后重新计算AMI。
    cv_keep = model.finite(s.turn_cv).rank(pct=True, method="average") <= .6
    ami_keep = model.finite(s.amihud).rank(pct=True, method="average").between(.5, .9)
    return dict(U=u, S=s, T=s.loc[cv_keep].copy(), F=s.loc[cv_keep & ami_keep].copy())


def hashed_codes(codes, seed, observation):
    day = pd.Timestamp(observation).date().isoformat()
    return sorted(codes, key=lambda code: (hashlib.sha256(
        (str(seed) + "|" + day + "|" + str(code)).encode()).hexdigest(), str(code)))


class ControlRanking:
    def __init__(self, layer, seed, model, observation):
        if not any(case["layer"] == layer and case["seed"] == seed for case in registered_cases()):
            raise ValueError("unregistered control layer or seed")
        self.layer, self.seed, self.model, self.observation = layer, seed, model, observation
        self.original_ranking = model.rank_amihud
        self.details = []

    def __call__(self, frame):
        pools = control_pools(frame, self.model)
        observation = pd.Timestamp(self.observation())
        selected = pools["S" if self.layer == "M" else self.layer]
        diag = dict(base=len(pools["S"]), premium=len(pools["F"]), kept=len(selected))
        detail = dict(observation_date=observation, layer=self.layer, seed=self.seed,
            u=len(pools["U"]), s=len(pools["S"]), t=len(pools["T"]), f=len(pools["F"]))
        if len(selected) < self.model.MIN_CROSS:
            ranking = []
        elif self.layer != "M":
            ranking = hashed_codes(selected.code.tolist(), self.seed, observation)
        else:
            original = self.original_ranking(frame)[0]
            anchors = original[:self.model.N_HOLDINGS]
            ranking, matches = [], []
            if len(anchors) == self.model.N_HOLDINGS:
                # 两坐标同在当日S母池计算，未知值未补零。
                coords = selected.set_index("code")[["cap_lag", "amount_med20"]].rank(
                    pct=True, method="average")
                available = set(coords.index).difference(anchors)
                for anchor in anchors:
                    if anchor not in coords.index or not np.isfinite(coords.loc[anchor]).all():
                        raise ValueError("matching anchor has unknown size or amount coordinate")
                    candidates = coords.loc[sorted(available)].copy()
                    candidates["distance"] = np.sqrt(((candidates - coords.loc[anchor]) ** 2).mean(axis=1))
                    candidates["code"] = candidates.index
                    candidates.index.name = None
                    nearest = candidates.sort_values(["distance", "code"], kind="mergesort").head(20)
                    if len(nearest) != 20:
                        raise ValueError("matching requires twenty remaining candidates per anchor")
                    chosen = hashed_codes(nearest.index.tolist(), self.seed, observation)[0]
                    ranking.append(chosen); available.remove(chosen)
                    matches.append(dict(anchor=anchor, selected=chosen,
                        distance=float(nearest.loc[chosen, "distance"]), nearest_twenty=nearest.index.tolist()))
                ranking += hashed_codes(sorted(available), self.seed, observation)
            detail.update(anchor_names="|".join(anchors), matches=matches)
        detail["ranking_first_ten"] = "|".join(ranking[:self.model.N_HOLDINGS])
        self.details.append(detail)
        return ranking, diag


class ControlPolicy(STRICT.FrozenAmihudPolicy):
    def __init__(self, market, *, layer, seed, **kwargs):
        if kwargs.get("variant", "baseline") != "baseline":
            raise ValueError("controls only use the frozen baseline daily policy")
        super().__init__(market, **kwargs)
        self.ranker = ControlRanking(layer, seed, self.model, lambda: self.context.previous_date)
        self.model.rank_amihud = self.ranker

    @property
    def ranking_diagnostics(self):
        # 详细匹配名单为可复查JSON，不把结构体塞入CSV单元格。
        return [{key: value for key, value in row.items() if key != "matches"} for row in self.ranker.details]
