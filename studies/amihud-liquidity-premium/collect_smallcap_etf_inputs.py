"""固定14请求恢复512100原价/份额量/行动候选；未审原件前不作投资输入。"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quant_research.paths import data_path


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SOURCE = load("smallcap_public_etf_source", ROOT / "studies/personal-active-quant/h2_data.py")
BENCH = load("smallcap_public_etf_acceptance", ROOT / "studies/factor-research/build_benchmark_inputs.py")
SYMBOL, LISTED, END, COMMON = "SH512100", "2016-11-04", "2026-10-23", "2017-01-03"
LISTING_SOURCE = "https://www.sse.com.cn/disclosure/announcement/listing/c/c_20161103_4198624.shtml"


def request_plan():
    rows = [dict(id="sina-raw", kind="sina-raw",
        url="https://finance.sina.com.cn/realstock/company/sh512100/hisdata_klc2/klc_kl.js")]
    for year in range(2016, 2027):
        start = LISTED if year == 2016 else str(year)+"-01-01"
        finish = END if year == 2026 else str(year)+"-12-31"
        rows.append(dict(id="tencent-"+str(year), kind="tencent-raw", start=start, end=finish,
            url="https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh512100,day,"+start+","+finish+",640,"))
    rows += [dict(id="actions-eastmoney", kind="action-census", url="https://fundf10.eastmoney.com/fhsp_512100.html"),
             dict(id="actions-sina", kind="action-census", url="https://finance.sina.com.cn/realstock/company/sh512100/hfq.js")]
    return rows


def fetch_one(cache, request, *, execute=False, transport=SOURCE.http_get):
    if request not in request_plan():
        raise ValueError("public URL is outside the fixed request scope")
    key = hashlib.sha256(request["url"].encode()).hexdigest()
    cache = Path(cache)
    if not execute and not ((cache/(key+".bin")).is_file() and (cache/(key+".meta.json")).is_file()):
        raise ValueError("uncached public source requires explicit --execute")
    return SOURCE.cached_get(cache, request["url"], transport=transport)


def check_actions(first, second):
    first = dict(first, candidate_events=[row for row in first["candidate_events"]
        if row.get("action_type") != "cash_dividend" or row["action_date"] <= END])
    second = dict(second, cash_events=[row for row in second["cash_events"] if row["action_date"] <= END],
        share_change_candidates=[row for row in second["share_change_candidates"] if row["first_adjusted_trade_date"] <= END])
    cross = SOURCE.crosscheck_actions(SYMBOL, first, second)
    cross["secondary_share_change_candidates"] = [row for row in first["candidate_events"]
        if row.get("action_type") == "share-change-candidate"]
    if not cross["cash_crosscheck_match"]:
        raise ValueError("cash action census conflict; no empty or zero-filled substitute")
    if len(cross["events"])+len(cross["share_change_candidates"]) > 30:
        raise ValueError("action census exceeds the predeclared official-original scope")
    return cross


def collect(output, *, execute=False):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    bodies, fetched = {}, []
    for request in request_plan():
        body = fetch_one(output/"raw", request, execute=execute)
        bodies[request["id"]] = body
        row = dict(id=request["id"], url=request["url"], bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
        fetched.append(row)
        print(json.dumps(dict(public_request=request["id"], bytes=len(body), computed_returns=False)), flush=True)
    decoder = (ROOT/"data/quant-research/experiments/personal-active-quant/inputs/h2/primary-documents/sina-hk-js-decode.js").read_text()
    primary = SOURCE.decode_sina_history(bodies["sina-raw"], SYMBOL, decoder)
    primary = primary[primary.trade_date.between(LISTED, END)].copy()
    secondary = []
    for request in request_plan():
        if request["kind"] == "tencent-raw":
            frame = SOURCE.parse_tencent(bodies[request["id"]], SYMBOL, "raw")
            frame = frame[frame.trade_date.between(request["start"], request["end"])]
            if frame.empty:
                raise ValueError("requested unadjusted annual quote interval is empty: "+request["id"])
            secondary.append(frame)
    calendar = pd.DatetimeIndex(pd.to_datetime((data_path("qlib/cn_data")/"calendars/day.txt").read_text().splitlines()))
    evaluation = calendar[(calendar >= LISTED) & (calendar <= END)]
    bars, price_audit = BENCH.accept_prices(primary, pd.concat(secondary, ignore_index=True), evaluation, SYMBOL,
        allow_unresolved=False, require_amount=True)
    actions = check_actions(SOURCE.parse_action_candidates(bodies["actions-eastmoney"], SYMBOL),
                            SOURCE.parse_sina_actions(bodies["actions-sina"], SYMBOL))
    prior = bars[bars.trade_date < COMMON].tail(20)
    warm_ready = (len(prior) == 20 and prior[["open", "close", "volume"]].notna().all().all()
                  and prior.volume.median() > 0)
    if not warm_ready:
        raise ValueError("fixed 2017-01-03 common start lacks legal 20-observation warmup; do not move date")
    bars.to_parquet(output/"raw-price-candidates.parquet", index=False)
    (output/"action-census.json").write_text(json.dumps(actions, ensure_ascii=False, indent=2)+"\n")
    result = dict(status="raw-prices-crosschecked-official-actions-pending", computed_returns=False,
        investment_input_ready=False, symbol=SYMBOL, official_listing_date=LISTED, listing_source=LISTING_SOURCE,
        first_common_session=COMMON, fixed_common_start_warmup_passed=True, request_count=len(fetched),
        requests=fetched, price_audit=price_audit, cash_candidates=len(actions["events"]),
        share_change_candidates=len(actions["share_change_candidates"]), official_original_limit=30,
        raw_price_candidates_sha256=hashlib.sha256((output/"raw-price-candidates.parquet").read_bytes()).hexdigest(),
        action_census_sha256=hashlib.sha256((output/"action-census.json").read_bytes()).hexdigest(),
        note="行情与行动候选不认证无其他行动；须补齐官方经济条款、登记、除息、支付及折算可用日。")
    (output/"summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({key:result[key] for key in ("status","computed_returns","request_count","cash_candidates","share_change_candidates")}))
    return result


def apply_known_suspensions(bars, review):
    result = bars.copy(deep=True)
    for suspension in review["official_suspensions"]:
        if suspension.get("full_session") is not True:
            raise ValueError("only official full-session halts support zero turnover")
        hit = result.trade_date.eq(pd.Timestamp(suspension["date"]))
        if hit.sum() != 1 or result.loc[hit,["open","high","low","close"]].notna().any().any():
            raise ValueError("official halt conflicts with an actual quote")
        for field in ("volume", "amount"):
            value = result.loc[hit,field].iloc[0]
            if pd.notna(value) and value != 0:
                raise ValueError("official halt conflicts with actual turnover")
            result.loc[hit,field] = 0.
        result.loc[hit,"quote_status"] = "official-full-session-trading-halt"
        result.loc[hit,"volume_source"] = "official-suspension/"+suspension["source_document_id"]
    return result


def accept_review(output, review_path):
    output, review_path = Path(output), Path(review_path)
    summary = json.loads((output/"summary.json").read_text())
    for file, field in (("raw-price-candidates.parquet","raw_price_candidates_sha256"),
                        ("action-census.json","action_census_sha256")):
        if hashlib.sha256((output/file).read_bytes()).hexdigest() != summary[field]:
            raise ValueError("crosschecked candidate artifact changed: "+file)
    review = json.loads(review_path.read_text())
    if (review["symbol"] != SYMBOL or review["listing"]["listing_date"] != LISTED
            or len(review["documents"]) > 30 or review["computed_strategy_returns"] is not False):
        raise ValueError("official review differs from the registered single ETF scope")
    docs = {row["id"]:row for row in review["documents"]}
    for document in docs.values():
        file = document["file"]
        if Path(file).name != file or not document["url"].startswith(("https://www.sse.com.cn/", "https://static.cninfo.com.cn/", "https://www.nffund.com/")):
            raise ValueError("official review source is outside the approved domains")
        body = (output/"originals"/file).read_bytes()
        if not body.startswith(b"%PDF") or hashlib.sha256(body).hexdigest() != document["sha256"]:
            raise ValueError("official original fingerprint changed")
    census = json.loads((output/"action-census.json").read_text())
    cash = {row["action_date"]:row for row in census["events"]}
    if set(cash) != {row["ex_date"] for row in review["cash_events"]}:
        raise ValueError("official cash terms do not cover the full identified census")
    rows = []
    for event in review["cash_events"]:
        if (abs(cash[event["ex_date"]]["cash_per_share"]-event["cash_per_share"]) > 1e-6
                or pd.Timestamp(docs[event["source_document_id"]]["published_on"]) > pd.Timestamp(event["record_date"])):
            raise ValueError("cash terms or knowledge date differs")
        rows.append(dict(symbol=SYMBOL,**event,action_type="cash_dividend",unit_rounding_policy=None))
    shares = census["share_change_candidates"]
    if len(shares) != len(review["share_events"]):
        raise ValueError("official share terms do not cover the full identified census")
    for event, candidate in zip(review["share_events"],shares):
        if (event["first_new_unit_trade_date"] != candidate["first_adjusted_trade_date"]
                or abs(event["share_multiplier"]-candidate["share_multiplier"]) > 1e-12
                or pd.Timestamp(docs[event["source_document_id"]]["published_on"]) >= pd.Timestamp(event["ex_date"])
                or event["unit_rounding_policy"] not in {"floor","ceil"}):
            raise ValueError("share terms or prior-knowledge boundary differs")
        rows.append(dict(symbol=SYMBOL,**event,action_type="split",pay_date=None))
    official_by_day = {row["official_conversion_date"]:row for row in review["share_events"]}
    for candidate in census["secondary_share_change_candidates"]:
        row = candidate["provider_row"]
        if set(("拆分折算日","拆分折算比例")).difference(row):
            raise ValueError("secondary share census has an unreviewed layout")
        day = str(pd.Timestamp(row["拆分折算日"]).date())
        if day not in official_by_day:
            raise ValueError("secondary share census has an uncovered action date")
        ratio = float(str(row["拆分折算比例"]).split(":")[-1])
        if abs(ratio-official_by_day[day]["share_multiplier"]) > .000050000001:
            raise ValueError("secondary rounded share ratio conflicts with the official exact ratio")
    actions = pd.DataFrame(rows).sort_values("ex_date").reset_index(drop=True)
    for column in ("ex_date","record_date","pay_date","share_available_date","official_conversion_date","first_new_unit_trade_date"):
        if column in actions:
            actions[column] = pd.to_datetime(actions[column],errors="coerce")
    bars = apply_known_suspensions(pd.read_parquet(output/"raw-price-candidates.parquet"),review)
    model = load("smallcap_execution_proxy", ROOT/"studies/personal-active-quant/h2_research.py")
    # 状态只由实际报价之间的已知行动调整；官方停牌无价行不污染下一报价参考。
    quoted = bars[bars.open.notna() & bars.close.notna()].copy()
    execution = model.conservative_execution_bars(quoted,actions)
    bars = bars.merge(execution[["symbol","trade_date","buy_blocked","sell_blocked"]],
        on=["symbol","trade_date"],how="left",validate="one_to_one")
    bars[["buy_blocked","sell_blocked"]] = bars[["buy_blocked","sell_blocked"]].fillna(True).astype(bool)
    bars["paused"] = bars.open.isna()
    artifacts = {}
    for name, frame in (("bars",bars),("actions",actions),("calendar",bars[["trade_date"]])):
        file = output/(name+".parquet"); frame.to_parquet(file,index=False)
        artifacts[name] = dict(path=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),rows=len(frame))
    summary.update(status="accepted-official-terms-and-known-halt",confirmation_ready=True,
        investment_input_ready=True,source_review=review_path.name,
        source_review_sha256=hashlib.sha256(review_path.read_bytes()).hexdigest(),artifacts=artifacts,
        official_originals_verified=len(docs),known_zero_turnover_sessions=len(review["official_suspensions"]),
        periods=dict(listed=LISTED,common_start=COMMON,end=END),
        share_unit_policy="legal conversion date; exact ratio known beforehand; ceil physical units; no future resumption mark",
        computed_returns=False,note="输入验收不授权运行投资矩阵；历史覆盖B，已识别条款A，日开盘拒单仅C级执行代理。")
    (output/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(dict(status=summary["status"],official_originals=len(docs),computed_returns=False)))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"data/quant-research/experiments/amihud-satellite/512100-inputs")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    try:
        accept_review(args.output,args.review) if args.review else collect(args.output, execute=args.execute)
    except (ValueError, OSError, KeyError, TypeError) as error:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output/"failure.json").write_text(json.dumps(dict(status="input-blocked", reason=str(error),
            computed_returns=False, investment_equity_published=False), ensure_ascii=False, indent=2)+"\n")
        raise
