"""非稀释股份转赠接入；不调用验证器作为数量真值。"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def module():
    spec = importlib.util.spec_from_file_location("non_dilutive_account_tests", Path(__file__).resolve().parents[1] / "account.py")
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result); return result


def setup():
    dates = pd.bdate_range("2024-01-02", periods=28)
    bars = pd.DataFrame(dict(symbol="SH600000", trade_date=dates, open=10., close=10., volume=1_000_000.,
        buy_blocked=False, sell_blocked=False))
    event = dict(event_id="synthetic-compensation", kind="non-dilutive-compensation-transfer", symbol="SH600000",
        record_date=str(dates[20].date()), definitive_terms_publication_date=str(dates[22].date()),
        credit_date=str(dates[24].date()), share_available_date=str(dates[25].date()),
        quantity_numerator=1, quantity_denominator=3,
        eligibility_role="ordinary-market-holder-not-excluded-compensation-obligor",
        recognition_policy="credit-date-only-no-prior-nav-receivable",
        settlement_basis="announced-schedule-not-proven-individual-settlement",
        quantity_rounding="floor", income_tax_reserve_rate="0.20",
        income_tax_reserve_basis="credited-shares-times-credit-date-predecision-market-mark",
        market_price_scale=1, share_unit_scale=1, recipient_transfer_fee_cny=0,
        source_ref="https://example.com/documented-synthetic-only")
    plans = [dict(execution_date=dates[20], observation_date=dates[19], weights={"SH600000": .5}),
        dict(execution_date=dates[21], observation_date=dates[20], weights={})]
    return dates, bars, event, plans


def run(m, bars, dates, plans, **kwargs):
    return m.run_account(bars, dates, plans, initial_cash=20_000., asset_type="stock",
        commission=0., min_commission=0., slippage=0., max_adv=1., **kwargs)


def test_none_retains_every_existing_table_and_metric_without_extra_empty_tables():
    m=module();dates,bars,_,plans=setup();a=run(m,bars,dates,plans);b=run(m,bars,dates,plans,share_credit_events=None)
    assert set(a)==set(b)=={"equity","orders","trades","cash","holdings","actions","plans","receivables","lifecycle","metrics"}
    for key in a:
        if isinstance(a[key],pd.DataFrame):pd.testing.assert_frame_equal(a[key],b[key],check_exact=True)
        else:assert a[key]==b[key]


@pytest.mark.parametrize("rounding,quantity", [("floor",333),("ceil",334)])
def test_record_close_including_t1_buyer_survives_sale_and_credit_is_locked(rounding,quantity):
    m=module();dates,bars,event,plans=setup();event["quantity_rounding"]=rounding
    old=run(m,bars,dates,plans);out=run(m,bars,dates,plans,share_credit_events=[event]);credit=out["share_credits"].iloc[0]
    assert credit.eligible_shares==1000 and credit.credited_shares==quantity
    assert out["holdings"].query("trade_date == @dates[20]").available_shares.iloc[0]==0
    assert credit.shares_before==0 and credit.shares_after==quantity
    holding=out["holdings"].set_index("trade_date")
    assert holding.loc[dates[24],"available_shares"]==0
    assert holding.loc[dates[25],"available_shares"]==quantity
    assert credit.valuation_price==10. and credit.tax_base_cny==quantity*10.
    assert credit.tax_reserve_cny==quantity*2.
    assert credit.last_price_after==10. and pd.isna(credit.last_price_before)
    assert not out["cash"].amount.gt(0).where(out["cash"].event.str.contains("share_credit",na=False),False).any()
    for name in ("equity","cash","holdings","trades"):
        a=old[name];b=out[name]
        pd.testing.assert_frame_equal(a[a.trade_date.lt(dates[24])|a.trade_date.isna()].reset_index(drop=True),
            b[b.trade_date.lt(dates[24])|b.trade_date.isna()].reset_index(drop=True),check_exact=True)


def test_no_current_close_lookahead_and_existing_position_mark_is_not_scaled():
    m=module();dates,bars,event,plans=setup();plans=plans[:1]
    bars.loc[bars.trade_date.eq(dates[24]),["open","close"]]=[12.,100.]
    out=run(m,bars,dates,plans,share_credit_events=[event]);credit=out["share_credits"].iloc[0]
    assert credit.valuation_price==12. and credit.valuation_price_source=="raw-open"
    assert credit.tax_reserve_cny==333*12*.2
    assert credit.last_price_before==credit.last_price_after==10.
    assert credit.average_cost_before*credit.shares_before==pytest.approx(credit.average_cost_after*credit.shares_after)
    assert credit.available_shares_before==credit.available_shares_after==1000


def test_missing_open_uses_only_earlier_observed_close_for_new_position():
    m=module();dates,bars,event,plans=setup();bars.loc[bars.trade_date.eq(dates[24]),"open"]=np.nan
    bars.loc[bars.trade_date.eq(dates[24]),"close"]=1000.
    out=run(m,bars,dates,plans,share_credit_events=[event]);credit=out["share_credits"].iloc[0]
    assert credit.valuation_price==10. and credit.valuation_price_source=="prior-observed-close"
    assert credit.tax_reserve_cny==666.


def test_eligible_holder_with_no_usable_mark_fails_without_zero_filling():
    m=module();dates,bars,event,plans=setup();bars.loc[bars.trade_date.lt(dates[24]),"close"]=np.nan
    bars.loc[bars.trade_date.eq(dates[24]),"open"]=np.nan
    with pytest.raises(m.ShareCreditInputError,match="mark"):
        run(m,bars,dates,plans,share_credit_events=[event])


def test_record_zero_does_not_credit_later_buyer_or_require_valuation():
    m=module();dates,bars,event,plans=setup();plans=[dict(execution_date=dates[23],observation_date=dates[22],weights={"SH600000":.5})]
    bars.loc[bars.trade_date.eq(dates[24]),"open"]=np.nan
    out=run(m,bars,dates,plans,share_credit_events=[event]);credit=out["share_credits"].iloc[0]
    assert credit.status=="no-entitlement" and credit.eligible_shares==credit.credited_shares==0
    assert credit.shares_before==credit.shares_after==1000
    assert pd.isna(credit.valuation_price)


def test_gift_cannot_sell_until_next_session_but_old_shares_remain_available():
    m=module();dates,bars,event,plans=setup();event["income_tax_reserve_rate"]="0"
    plans=plans[:1]+[dict(execution_date=dates[24],observation_date=dates[23],weights={})]
    out=run(m,bars,dates,plans,share_credit_events=[event]);trades=out["trades"]
    assert trades.query("trade_date == @dates[24] and side == 'sell'").filled_shares.sum()==1000
    assert trades.query("trade_date == @dates[25] and side == 'sell'").filled_shares.sum()==333
