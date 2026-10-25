"""以可验证会计恒等式和时间契约约束本次研究。"""
from pathlib import Path
import importlib.util
import sys
import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import research as r

def frame(n=8,price=10):
 dates=pd.bdate_range('2020-01-01',periods=n)
 return pd.DataFrame({'open':price,'close':price,'high':price,'low':price,'volume':1e8,'adv20':1e8},index=dates)

def test_score_uses_exactly_current_and_previous_119_closes():
 x=pd.Series(np.ones(121)*100);s=r.score(x)
 assert s.iloc[:119].isna().all();assert s.iloc[119]==pytest.approx(4.68)
 x.iloc[-1]=110;s=r.score(x);assert s.iloc[-1]==pytest.approx(4.68+.5*100*(110/x.iloc[-120:].mean()-1))

def test_hysteresis_keeps_state_between_thresholds():
 x=pd.Series([4.,2.,5.,8.,6.,2.],index=pd.bdate_range('2020-01-01',periods=6))
 out=r.schedule(x,'primary_hysteresis')
 assert out.iloc[[0,1,3,5]].tolist()==[.5,1.,.5,1.]
 assert out.iloc[[2,4]].isna().all()

def test_no_signal_can_trade_at_same_days_open():
 f=frame();sig=pd.Series(np.nan,index=f.index);sig.iloc[1]=1
 a=r.simulate(f,sig,cash_rate=0,commission=0,minimum_commission=0,slippage_bps=0,lot=1)
 assert a['equity'].iloc[1].shares==0
 t=a['trades'].iloc[0];assert t.date==f.index[2];assert t.signal_date==f.index[1]

def test_future_price_changes_leave_past_holdings_and_cash_unchanged():
 f=frame();sig=pd.Series(np.nan,index=f.index);sig.iloc[0]=.5
 a=r.simulate(f,sig,cash_rate=0);g=f.copy();g.loc[g.index[-2]:,['open','close','high','low']]=99
 b=r.simulate(g,sig,cash_rate=0)
 pd.testing.assert_frame_equal(a['equity'].iloc[:-2],b['equity'].iloc[:-2])

def test_cash_dividend_is_not_double_counted_and_waits_for_payment():
 f=frame(6);f.loc[f.index[2]:,['open','close','high','low']]=9
 sig=pd.Series(np.nan,index=f.index);sig.iloc[0]=1
 actions=pd.DataFrame([{'ex_date':f.index[2],'pay_date':f.index[3],'cash_per_share':1.}])
 a=r.simulate(f,sig,actions=actions,initial_cash=10000,cash_rate=0,commission=0,minimum_commission=0,slippage_bps=0,lot=1)
 e=a['equity'];assert np.allclose(e.nav,10000)
 assert e.iloc[2].receivable==1000 and e.iloc[2].cash==0
 assert e.iloc[3].cash==1000 and e.iloc[3].receivable==0
 assert e.iloc[4].shares==1111

def test_minimum_commission_lots_and_cash_never_create_leverage():
 f=frame();sig=pd.Series(np.nan,index=f.index);sig.iloc[0]=1
 a=r.simulate(f,sig,initial_cash=10000,cash_rate=0,minimum_commission=5,slippage_bps=5,lot=100)
 assert (a['equity'].cash>=-1e-8).all()
 assert (a['trades'].quantity%100==0).all()
 assert (a['trades'].commission>=5).all()
 assert a['equity'].nav.iloc[-1]<10000

def test_liquidity_cap_is_from_prior_known_adv_and_pending_orders_continue():
 f=frame();f['adv20']=1000.;f.loc[f.index[2],'volume']=1e9
 sig=pd.Series(np.nan,index=f.index);sig.iloc[0]=1
 a=r.simulate(f,sig,initial_cash=10000,cash_rate=0,commission=0,minimum_commission=0,slippage_bps=0,lot=1,participation=.01)
 assert a['trades'].quantity.max()<=10
 assert len(a['trades'])>1

def test_halt_and_locked_limit_cannot_fill():
 f=frame();f.loc[f.index[1],'volume']=0;f.loc[f.index[2],['open','close','high','low']]=11
 sig=pd.Series(np.nan,index=f.index);sig.iloc[0]=1
 a=r.simulate(f,sig,cash_rate=0,commission=0,minimum_commission=0,slippage_bps=0)
 assert not set(a['trades'].date).intersection(set(f.index[1:3]))

def test_constant_market_and_zero_costs_are_a_self_financing_identity():
 f=frame();sig=pd.Series([.5,1,.5,1,.5,1,np.nan,np.nan],index=f.index)
 a=r.simulate(f,sig,initial_cash=10000,cash_rate=0,commission=0,minimum_commission=0,slippage_bps=0,lot=1)
 assert np.allclose(a['equity'].nav,10000)

def test_forward_labels_and_training_cutoff_are_causal():
 f=frame(20);f['close']=np.arange(20)+10.;f['open']=np.arange(20)+9.
 y=r.forward_labels(f,5)
 assert y['target'].iloc[0]==pytest.approx(15/10-1)
 assert y['label_end'].iloc[0]==f.index[5]

def test_bootstrap_is_paired_and_deterministic():
 x=np.array([.01,-.01,.002,.003]*100)
 a=r.paired_bootstrap(x,x,np.zeros(len(x)),reps=100,block=20,seed=7)
 b=r.paired_bootstrap(x,x,np.zeros(len(x)),reps=100,block=20,seed=7)
 assert a==b;assert a['active_mean_annual_ci']==pytest.approx([0,0]);assert a['sharpe_difference_ci']==pytest.approx([0,0])

def test_holm_correction_preserves_order_and_controls_family():
 assert r.holm([.01,.04,.03])==pytest.approx([.03,.06,.06])


def test_split_is_share_conversion_not_a_fifty_percent_loss():
 f=frame(5);f.loc[f.index[2]:,['open','close','high','low']]=5.;f['split_multiplier']=1.;f.loc[f.index[2],'split_multiplier']=2.
 sig=pd.Series(np.nan,index=f.index);sig.iloc[0]=1
 a=r.simulate(f,sig,initial_cash=10000,cash_rate=0,commission=0,minimum_commission=0,slippage_bps=0,lot=100)
 assert np.allclose(a['equity'].nav,10000)
 assert a['equity'].iloc[2].shares==2000

def test_forward_label_cash_period_starts_at_entry_not_signal():
 f=frame(10);labels=r.forward_labels(f,5)
 assert labels.label_start.iloc[0]==f.index[1]
 assert labels.label_end.iloc[0]==f.index[5]
