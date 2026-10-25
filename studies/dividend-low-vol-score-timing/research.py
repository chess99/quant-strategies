"""固定红利低波评分研究：因果信号、原始价账户与时间序列统计。"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr


def score(close, lookback=120, intercept=4.68, slope=.50):
    return (intercept+slope*100*(close/close.rolling(lookback,min_periods=lookback).mean()-1)).clip(0,10)


def schedule(scores, rule, low=3., high=7.):
    out=pd.Series(np.nan,index=scores.index,dtype=float);valid=scores.dropna()
    if valid.empty:return out
    if rule=='buy_hold':out.loc[valid.index[0]]=1.;return out
    if rule in ('static_50','static_75'):
        w=.5 if rule=='static_50' else .75;out.loc[valid.index[0]]=w
        for _,group in valid.groupby(valid.index.to_period('M')):out.loc[group.index[-1]]=w
        return out
    if rule=='secondary_weekly_linear':
        out.loc[valid.index[0]]=.5+.5*(1-valid.iloc[0]/10)
        for _,group in valid.groupby(valid.index.to_period('W-FRI')):out.loc[group.index[-1]]=.5+.5*(1-group.iloc[-1]/10)
        return out
    current=None
    for day,s in valid.items():
        if rule=='primary_hysteresis':
            desired=1. if s<=low else .5 if s>=high else current if current is not None else .5
        elif rule=='momentum_control':desired=1. if s>=4.68 else .5
        else:raise ValueError(rule)
        if current is None or desired!=current:out.loc[day]=desired;current=desired
    return out


def simulate(frame, signals, *, actions=None, initial_cash=1e6, cash_rate=.02, commission=.0003,
             minimum_commission=5., slippage_bps=5., lot=100, participation=.01, fill_delay=1, enforce_limits=True):
    """现金分红于除息日计应收、付款日收盘入现金；次日才可再投资。"""
    if fill_delay<1:raise ValueError('至少滞后一交易日执行')
    f=frame.copy().sort_index();sig=signals.reindex(f.index);cash=float(initial_cash);shares=0.;receivables=[]
    target=None;pending=False;last_signal=None;equity=[];trades=[];events=[];blocks=[];slip=slippage_bps/1e4
    action_map={}
    if actions is not None:
        for a in actions.to_dict('records'):action_map.setdefault(pd.Timestamp(a['ex_date']),[]).append(a)
    prev_date=None;prev_close=None
    for i,(day,row) in enumerate(f.iterrows()):
        commission_today=slippage_today=traded=0.
        if prev_date is not None:cash*=(1+cash_rate)**((day-prev_date).days/365.25)
        split=float(row.get('split_multiplier',1.))
        if split!=1:
            shares*=split;events.append({'date':day,'kind':'split','multiplier':split,'shares_after':shares})
        for a in action_map.get(day,[]):
            amount=shares*float(a['cash_per_share']);receivables.append({'amount':amount,'pay_date':pd.Timestamp(a['pay_date'])})
            events.append({'date':day,'kind':'dividend_entitlement','amount':amount})
        if i>=fill_delay and pd.notna(sig.iloc[i-fill_delay]):
            target=float(sig.iloc[i-fill_delay]);last_signal=f.index[i-fill_delay];pending=True
        op=float(row.open);cl=float(row.close);recv=sum(x['amount'] for x in receivables)
        ref=prev_close/split if prev_close is not None else None
        can_trade=np.isfinite(op) and op>0 and float(row.volume)>0
        locked_up=enforce_limits and ref is not None and row.high==row.low and op>=ref*1.099
        locked_down=enforce_limits and ref is not None and row.high==row.low and op<=ref*.901
        if target is not None and pending and can_trade:
            nav_open=cash+recv+shares*op;wanted=math.floor((target*nav_open/op)/lot)*lot;delta=wanted-shares
            if delta>0 and locked_up or delta<0 and locked_down:
                blocks.append({'date':day,'reason':'locked_limit','target':target})
            else:
                cap=math.floor(float(row.get('adv20',0))*participation/lot)*lot if participation else abs(delta)
                qty=math.floor(min(abs(delta),cap)/lot)*lot
                side=1 if delta>0 else -1
                if side<0:qty=min(qty,shares)
                price=op*(1+side*slip)
                if side>0:
                    qty=min(qty,math.floor(max(0,(cash-minimum_commission)/(price*(1+commission)))/lot)*lot)
                if qty>0:
                    value=qty*price;fee=max(minimum_commission,value*commission)
                    cash-=side*value+fee;shares+=side*qty;commission_today+=fee;slippage_today+=qty*op*slip;traded+=qty*op
                    trades.append({'date':day,'signal_date':last_signal,'side':'buy' if side>0 else 'sell','quantity':qty,'raw_open':op,'fill_price':price,'commission':fee,'slippage_cost':qty*op*slip,'target':target,'notional':qty*op})
                # 只对未完成的大额目标继续排队，避免维持50%底仓时每日无意义小额再平衡。
                residual=abs(wanted-shares)
                affordable=cash>=op*(1+slip)*lot+minimum_commission if wanted>shares else True
                pending=residual>=lot and affordable
        elif target is not None and pending and not can_trade:
            blocks.append({'date':day,'reason':'halt_or_missing_open','target':target})
        # 付款时点只有日级信息，保守设为付款交易日收盘入现金。
        paid=sum(x['amount'] for x in receivables if x['pay_date']<=day)
        if paid:
            cash+=paid;receivables=[x for x in receivables if x['pay_date']>day];pending=True
            events.append({'date':day,'kind':'dividend_payment','amount':paid})
        recv=sum(x['amount'] for x in receivables);nav=cash+recv+shares*cl
        if cash < -1e-6 or shares<0:raise AssertionError('账户产生未授权借款或负持仓')
        equity.append({'date':day,'nav':nav,'cash':cash,'receivable':recv,'shares':shares,'equity_value':shares*cl,'weight':shares*cl/nav,'target_weight':target,'commission':commission_today,'slippage_cost':slippage_today,'traded_value':traded})
        prev_date=day;prev_close=cl
    e=pd.DataFrame(equity).set_index('date');e['return']=e.nav.pct_change().fillna(e.nav.iloc[0]/initial_cash-1)
    e['cash_return']=[0.]+[(1+cash_rate)**((e.index[i]-e.index[i-1]).days/365.25)-1 for i in range(1,len(e))]
    return {'equity':e,'trades':pd.DataFrame(trades,columns=['date','signal_date','side','quantity','raw_open','fill_price','commission','slippage_cost','target','notional']),'events':pd.DataFrame(events),'blocks':pd.DataFrame(blocks)}


def metrics(e):
    ret=e['return'];cash=e.get('cash_return',pd.Series(0.,index=e.index));excess=ret-cash
    nav=(1+ret).cumprod();peak=np.maximum.accumulate(np.r_[1.,nav.values])[1:];dd=nav/peak-1
    underwater=0;longest=0
    for value in dd:
        underwater=underwater+1 if value< -1e-10 else 0;longest=max(longest,underwater)
    years=max((e.index[-1]-e.index[0]).days/365.25,1/252)
    vol=ret.std(ddof=1)*np.sqrt(252);sh=excess.mean()/excess.std(ddof=1)*np.sqrt(252) if excess.std(ddof=1)>1e-12 else 0.
    return {'start':str(e.index[0].date()),'end':str(e.index[-1].date()),'sessions':len(e),'cumulative_return':float(nav.iloc[-1]-1),'cagr':float(nav.iloc[-1]**(1/years)-1),'max_drawdown':float(dd.min()),'volatility':float(vol),'sharpe_excess_cash':float(sh),'turnover_annual_one_way':float((e.traded_value/e.nav).sum()/years),'longest_underwater_sessions':int(longest),'mean_equity_weight':float(e.weight.mean()),'fees':float(e.commission.sum()),'slippage':float(e.slippage_cost.sum())}


def forward_labels(frame,horizon):
    days=pd.Series(frame.index,index=frame.index)
    return pd.DataFrame({'target':frame['close'].shift(-horizon)/frame['open'].shift(-1)-1,'label_end':days.shift(-horizon),'label_start':days.shift(-1)})


def holm(values):
    p=np.array(values,dtype=float);order=np.argsort(p);ranked=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]);out=np.empty(len(p));out[order]=np.minimum(ranked,1);return out.tolist()


def paired_bootstrap(a,b,rf,*,reps=2000,block=63,seed=20261024):
    a=np.asarray(a)-np.asarray(rf);b=np.asarray(b)-np.asarray(rf);n=len(a);rng=np.random.default_rng(seed)
    if n<2:return {}
    offsets=np.arange(block);starts=rng.integers(0,n,size=(reps,int(np.ceil(n/block))));idx=((starts[:,:,None]+offsets)%n).reshape(reps,-1)[:,:n]
    aa=a[idx];bb=b[idx];mean=(aa-bb).mean(axis=1)*252
    def sharpe(x):return np.divide(x.mean(axis=1),x.std(axis=1,ddof=1),out=np.zeros(len(x)),where=x.std(axis=1,ddof=1)>1e-12)*np.sqrt(252)
    ds=sharpe(aa)-sharpe(bb)
    return {'n':n,'reps':reps,'block':block,'active_mean_annual':float((a-b).mean()*252),'active_mean_annual_ci':np.quantile(mean,[.025,.975]).tolist(),'sharpe_difference_ci':np.quantile(ds,[.025,.975]).tolist()}


def alpha_beta(e,b):
    data=pd.concat([(e['return']-e.cash_return).rename('y'),(b['return']-b.cash_return).rename('x')],axis=1).dropna()
    fit=sm.OLS(data.y,sm.add_constant(data.x)).fit(cov_type='HAC',cov_kwds={'maxlags':5})
    return {'alpha_annual_arithmetic':float(fit.params['const']*252),'alpha_hac_p':float(fit.pvalues['const']),'alpha_hac_ci_annual':(fit.conf_int().loc['const']*252).tolist(),'beta':float(fit.params['x'])}


def factor_tests(frame,scores,horizons=(1,5,20,60,120),cash_rate=.02):
    outputs=[];forecasts=[]
    for h in horizons:
        labels=forward_labels(frame,h);d=labels.join((-scores).rename('factor')).dropna()
        gaps=(d.label_end-d.label_start).dt.days+5.5/24;d['target']-=(1+cash_rate)**(gaps/365.25)-1
        fit=sm.OLS(d.target,sm.add_constant(d.factor)).fit(cov_type='HAC',cov_kwds={'maxlags':h-1})
        non=d.iloc[::h];out={'horizon':h,'n':len(d),'spearman':float(spearmanr(d.factor,d.target).statistic),'slope':float(fit.params.factor),'hac_p':float(fit.pvalues.factor),'nonoverlap_n':len(non),'nonoverlap_spearman':float(spearmanr(non.factor,non.target).statistic)}
        phases=[float(spearmanr(d.iloc[k::h].factor,d.iloc[k::h].target).statistic) for k in range(h) if len(d.iloc[k::h])>=8]
        out['nonoverlap_phase_positive_fraction']=float(np.mean(np.array(phases)>0)) if phases else None
        # 每年年初仅以当时已经完整兑现的标签训练，年内不再更新系数。
        prediction=[]
        for year in sorted(d.index.year.unique()):
            cutoff=pd.Timestamp(f'{year}-01-01');train=d[(d.index<cutoff)&(d.label_end<cutoff)]
            test=d[d.index.year==year]
            if len(train)<252*3 or test.empty:continue
            reg=sm.OLS(train.target,sm.add_constant(train.factor)).fit()
            pred=reg.predict(sm.add_constant(test.factor,has_constant='add'));bench=float(train.target.mean())
            for day,predicted,actual in zip(test.index,pred,test.target):prediction.append({'date':day,'horizon':h,'predicted':predicted,'actual':actual,'historical_mean':bench,'train_last_label_end':train.label_end.max()})
        if prediction:
            p=pd.DataFrame(prediction);out['chronological_forecast_n']=len(p);out['forecast_oos_r2']=float(1-((p.actual-p.predicted)**2).sum()/((p.actual-p.historical_mean)**2).sum());forecasts.extend(prediction)
        outputs.append(out)
    adj=holm([x['hac_p'] for x in outputs])
    for r,p in zip(outputs,adj):r['holm_p']=p
    return pd.DataFrame(outputs),pd.DataFrame(forecasts)
