from __future__ import annotations
from dataclasses import dataclass
from logging import config
from typing import List, Optional
import numpy as np 
import pandas as pd 
import yfinance as yf 

@dataclass
class ModelConfig:
    sleeve_weight: float = 0.25 
    rebalance_freq: str = "QE"

    ma_window: int = 200
    trend_buffer: float = 0.02

    mom_lookback_days: int = 252 #entire trading year
    skip_recent_days: int = 21 #skip looking at recent month

    vol_window_days: int = 126 #use last 6 months to estimate voltaility + correlation
    corr_window_days: int = 126

    max_weight_per_etf: float = 0.25 
    max_weight_per_bucket: float = 0.35

    pair_corr_threshold: float = 0.8

    sleeve_vol_target: float = 0.12 
    sleeve_scale_min: float = 0.70#can reduce sleeve upto 30%
    sleeve_scale_max: float = 0.90 ##can reduce at least 10%

def download_prices(tickers: List[str], start: str = "2016-01-01"):
    data = yf.download(
        tickers=tickers,
        start=start,
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )

    # Build (date x ticker) close matrix
    if isinstance(data.columns, pd.MultiIndex):
        closes = {}
        for t in tickers:
            if (t, "Close") in data.columns:
                closes[t] = data[(t, "Close")]
        prices = pd.DataFrame(closes)
    else:
        prices = data["Close"].to_frame(tickers[0])

    prices = prices.dropna(how="all").ffill()
    return prices

def returns_from_prices(prices: pd.DataFrame):
    return prices.pct_change().dropna(how = "all") #drops the row ONLY IF all values are NaN


def trend_eligible(prices, config):
    ma = prices.rolling(config.ma_window).mean()
    return prices > (ma*(1+config.trend_buffer))

    #checks price > moving average * buffer 
    
def twelve_month_momentum(prices, config):
    lookback = config.mom_lookback_days
    skip = config.skip_recent_days
    if len(prices) < (lookback + skip):
        return pd.Series(index = prices.columns, dtype = float) #return empty series with correct index
    

    p0 = prices.iloc[-(lookback + skip)] #price 252 days ago
    p1 = prices.iloc[-(skip + 1)] #price 22 days ago
    
    return (p1 / p0) -1.0 

def relative_momentum(prices, benchmark_str, config):
    momentum = twelve_month_momentum(prices, config)
    benchmark = momentum.get(benchmark_str, np.nan)
    return momentum - benchmark


def z_score(x: pd.Series):
    x = x.replace([np.inf, -np.inf], np.nan).dropna()
    mean = x.mean()
    std = x.std(ddof=0)

    if pd.isna(std) or std == 0:
        return x*0 #erase signal
    return (x - mean) / std

def total_return(prices, lookback_days):
    if len(prices) < lookback_days + 1:
        return pd.Series(index = prices.columns, dtype = float)
    start = prices.iloc[-(lookback_days + 1)]
    end = prices.iloc[-1]
    return (end / start) - 1.0

def structural_relative_strength_3y(prices, global_benchmark, years =3):
    lookback = int(years * 252)
    tr = total_return(prices, lookback)
    bench_tr = tr.get(global_benchmark, np.nan)
    return tr-bench_tr

def turning_signal_vs_spy(prices, spy_ticker = "SPY"):
    if spy_ticker not in prices.columns:
        return pd.Series(index = prices.columns, data = 0.0, dtype = float)
    rel = prices.div(prices[spy_ticker], axis = 0)
    rel_5y = total_return(rel, int(252*5))
    rel_12m = total_return(rel, int(252*1))

    return ((rel_5y < 0)& (rel_12m > 0)).astype(float) #turning positive after 5 years of underperformance vs SPY is a strong signal of mean reversion and potential opportunity 

def composite_etf_score(prices, eligible_last, benchmark_12m, global_benchmark_3y, spy_ticker, config, w_mom12 = 1.0, w_struct3y = 0.5, w_turning = 0.25):
    mom12 = relative_momentum(prices, benchmark_12m, config)
    struct3y = structural_relative_strength_3y(prices, global_benchmark_3y, years = 3)
    turning = turning_signal_vs_spy(prices, spy_ticker)

    score = (w_mom12 * z_score(mom12) + w_struct3y * z_score(struct3y) + w_turning * z_score(turning))
    score = score.copy()
    for i in score.index:
        if not bool(eligible_last.get(i, False)):
            score.loc[i] = -np.inf #if not eligible, set score to -inf to ensure it is not picked
    return score 

def bucket_weights_from_scores(usable_buckets, bucket_overlay_scores, temp =1.0, floor = 0.05):
    #temp is how much we trust it, 0.1 is put most money and 2.0 is unsure
    #floor is safety net ensurring we invset in everything
    overlay = bucket_overlay_scores  #dict we pass in with bucket and scores
    s = pd.Series({i: float(overlay.get(i,0.0)) for i in usable_buckets}, dtype = float)

    x = s/max(temp, 1e-9) #smaller temp is more aggressive tilts
    ex = np.exp(x-x.max()) #softmax function to convert scores to weights. Max is subtracted for numerical stability
    w = ex/ex.sum() #tunrs even negative scores into positive weights

    if floor > 0 and len(w)>0:
        w = w * (1 - floor * len(w)) + floor
        w = w / w.sum() #enusres no bucket is small

    return w




def annualised_vol(returns, window):
    r = returns.tail(window) #last 126 days
    return r.std(ddof=0) * np.sqrt(252) ##ddof is sample std. 

def pick_top_by_bucket(score, eligible_last, bucket_map, top_k): #eligible last is from func above that retuns df of eligible true or false for MA
    #bucket map is dict for categories of tickers, top_k is no assets to pick per bucket 
    df = pd.DataFrame({
        "ticker": score.index,
        "score": score.values,
        "eligible": [bool(eligible_last.get(t, False)) for t in score.index],
        "bucket": [bucket_map.get(t, "unassigned") for t in score.index],

    })

    df = df[(df["eligible"]) & (df["score"] > 0)].dropna(subset=["score"])
 #only keep eligible and non NaN momentum
    picks = {}
    for bucket, g in df.groupby("bucket"):
        if bucket == "core":
            continue
        g2 = g.sort_values("score", ascending=False)
        picks[bucket] = g2["ticker"].head(top_k).tolist()
    return picks

def inverse_vol_weights(tickers, rets: pd.DataFrame, config):
    if not tickers:
        return pd.Series(dtype = float)
    vols = annualised_vol(rets[tickers].dropna(), config.vol_window_days).replace(0.0, np.nan)
    inv = 1.0/vols 
    w = inv/inv.sum()
    return w.fillna(0.0)

def apply_caps(w, bucket_map, config): #func to cap individual ETF weights + cap total bucket exposure
    w = w.copy()
    w = w.clip(upper = config.max_weight_per_etf) #cap individual ETF weights

    buckets = pd.Series({t: bucket_map.get(t, "unassigned") for t in w.index})
    for b in buckets.unique():
        idx = buckets[buckets == b].index
        bw = w.loc[idx].sum()
        if bw > config.max_weight_per_bucket and bw > 0:
            w.loc[idx] *= (config.max_weight_per_bucket / bw) #scaling done here to ensure bucket = max weight
    s = w.sum()
    if s > 0:
        w /= s
    return w
    #the above ensures the sum is now 1

def correlation_trim(w, rets, config):
    w = w.copy()
    if len(w) <= 1:
        return w
    window = rets[w.index].dropna().tail(config.corr_window_days)
    if len(window) < 30:
        return w 
    
    corr = window.corr()
    tickers = list(w.index)

    for i in range(len(tickers)):
        for j in range(i+1, len(tickers)):
            a, b = tickers[i], tickers[j]
            c = corr.loc[a,b]
            if pd.notna(c) and c > config.pair_corr_threshold:
                if w[a] <= w[b]:
                    w[a] *= 0.80
                else:
                    w[b] *= 0.80
    s = w.sum() #renormalise process below 
    if s>0:
        w/= s
    return w 

def sleeve_vol_target(w_sleeve, rets, config):
    if w_sleeve.sum()== 0:
        return w_sleeve,0.0
    window = rets[w_sleeve.index].dropna().tail(config.vol_window_days)
    if len(window) < 30:
        return w_sleeve, 1.0 
    
    sleeve_ret = (window * w_sleeve).sum(axis = 1)
    vol = sleeve_ret.std(ddof=0) * np.sqrt(252)
    if pd.isna(vol) or vol <= 0:
        return w_sleeve, 1.0 
    
    if vol <= config.sleeve_vol_target:
        return w_sleeve, 1.0
    
    overshoot = min(vol / config.sleeve_vol_target, 2.0)  # cap for stability
    scale = config.sleeve_scale_max - (overshoot - 1.0) * (config.sleeve_scale_max - config.sleeve_scale_min)
    scale = float(np.clip(scale, config.sleeve_scale_min, config.sleeve_scale_max))
    return w_sleeve, scale




def build_latest_portfolio(prices, rets, bucket_map, core_ticker, benchmark_ticker, config, top_k_per_bucket, bucket_overlay_scores, bucket_temp = 1.0, bucket_floor = 0.05, global_benchmark_3y: Optional[str] = None , spy_ticker = "SPY"):
    
        elig = trend_eligible(prices, config)
        
        eligible_last = elig.iloc[-1]
        gb3y = global_benchmark_3y or benchmark_ticker

        score = composite_etf_score(
    prices=prices,
    eligible_last=eligible_last,
    benchmark_12m=benchmark_ticker,
    global_benchmark_3y=gb3y,
    spy_ticker=spy_ticker,
    config=config,
)

        picks = pick_top_by_bucket(score, eligible_last, bucket_map, top_k_per_bucket)

        usable_buckets = {b: ts for b, ts in picks.items() if len(ts) > 0 and b not in ("unassigned", "core")}
        if not usable_buckets:
            return {
            "portfolio_weights": pd.Series({core_ticker: 1.0}),
            "sleeve_weights": pd.Series(dtype=float),
            "picks": picks,
            "sleeve_scale": 0.0,
        }

        bucket_w = bucket_weights_from_scores(
    usable_buckets=list(usable_buckets.keys()),
    bucket_overlay_scores=bucket_overlay_scores or {},
    temp=bucket_temp,
    floor=bucket_floor,
)

        w_sleeve = pd.Series(dtype=float)

        for b, tickers in usable_buckets.items():
            wb = inverse_vol_weights(tickers, rets, config) * bucket_w[b]
            w_sleeve = pd.concat([w_sleeve, wb])
            
        w_sleeve = apply_caps(w_sleeve, bucket_map, config)
        w_sleeve = correlation_trim(w_sleeve, rets, config)

      
        
        w_sleeve, scale = sleeve_vol_target(w_sleeve, rets, config)

        sleeve_alloc = config.sleeve_weight * scale
        core_alloc = 1.0 - sleeve_alloc

        w_port = pd.Series({core_ticker: core_alloc})
        w_port = pd.concat([w_port, w_sleeve * sleeve_alloc]).groupby(level=0).sum()
        w_port = w_port / w_port.sum()

        return {
        "portfolio_weights": w_port,
        "sleeve_weights": w_sleeve,
        "picks": picks,
        "sleeve_scale": scale,
    }

    

def max_drawdown(equity_curve):
    peak = equity_curve.cummax()
    dd = equity_curve / peak - 1.0
    return float(dd.min())

def turnover(prev_w, new_w):
    prev_w, new_w = prev_w.align(new_w, fill_value = 0.0)
    return float(0.5 * np.abs(new_w - prev_w).sum())

