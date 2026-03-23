import numpy as np
import pandas as pd 
from model import (
    ModelConfig,
    download_prices,
    returns_from_prices,
    build_latest_portfolio,
    turnover,
    max_drawdown,
)

CORE = "SWDA.L"
BENCH = CORE 

WATCHLIST = [
    # Core
    CORE,

    # Emerging Markets
    "EMIM.L",
    "IEMG",
    "VFEM.L",
    "EMVL.L",
    "SPEM",

    # Commodities
    "SILJ",
    "COPX",
    "URNM",

    # Developed / Japan / Small Cap
    "WSML.L",
    "VMID.L",
    "EWJV",
    "EWJ",

    # Defensive
    "VHYL.L",
    "IUKD.L",
    "GLDV.L",
    "EUHD.L",
    "BNDX",

    # Growth
    "QQQ"
    "SPY"
]

BUCKET_OVERAY_SCORES = {
    "em": 2,
    "commodities": 0,
    "dev_tilt": -1,
    "defensive": 1,
    "growth": 0,
}
BUCKET = {
    CORE: "core",

    # EM
    "EMIM.L": "em",
    "IEMG": "em",
    "VFEM.L": "em",
    "EMVL.L": "em",
    "SPEM": "em",

    # Commodities
    "SILJ": "commodities",
    "COPX": "commodities",
    "URNM": "commodities",

    # Developed Tilt
    "WSML.L": "dev_tilt",
    "VMID.L": "dev_tilt",
    "EWJV": "dev_tilt",
    "EWJ": "dev_tilt",

    # Defensive
    "VHYL.L": "defensive",
    "IUKD.L": "defensive",
    "GLDV.L": "defensive",
    "EUHD.L": "defensive",
    "BNDX": "defensive",

    # Growth
    "QQQ": "growth",
}


config = ModelConfig(
    sleeve_weight=0.50,
    sleeve_vol_target=0.14,   
    trend_buffer=0.01,
)

prices = download_prices(list(dict.fromkeys(WATCHLIST)), start="2016-01-01")
print("Downloaded tickers:", prices.columns.tolist())

rets = returns_from_prices(prices)

rebal_dates = pd.date_range(start=prices.index[0], end=prices.index[-1], freq=config.rebalance_freq)
rebal_dates = [d for d in rebal_dates if d in prices.index]

weights_by_date = {}
turnovers = []
prev_w = None

for d in rebal_dates:
    px = prices.loc[:d] #historical prices up to date d for trend and momentum calculations
    rt = rets.loc[:d] #historical returns up to date d for correlation and vol calculations
    out = build_latest_portfolio(
    prices=px,
    rets=rt,
    bucket_map=BUCKET,
    core_ticker=CORE,
    benchmark_ticker=BENCH,
    config=config,
    top_k_per_bucket=1,

    bucket_overlay_scores=BUCKET_OVERAY_SCORES,  # <-- new
    bucket_temp=1.0,                       # <-- new (lower = more aggressive)
    bucket_floor=0.05,                     # <-- new (min per bucket)

    global_benchmark_3y=CORE,              # <-- new (or add "VT"/"ACWI" to WATCHLIST and use that)
    spy_ticker="SPY",                      # <-- new
)
    
    w = out["portfolio_weights"]
    weights_by_date[d] = w
    if prev_w is not None:
        turnovers.append(turnover(prev_w, w))
    prev_w = w

weights_df = pd.DataFrame(weights_by_date).T.sort_index()
weights_df = weights_df.reindex(rets.index, method="ffill").fillna(0.0)
port_ret = (weights_df * rets[weights_df.columns]).sum(axis=1)
equity = (1 + port_ret).cumprod()

core_ret = rets[CORE].reindex(port_ret.index).fillna(0.0)
core_eq = (1 + core_ret).cumprod()

def ann_vol(r): return float(r.std(ddof=0) * np.sqrt(252))
def cagr(eq):
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    return float(eq.iloc[-1] ** (1/years) - 1) if years > 0 else np.nan
def sharpe(r):
    v = ann_vol(r)
    return float((r.mean() * 252) / v) if v > 0 else np.nan

summary = pd.DataFrame({
    "CAGR": [cagr(equity), cagr(core_eq)],
    "AnnVol": [ann_vol(port_ret), ann_vol(core_ret)],
    "Sharpe": [sharpe(port_ret), sharpe(core_ret)],
    "MaxDD": [max_drawdown(equity), max_drawdown(core_eq)],
    "AvgMonthlyTurnover": [float(np.mean(turnovers)) if turnovers else 0.0, 0.0],
}, index=["Model (Core+Sleeve)", "Core Only"])

pd.set_option("display.max_columns", None)
print(summary.round(4))

print("\nLatest recommended weights:")

import matplotlib.pyplot as plt

# ---------- Helpers ----------
def drawdown_series(eq: pd.Series) -> pd.Series:
    peak = eq.cummax()
    return (eq / peak) - 1.0

def rolling_sharpe(r: pd.Series, window: int = 252) -> pd.Series:
    # annualised rolling sharpe (no risk-free)
    mu = r.rolling(window).mean() * 252
    vol = r.rolling(window).std(ddof=0) * np.sqrt(252)
    return mu / vol

# ---------- Build comparable series ----------
model_eq = equity
core_eq = core_eq

model_dd = drawdown_series(model_eq)
core_dd = drawdown_series(core_eq)

model_rsh = rolling_sharpe(port_ret, 252)
core_rsh = rolling_sharpe(core_ret, 252)

# Sleeve allocation over time (1 - core weight)
core_w_series = weights_df[CORE] if CORE in weights_df.columns else pd.Series(index=weights_df.index, data=1.0)
sleeve_alloc_series = 1.0 - core_w_series

# Turnover over time (at rebalance dates)
turnover_series = pd.Series(index=rebal_dates[1:], data=turnovers) if len(rebal_dates) > 1 else pd.Series(dtype=float)

# ---------- Plot 1: Equity curves ----------
plt.figure()
plt.plot(model_eq.index, model_eq.values, label="Model (Core+Sleeve)")
plt.plot(core_eq.index, core_eq.values, label="Core Only")
plt.title("Equity Curve")
plt.legend()
plt.tight_layout()
plt.show()

# ---------- Plot 2: Drawdowns ----------
plt.figure()
plt.plot(model_dd.index, model_dd.values, label="Model (Core+Sleeve)")
plt.plot(core_dd.index, core_dd.values, label="Core Only")
plt.title("Drawdown")
plt.legend()
plt.tight_layout()
plt.show()

# ---------- Plot 3: Rolling 12M Sharpe ----------
plt.figure()
plt.plot(model_rsh.index, model_rsh.values, label="Model (12M rolling Sharpe)")
plt.plot(core_rsh.index, core_rsh.values, label="Core (12M rolling Sharpe)")
plt.title("Rolling 12M Sharpe (annualised)")
plt.legend()
plt.tight_layout()
plt.show()

# ---------- Plot 4: Sleeve allocation over time ----------
plt.figure()
plt.plot(sleeve_alloc_series.index, sleeve_alloc_series.values)
plt.title("Sleeve Allocation Over Time (1 - Core Weight)")
plt.tight_layout()
plt.show()

# ---------- Plot 5: Turnover at rebalance dates ----------
if not turnover_series.empty:
    plt.figure()
    plt.plot(turnover_series.index, turnover_series.values)
    plt.title("Turnover at Rebalance Dates")
    plt.tight_layout()
    plt.show()

print(weights_df.iloc[-1].sort_values(ascending=False).round(4))
