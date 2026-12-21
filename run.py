"""Run every experiment in the README. Writes results.json and the figures.

SPY and VIX closes are downloaded from Yahoo Finance on the first run and cached in data/.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hedging import hedged_short_call, simulate_paths
from options import binomial_call, call_price, implied_vol, monte_carlo_call, vega
from plotstyle import AXIS, BLUE, ORANGE, save, title

HERE = Path(__file__).parent
START, END = "1993-01-29", "2026-12-19"             # SPY's first day; END is exclusive
SEED = 42
S0, K, T, R, SIGMA = 100.0, 100.0, 0.25, 0.04, 0.20 # the option used in the simulations
MONTH = 21                                          # trading days
SPY_COST = 0.0001                                   # 1 basis point of value traded


def load_data():
    path = HERE / "data" / "spy_vix.csv"
    if not path.exists():
        import yfinance as yf
        close = yf.download(["SPY", "^VIX", "^IRX"], start=START, end=END, auto_adjust=True, progress=False)["Close"]
        close = close.rename(columns={"^VIX": "VIX", "^IRX": "TBILL"}).ffill().dropna()
        path.parent.mkdir(exist_ok=True)
        close.to_csv(path)
    return pd.read_csv(path, index_col=0, parse_dates=True)


def pricing_check(rng):
    """The same option priced three ways."""
    exact = call_price(S0, K, T, R, SIGMA)
    steps = [10, 100, 1000]
    mc = {n: monte_carlo_call(S0, K, T, R, SIGMA, n, rng) for n in (10_000, 1_000_000)}
    return {
        "black_scholes": exact,
        "tree": {n: binomial_call(S0, K, T, R, SIGMA, n) for n in steps},
        "monte_carlo": {n: {"price": p, "std_error": se} for n, (p, se) in mc.items()},
    }


def hedge_frequency(rng, n_paths=20_000, cost=0.0005):
    """How much risk is left, and what it costs, as the hedge is adjusted more often."""
    fine = simulate_paths(S0, 0.08, SIGMA, T, 504, n_paths, rng)
    v = vega(S0, K, T, R, SIGMA)
    rows = []
    for n in (4, 9, 21, 63, 126, 252, 504):
        paths = fine[:, :: 504 // n]
        free = hedged_short_call(paths, K, T, R, SIGMA)
        paid = hedged_short_call(paths, K, T, R, SIGMA, cost)
        rows.append({"hedges": n, "std": free.std(ddof=1), "rule_of_thumb": np.sqrt(np.pi / 4) * v * SIGMA / np.sqrt(n),
                     "mean_cost": (free - paid).mean()})
    unhedged = call_price(S0, K, T, R, SIGMA) * np.exp(R * T) - np.maximum(fine[:, -1] - K, 0)
    return {"rows": rows, "unhedged_std": unhedged.std(ddof=1), "cost_bp": cost * 1e4}


def volatility_gap(rng, n_paths=5_000):
    """Sell at 20% volatility while the stock actually moves at something else."""
    v = vega(S0, K, T, R, SIGMA)
    rows = []
    for realized in (0.10, 0.15, 0.20, 0.25, 0.30):
        pnl = hedged_short_call(simulate_paths(S0, 0.08, realized, T, 63, n_paths, rng), K, T, R, SIGMA)
        rows.append({"realized": realized, "mean_pnl": pnl.mean(), "std_pnl": pnl.std(ddof=1),
                     "vega_estimate": v * (SIGMA - realized)})
    return rows


def spy_trades(data, haircut=0.0, cost=SPY_COST):
    """Every 21 trading days sell a one-month at-the-money SPY call at the VIX (less `haircut`), hedge daily."""
    spy, year = data["SPY"].to_numpy(), MONTH / 252
    start = np.arange(0, len(spy) - MONTH, MONTH)
    paths = spy[start[:, None] + np.arange(MONTH + 1)]
    paths = 100 * paths / paths[:, :1]              # every trade starts at 100, so P&L is % of the stock price
    implied = data["VIX"].to_numpy()[start] / 100 - haircut
    rate = data["TBILL"].to_numpy()[start] / 100
    return pd.DataFrame({
        "start": data.index[start], "end": data.index[start + MONTH], "implied": implied,
        "realized": np.sqrt(252 * np.mean(np.diff(np.log(paths), axis=1) ** 2, axis=1)),
        "pnl": hedged_short_call(paths, 100, year, rate, implied, cost),
        "vega": vega(100, 100, year, rate, implied),
    })


def summarize(trades):
    pnl = trades["pnl"]
    worst = trades.loc[pnl.idxmin()]
    return {
        "trades": len(pnl), "first": str(trades["start"].iloc[0].date()), "last": str(trades["end"].iloc[-1].date()),
        "mean_implied": trades["implied"].mean(), "mean_realized": trades["realized"].mean(),
        "share_implied_above_realized": (trades["implied"] > trades["realized"]).mean(),
        "mean_pnl": pnl.mean(), "std_pnl": pnl.std(ddof=1), "t_stat": pnl.mean() / pnl.std(ddof=1) * np.sqrt(len(pnl)),
        "win_rate": (pnl > 0).mean(), "median_pnl": pnl.median(), "skew": pnl.skew(),
        "annual_sharpe": pnl.mean() / pnl.std(ddof=1) * np.sqrt(12),
        "worst_pnl": worst["pnl"], "worst_start": str(worst["start"].date()), "worst_end": str(worst["end"].date()),
        "worst_implied": worst["implied"], "worst_realized": worst["realized"],
        "worst_in_average_months": -worst["pnl"] / pnl.mean(),
        "correlation_with_vol_gap": np.corrcoef(pnl, trades["vega"] * (trades["implied"] - trades["realized"]))[0, 1],
    }


def price_sensitivity(data):
    """The same trades with the option sold 0 to 4 volatility points below the VIX."""
    rows = []
    for points in (0, 1, 2, 3, 4):
        s = summarize(spy_trades(data, haircut=points / 100))
        rows.append({"points_below_vix": points, **{k: s[k] for k in ("mean_pnl", "t_stat", "win_rate", "worst_pnl")}})
    return rows


def quoted_vol_vs_vix(data, day="2026-11-13"):
    """One day's check of the VIX against what one-month at-the-money SPY options really cost."""
    q = pd.read_csv(HERE / f"spy_quotes_{day}.csv")
    q["mid"] = (q["bid"] + q["ask"]) / 2
    calls, puts = (q[q["type"] == t].set_index("strike")["mid"] for t in ("C", "P"))
    days = (pd.Timestamp(q["expiry"].iloc[0]) - pd.Timestamp(day)).days
    year, r = days / 365, data.loc[day, "TBILL"] / 100
    K = (calls - puts).abs().idxmin()               # the strike nearest the forward
    S = calls[K] - puts[K] + K * np.exp(-r * year)  # put-call parity gives the dividend-adjusted spot
    return {"day": day, "days": days, "strike": K, "implied_vol": implied_vol(calls[K], S, K, year, r),
            "vix": data.loc[day, "VIX"] / 100}


# --- figures -----------------------------------------------------------------

def fig_frequency(freq):
    fig, ax = plt.subplots()
    n = [r["hedges"] for r in freq["rows"]]
    ax.plot(n, [r["rule_of_thumb"] for r in freq["rows"]], color=ORANGE, label=r"Theory: $\sqrt{\pi/4}\;\mathrm{vega}\;\sigma/\sqrt{n}$")
    ax.plot(n, [r["std"] for r in freq["rows"]], "o", color=BLUE, ms=7, label="Simulated")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(n, [str(x) for x in n]); ax.minorticks_off()
    ax.set_yticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
    ax.set_xlabel("Number of hedges over three months (log scale)")
    ax.set_ylabel("Std of P&L, $ per option (log scale)")
    ax.legend(loc="upper right")
    title(ax, "Hedging four times as often halves the risk", "Short three-month at-the-money call on a $100 stock, volatility 20%")
    save(fig, "hedge-frequency")


def fig_gap(rows):
    fig, ax = plt.subplots()
    x = np.array([r["realized"] for r in rows]) * 100
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.plot(x, [r["vega_estimate"] for r in rows], color=ORANGE, label="vega × (implied − realized)")
    ax.errorbar(x, [r["mean_pnl"] for r in rows], yerr=[r["std_pnl"] for r in rows], fmt="o", color=BLUE, ms=7,
                elinewidth=1.4, label="Simulated mean, ± one standard deviation")
    ax.set_xticks(x); ax.set_xlabel("Volatility the stock actually had, %"); ax.set_ylabel("P&L, $ per option")
    ax.legend(loc="upper right")
    title(ax, "The seller earns the gap between implied and realized volatility",
          "Three-month call sold at 20% implied volatility and hedged daily")
    save(fig, "volatility-gap")


def fig_scatter(trades):
    fig, ax = plt.subplots()
    x, y = (trades["implied"] - trades["realized"]) * 100, trades["pnl"]
    slope = trades["vega"].median() / 100
    line = np.array([x.min(), x.max()])
    ax.axhline(0, color=AXIS, lw=0.8); ax.axvline(0, color=AXIS, lw=0.8)
    ax.scatter(x, y, s=16, color=BLUE, alpha=0.55, linewidth=0, label="One month")
    ax.plot(line, slope * line, color=ORANGE, label="vega × (implied − realized)")
    w = y.idxmin()
    ax.annotate(f"{trades['start'][w]:%b} to {trades['end'][w]:%b %Y}", (x[w], y[w]), xytext=(6, -12),
                textcoords="offset points", fontsize=9)
    ax.set_xlabel("VIX at the start − volatility realized over the month, points")
    ax.set_ylabel("P&L, % of stock price"); ax.legend(loc="lower right")
    title(ax, "Small gains most months, large losses in crashes", f"{len(x)} one-month SPY calls sold at the VIX and hedged daily")
    save(fig, "spy-scatter")


def fig_price(rows, gap):
    fig, ax = plt.subplots()
    x = np.array([r["points_below_vix"] for r in rows]); y = np.array([r["mean_pnl"] for r in rows])
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.errorbar(x, y, yerr=[2 * r["mean_pnl"] / r["t_stat"] for r in rows], fmt="o-", color=BLUE, ms=7, elinewidth=1.4,
                label="Mean monthly P&L, ± 2 standard errors")
    ax.axvline(gap, color=ORANGE, label="Gap between the VIX and SPY's at-the-money volatility, 13 Nov 2026")
    ax.set_xticks(x); ax.set_ylim(top=0.62); ax.set_xlabel("Price at which the call is sold, volatility points below the VIX")
    ax.set_ylabel("P&L, % of stock price"); ax.legend(loc="upper right")
    title(ax, "At a realistic price the profit is gone", "The same 406 trades, with the option sold for less than the VIX implies")
    save(fig, "price-sensitivity")


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    data = load_data()
    trades = spy_trades(data)
    results = {
        "pricing": pricing_check(rng), "frequency": hedge_frequency(rng), "gap": volatility_gap(rng),
        "spy": summarize(trades), "spy_no_costs_mean_pnl": spy_trades(data, cost=0.0)["pnl"].mean(),
        "price_sensitivity": price_sensitivity(data), "quoted_vol": quoted_vol_vs_vix(data),
    }
    worst = trades.nsmallest(5, "pnl")
    far = trades.loc[(trades["implied"] - trades["realized"]).idxmin()]
    results["spy"]["largest_vol_gap"] = {"start": str(far["start"].date()), "pnl": far["pnl"], "implied": far["implied"], "realized": far["realized"]}
    results["spy"]["five_worst"] = [{"start": str(r.start.date()), "pnl": r.pnl, "implied": r.implied, "realized": r.realized}
                                    for r in worst.itertuples()]
    fig_frequency(results["frequency"]); fig_gap(results["gap"]); fig_scatter(trades)
    gap = results["quoted_vol"]["vix"] - results["quoted_vol"]["implied_vol"]
    fig_price(results["price_sensitivity"], 100 * gap)
    (HERE / "results.json").write_text(json.dumps(results, indent=1, default=float))
    print(json.dumps(results, indent=1, default=float))
