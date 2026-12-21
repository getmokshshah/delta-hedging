"""Sell one call, hedge it with delta shares, and keep the books until expiry."""
import numpy as np

from options import call_delta, call_price


def simulate_paths(S0, mu, sigma, T, steps, n_paths, rng):
    """Geometric Brownian motion. Returns an array of shape (n_paths, steps + 1)."""
    dt = T / steps
    z = rng.standard_normal((n_paths, steps))
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_path = np.cumsum(log_returns, axis=1)
    return S0 * np.exp(np.hstack([np.zeros((n_paths, 1)), log_path]))


def hedged_short_call(paths, K, T, r, implied, cost=0.0):
    """P&L at expiry of selling one call at `implied` volatility and delta hedging it.

    paths : prices at the hedging dates, shape (n_paths, steps + 1); the last column is expiry.
    cost  : trading cost as a fraction of the dollar value of shares traded.
    """
    steps = paths.shape[1] - 1
    dt = T / steps
    S = paths[:, 0]
    cash = call_price(S, K, T, r, implied)          # receive the premium
    shares = np.zeros(len(paths))

    for i in range(steps):
        S = paths[:, i]
        target = call_delta(S, K, T - i * dt, r, implied)
        trade = target - shares
        cash = cash - trade * S - cost * np.abs(trade) * S
        cash = cash * np.exp(r * dt)                # interest until the next hedge
        shares = target

    S = paths[:, -1]
    cash = cash + shares * S - cost * np.abs(shares) * S
    return cash - np.maximum(S - K, 0.0)            # pay the option holder
