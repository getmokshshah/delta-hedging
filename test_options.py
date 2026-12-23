import numpy as np
import pytest

from hedging import hedged_short_call, simulate_paths
from options import (binomial_call, call_delta, call_price, gamma, implied_vol,
                     monte_carlo_call, put_price, vega)

ARGS = (100.0, 105.0, 0.5, 0.03, 0.25)              # S, K, T, r, sigma


def test_textbook_value():
    # Hull, Options, Futures and Other Derivatives: S=42, K=40, r=10%, sigma=20%, T=0.5
    assert call_price(42, 40, 0.5, 0.10, 0.20) == pytest.approx(4.76, abs=0.005)
    assert put_price(42, 40, 0.5, 0.10, 0.20) == pytest.approx(0.81, abs=0.005)


def test_tree_agrees_with_closed_form():
    assert binomial_call(*ARGS, n=2000) == pytest.approx(call_price(*ARGS), abs=2e-3)


def test_monte_carlo_agrees_with_closed_form():
    price, se = monte_carlo_call(*ARGS, n=1_000_000, rng=np.random.default_rng(1))
    assert abs(price - call_price(*ARGS)) < 3 * se


def test_greeks_match_finite_differences():
    S, K, T, r, sigma = ARGS
    h = 0.01
    up, mid, down = (call_price(s, K, T, r, sigma) for s in (S + h, S, S - h))
    assert call_delta(*ARGS) == pytest.approx((up - down) / (2 * h), abs=1e-6)
    assert gamma(*ARGS) == pytest.approx((up - 2 * mid + down) / h**2, abs=1e-6)
    bump = (call_price(S, K, T, r, sigma + 1e-4) - call_price(S, K, T, r, sigma - 1e-4)) / 2e-4
    assert vega(*ARGS) == pytest.approx(bump, abs=1e-4)


def test_implied_vol_inverts_the_price():
    assert implied_vol(call_price(*ARGS), *ARGS[:4]) == pytest.approx(0.25, abs=1e-8)


def test_hedge_is_worth_nothing_when_volatility_is_priced_correctly():
    paths = simulate_paths(100, 0.08, 0.2, 0.25, 63, 20_000, np.random.default_rng(2))
    pnl = hedged_short_call(paths, 100, 0.25, 0.03, implied=0.2)
    assert abs(pnl.mean()) < 4 * pnl.std() / np.sqrt(len(pnl)) + 0.01


def test_stock_drift_does_not_matter_when_volatility_is_priced_correctly():
    # sold at the true volatility there is no gap to collect, so where the stock drifts makes no difference
    pnl = [hedged_short_call(simulate_paths(100, mu, 0.2, 0.25, 252, 4_000, np.random.default_rng(3)),
                             100, 0.25, 0.03, 0.2).mean() for mu in (-0.2, 0.2)]
    assert abs(pnl[0] - pnl[1]) < 0.03


def test_hedging_costs_reduce_profit():
    paths = simulate_paths(100, 0.05, 0.2, 0.25, 63, 1_000, np.random.default_rng(4))
    free = hedged_short_call(paths, 100, 0.25, 0.03, 0.2)
    paid = hedged_short_call(paths, 100, 0.25, 0.03, 0.2, cost=0.001)
    assert (paid < free).all()
