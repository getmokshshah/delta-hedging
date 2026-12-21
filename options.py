"""European option prices three ways: closed form, binomial tree, Monte Carlo.

Notation: S spot, K strike, T years to expiry, r interest rate, sigma volatility.
The underlying pays no dividends.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def d1_d2(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def call_price(S, K, T, r, sigma):
    """Black-Scholes: C = S N(d1) - K e^{-rT} N(d2)."""
    d1, d2 = d1_d2(S, K, T, r, sigma)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def put_price(S, K, T, r, sigma):
    """From put-call parity: P = C - S + K e^{-rT}."""
    return call_price(S, K, T, r, sigma) - S + K * np.exp(-r * T)


def call_delta(S, K, T, r, sigma):
    """dC/dS = N(d1): the number of shares that hedges one call."""
    return norm.cdf(d1_d2(S, K, T, r, sigma)[0])


def gamma(S, K, T, r, sigma):
    """d2C/dS2: how fast the hedge goes stale."""
    return norm.pdf(d1_d2(S, K, T, r, sigma)[0]) / (S * sigma * np.sqrt(T))


def vega(S, K, T, r, sigma):
    """dC/dsigma: price change per unit (1.00) of volatility."""
    return S * norm.pdf(d1_d2(S, K, T, r, sigma)[0]) * np.sqrt(T)


def implied_vol(price, S, K, T, r):
    """The volatility at which Black-Scholes returns the given call price."""
    return brentq(lambda s: call_price(S, K, T, r, s) - price, 1e-4, 5.0)


def binomial_call(S, K, T, r, sigma, n):
    """Cox-Ross-Rubinstein tree. Each step the price goes up by u or down by 1/u."""
    dt = T / n
    u = np.exp(sigma * np.sqrt(dt))
    p = (np.exp(r * dt) - 1 / u) / (u - 1 / u)      # makes the stock earn r on average
    ups = np.arange(n + 1)
    value = np.maximum(S * u ** (2.0 * ups - n) - K, 0.0)
    for _ in range(n):                              # step back: discounted expected value
        value = np.exp(-r * dt) * (p * value[1:] + (1 - p) * value[:-1])
    return value[0]


def monte_carlo_call(S, K, T, r, sigma, n, rng):
    """Discounted average payoff over n simulated prices. Returns (price, standard error)."""
    z = rng.standard_normal(n)
    S_T = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
    payoff = np.exp(-r * T) * np.maximum(S_T - K, 0.0)
    return payoff.mean(), payoff.std(ddof=1) / np.sqrt(n)
