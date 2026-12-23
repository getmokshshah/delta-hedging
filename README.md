# What does an option seller actually earn?

An option seller who hedges with the stock has no view on direction. So where does the profit come from? I price a European call three ways, build a delta-hedging simulator, and check the textbook answer: the seller earns the gap between the volatility the option was sold at and the volatility the stock turns out to have. Then I run the same hedge on SPY from 1993 to 2026. Selling one-month calls at the VIX and hedging daily made money in 81% of 406 months, with an annual Sharpe ratio of 2.0. That number is too good, and the weak point is the price: the VIX is higher than the volatility an at-the-money option sells for. Sold 3 volatility points cheaper, the average profit is indistinguishable from zero, and the real gap was 3.9 points on the day I could check.

## The idea in one equation

Sell a call at implied volatility $\sigma_i$ and hold $\Delta = \partial C/\partial S$ shares against it. Over a short time $dt$ the stock moves by $dS$. By Taylor expansion the call changes by

$$dC \approx \Delta\,dS + \tfrac12 \Gamma\,dS^2 + \Theta\,dt .$$

The shares cancel the first term. The seller is left with time decay, which is income, and the $\Gamma$ term, which is always a loss because $dS^2$ is positive whichever way the stock moves. The Black-Scholes equation says what time decay is worth: after interest, it pays exactly $\tfrac12\Gamma S^2\sigma_i^2\,dt$. Substituting gives the seller's profit over the step:

$$d\text{P\&L} = \tfrac12\,\Gamma S^2\left(\sigma_i^2\,dt - \left(\frac{dS}{S}\right)^2\right).$$

On average $(dS/S)^2 = \sigma_r^2\,dt$, where $\sigma_r$ is the volatility the stock really has. The seller collects $\sigma_i^2$ and pays out $\sigma_r^2$. Three things follow, and the rest of this project tests them:

1. If the option is priced at the right volatility, hedging earns nothing on average. What is left is noise from hedging at discrete times.
2. If it is priced too high, the profit is close to $\text{vega} \times (\sigma_i - \sigma_r)$.
3. The stock's average return does not appear in this equation. It matters only indirectly, by moving the stock to where $\Gamma$ is larger or smaller.

## Pricing: three methods, one number

Before hedging anything I need a price I trust. `options.py` has the Black-Scholes formula

$$C = S\,N(d_1) - K e^{-rT} N(d_2), \qquad d_{1} = \frac{\ln(S/K) + (r + \tfrac12\sigma^2)T}{\sigma\sqrt T}, \quad d_2 = d_1 - \sigma\sqrt T,$$

a binomial tree, and a Monte Carlo price. All three compute the same thing, the discounted average payoff when the stock is assumed to grow at the interest rate, so they should agree. For a three-month at-the-money call ($S = K = 100$, $\sigma = 20\%$, $r = 4\%$):

| Method | Price | Error |
|---|---|---|
| Black-Scholes | 4.4852 | |
| Binomial tree, 10 steps | 4.3869 | -0.0983 |
| Binomial tree, 100 steps | 4.4753 | -0.0100 |
| Binomial tree, 1,000 steps | 4.4842 | -0.0010 |
| Monte Carlo, 10,000 paths | 4.4352 | -0.0501 (standard error 0.0654) |
| Monte Carlo, 1,000,000 paths | 4.4870 | +0.0017 (standard error 0.0065) |

The tree's error falls by 10 when the steps go up by 10. Monte Carlo needs 100 times the paths for the same improvement, because a standard error falls like $1/\sqrt N$.

## Hedging more often

With the price right ($\sigma_i = \sigma_r = 20\%$), I hedge the call over 20,000 simulated paths and change only how often the hedge is adjusted.

![Hedging four times as often halves the risk](figures/hedge-frequency.png)

Unhedged, the seller's P&L has a standard deviation of \$6.98 on a \$4.49 premium. Hedging daily brings that to \$0.43. In each step the profit depends on $1 - z^2$, where $z$ is a standard normal, so every step adds an independent error of size proportional to $1/n$. Adding $n$ of them gives a total proportional to $1/\sqrt n$: halving the risk takes four times as many trades. The line in the figure is the Derman-Kamal approximation for an at-the-money option, $\sqrt{\pi/4}\;\text{vega}\;\sigma/\sqrt n$.

More hedging is not free. At 5 basis points per dollar traded, 63 hedges cost \$0.18 per option and 504 hedges cost \$0.41, which is 9% of the premium.

## Selling volatility too high or too low

Now I sell at 20% every time and let the stock's true volatility range from 10% to 30%.

![The seller earns the gap between implied and realized volatility](figures/volatility-gap.png)

The average P&L sits on the line $\text{vega}\times(\sigma_i-\sigma_r)$: about \$0.20 per volatility point. The spread around the average is wider when the stock is more volatile, because a bigger move while $\Gamma$ is high costs more than the same move while it is low.

## SPY, 1993 to 2026

Every 21 trading days I sell a one-month at-the-money SPY call, priced with the VIX as its volatility, hedge at each close, pay 1 basis point on every share trade, and repeat. SPY prices include dividends, so the option is on SPY with dividends reinvested.

![Small gains most months, large losses in crashes](figures/spy-scatter.png)

| | |
|---|---|
| Months traded | 406 |
| Average VIX at the start | 19.4% |
| Average volatility realized | 15.8% |
| Months with a profit | 81% |
| Average P&L | +0.39% of the stock price |
| Standard deviation | 0.66% |
| Worst month (from 9 March 2020) | -3.89%, ten average months |

The equation holds up: the correlation between P&L and vega times the volatility gap is 0.84. It is not 1, because the timing of the moves matters too. In October 2008 the gap was the widest in the sample (40% implied, 91% realized) but the loss was only 1.18%: the market fell so quickly that the call was soon far out of the money, where $\Gamma$ is small.

**Why I don't believe the Sharpe ratio.** A Sharpe ratio of 2.0 from a rule this simple is a reason to look for an error in the setup, and the price is the first place to look. The VIX is built from options at all strikes, and the crash-protection puts it includes are expensive. A plain at-the-money option sells for less. On 13 November 2026, one-month at-the-money SPY options were quoted at 15.4% while the VIX closed at 19.3%.

![Sold 3 to 4 points cheaper, the profit is gone](figures/price-sensitivity.png)

| Sold at | Average P&L | t-statistic | Months with a profit |
|---|---|---|---|
| VIX | +0.39% | 11.8 | 81% |
| VIX - 1 | +0.27% | 8.4 | 75% |
| VIX - 2 | +0.16% | 4.9 | 68% |
| VIX - 3 | +0.05% | 1.4 | 61% |
| VIX - 4 | -0.07% | -2.1 | 51% |

Each volatility point is worth about 0.11% a month, so an input that is off by 3 or 4 points would account for the whole result.

## What this does not show

- **It does not measure the volatility premium.** That needs historical option quotes at each trade date. One day's gap shows the VIX is a poor stand-in for the price; it does not tell me the average gap.
- **Hedges trade at the close, at the close price.** In March 2020 that would not have been true.
- **No margin.** A seller who is forced out near the worst point does not collect the later months.
- **Hedging uses the implied volatility at the start of the trade** and never updates it. A desk would re-mark daily.

## Next step

Replace the VIX with actual at-the-money quotes for each month. That is the only change that would settle whether the premium is there.

## Reproduce

```
pip install -r requirements.txt
python -m pytest
python run.py
```

`options.py` prices, `hedging.py` hedges, `run.py` runs the experiments and writes `results.json` and the figures. SPY, VIX and T-bill data come from Yahoo Finance and are cached in `data/`. `spy_quotes_2026-11-13.csv` holds the option quotes behind the one-day check.

## References

- Black, F. and Scholes, M. (1973). The pricing of options and corporate liabilities. *Journal of Political Economy* 81(3), 637-654.
- Cox, J. C., Ross, S. A. and Rubinstein, M. (1979). Option pricing: a simplified approach. *Journal of Financial Economics* 7(3), 229-263.
- Derman, E. and Kamal, M. (1999). When you cannot hedge continuously: the corrections to Black-Scholes. *Risk* 12(1).
- Hull, J. C. *Options, Futures, and Other Derivatives*. Pearson.
