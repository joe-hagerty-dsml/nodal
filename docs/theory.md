# Mathematical reference

The price models, evaluation design and scoring behind `nodal`.

**Notation.** Hourly prices $p_t$ in USD/MWh at a node. Forecast origin $T_0$,
horizon $h$, so a day-ahead forecast is $h = 24$.

---

## 1. What makes electricity prices hard

Three properties break the assumptions behind ordinary time-series models:

1. **Mean reversion with a time-varying level.** Prices revert to a marginal
   cost that itself moves with load, fuel and outages.
2. **Spikes, not fat-tailed noise.** Scarcity events are short, extreme and
   mean-reverting — a $3{,}000/MWh hour is followed by a $30 hour, not by a
   persistently elevated level. A heavy-tailed i.i.d. error term reproduces
   the marginal distribution while getting the dynamics wrong.
3. **Regimes.** The data-generating process differs between adequate and
   scarce conditions. A single linear model fits neither well.

Negative prices add a fourth: log transforms, the usual fix for positivity,
are unavailable in markets that clear below zero.

---

## 2. Price processes

### 2.1 Mean-reverting jump diffusion

$$
dp_t = \alpha(\mu_t - p_t)\,dt + \sigma\,dW_t + J_t\,dN_t
$$

with $N_t$ a Poisson process of intensity $\lambda$ and jump sizes $J_t$ drawn
from a heavy-tailed law. $\alpha$ controls how fast a spike decays — the
property an i.i.d. error cannot capture. Half-life is $\ln 2/\alpha$.

### 2.2 Regime switching

Let $s_t \in \{1,\dots,K\}$ follow a Markov chain with transition matrix $P$.
Conditional on the regime,

$$
p_t \mid s_t = k \;\sim\; \mathcal{N}\!\big(\mu_k + \phi_k p_{t-1},\ \sigma_k^2\big)
$$

Filtered regime probabilities come from the Hamilton filter; the
implementation will build on `filt.markov` (v0.2 there).

### 2.3 Forward curve dynamics

For contracts rather than spot, the HJM framework models the whole forward
curve $f(t, T)$:

$$
df(t,T) = \sum_{i=1}^{m} \sigma_i(t,T)\,dW^i_t
$$

under the risk-neutral measure, with the drift fixed by no-arbitrage. The
volatility functions $\sigma_i$ are typically estimated by PCA of historical
curve movements: level, slope and curvature explain most of the variance.

---

## 3. Evaluation design

The models are the interesting part; the evaluation is the part that is
usually wrong.

### 3.1 Rolling origin

For origins $T_0 < T_1 < \cdots$, train on $[1, T_i]$ and score on
$(T_i, T_i + h]$. Expanding windows use all history; sliding windows fix the
training length when the process is non-stationary.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rolling-origin-dark.svg">
  <img alt="Eight folds drawn as horizontal bars: an expanding blue training window, a gray embargo gap, then an orange test window of fixed length, stepping forward each fold." src="figures/rolling-origin-light.svg">
</picture>

Eight folds of an expanding-window split with a twelve-period embargo. Every
training window ends before its test window begins, and the gap between them
is explicit rather than assumed.

### 3.2 Leakage

Any path by which information from $(T_i, T_i+h]$ reaches the model before it
forecasts inflates skill. Common routes:

- **Scaling on the full sample.** A mean or standard deviation computed over
  all data leaks future level into every fold.
- **Feature lags shorter than the horizon.** A "lag-1" feature is unavailable
  when forecasting 24 hours ahead.
- **Hyperparameters tuned on the test period**, then reported on it.
- **Revised data.** Load and outage series are revised after the fact; a
  backtest using revised values forecasts with information the operator did
  not have.

`RollingOrigin` owns the splits precisely so models cannot choose their own.
`test_folds_never_see_the_future` asserts $\text{train.stop} \le
\text{test.start}$ for every fold.

### 3.3 Embargo

Slow-moving features correlate across the boundary even when indices do not
overlap. An embargo of $k$ periods discards the gap:

$$
\text{train} = [1,\ T_i], \qquad \text{test} = (T_i + k,\ T_i + k + h]
$$

Useful when features include rolling statistics whose windows would otherwise
straddle the split.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/value-concentration-dark.svg">
  <img alt="Cumulative share of total price value against hours ranked by price. The curve rises far above the diagonal: the top 1 percent of hours carry a large share of total value." src="figures/value-concentration-light.svg">
</picture>

Why the tails matter more than the average. Price value is concentrated in a
small number of hours, so a metric that averages uniformly across hours is
reporting mostly on the hours nobody is positioning for.

---

## 4. Scoring

Scoring rules are implemented in [`filt`](https://github.com/joe-hagerty-dsml/filt);
see its [theory reference](https://github.com/joe-hagerty-dsml/filt/blob/main/docs/theory.md)
for definitions and proofs. What matters here is the ranking policy:

| Metric | Role |
|---|---|
| **CRPS** | the ranking metric — proper, in USD/MWh, rewards sharpness |
| **Pinball at 10/90** | tail behavior, which is where dispatch and bidding live |
| Point error (MAE/RMSE) | reported for familiarity, never ranked on |

Why not rank on MAE: it is minimized by the conditional median and is
indifferent to the spread. Two forecasts with identical MAE can differ
enormously in value to a storage operator, and CRPS separates them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/scores-by-horizon-dark.svg">
  <img alt="CRPS and pinball loss at the tenth and ninetieth percentiles, plotted against forecast horizons from 6 to 72 hours. All three rise with horizon." src="figures/scores-by-horizon-light.svg">
</picture>

Seasonal-naive skill degrading with horizon. The two pinball curves diverging
from each other is the useful detail: the upper-tail score grows faster, which
is where a storage or bidding decision is most exposed.

### 4.1 Skill scores

Relative to a reference forecast,

$$
\mathrm{SS} = 1 - \frac{\mathrm{CRPS}_{\text{model}}}{\mathrm{CRPS}_{\text{reference}}}
$$

Positive is improvement. Seasonal-naive is the honest reference for price
work: it is free, surprisingly hard to beat on calm days, and a model that
cannot beat it has not earned its complexity.

---

## 5. On benchmarking as a deliverable

Published price-forecasting results are frequently incomparable: different
ISOs, periods, splits and metrics, and often an undisclosed leak. `nodal`
treats the harness as the product — one splitter, one scoring policy, one
reproducible leaderboard — so that a claim like *"regime switching beats
gradient boosting in scarcity hours"* is checkable rather than asserted.

---

## Bibliography

1. Weron, R. (2014). Electricity price forecasting: A review of the state-of-the-art. *International Journal of Forecasting*, 30(4), 1030–1081.
2. Lucia, J. J., & Schwartz, E. S. (2002). Electricity Prices and Power Derivatives. *Review of Derivatives Research*, 5, 5–50.
3. Heath, D., Jarrow, R., & Morton, A. (1992). Bond Pricing and the Term Structure of Interest Rates. *Econometrica*, 60(1), 77–105.
4. Hamilton, J. D. (1989). A New Approach to the Economic Analysis of Nonstationary Time Series. *Econometrica*, 57(2), 357–384.
5. Gneiting, T., & Raftery, A. E. (2007). Strictly Proper Scoring Rules, Prediction, and Estimation. *JASA*, 102(477), 359–378.
6. Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences*, 191, 192–213.
7. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.), §5.10.
