# Monte Carlo Research Laboratory

## Stochastic Simulation, Variance Reduction and Financial Risk Analysis

**Laksh Suri | Quantitative Finance Research | 2026**

[Portfolio](https://lakshsuri.github.io/coding-journey/#projects) · [Repository](https://github.com/LakshSuri/monte-carlo-simulator) · [Experimental Data](../results/data/) · [Figures](../results/figures/)

---

## Abstract

This project investigates Monte Carlo simulation methods for financial
modeling, numerical estimation and risk measurement.

The research compares ordinary Monte Carlo simulation with antithetic
and control variate estimators. Additional experiments investigate
jump-diffusion processes, correlated asset dynamics, mean reversion,
tail risk and maximum drawdown.

At 16,384 simulated outcomes, the control variate estimator achieved
a root mean squared error of approximately 0.052, compared with
0.270 for ordinary Monte Carlo simulation.

The experiments also demonstrate how dependence between assets,
discontinuous price movements and volatility assumptions influence
simulated risk distributions.

All experimental results are generated from synthetic stochastic
processes with explicitly specified parameters.

---

## 1. Research objectives

The study addresses six principal questions.

1. How does estimation error change with simulation size?
2. How effective are variance reduction techniques?
3. How does computational cost affect estimator selection?
4. How do volatility and horizon influence downside risk?
5. How do jumps and asset correlation affect simulated outcomes?
6. How closely do simulated stochastic processes match analytical predictions?

---

## 2. Mathematical foundations

### 2.1 Geometric Brownian motion

The baseline asset process follows geometric Brownian motion.

```math
dS_t = \mu S_t\,dt + \sigma S_t\,dW_t
```

Its exact transition over a time interval is

```math
S_{t+\Delta t} =
S_t \exp\left[
\left(\mu-\frac{\sigma^2}{2}\right)\Delta t
+\sigma\sqrt{\Delta t}Z
\right]
```

where

```math
Z \sim \mathcal{N}(0,1)
```

The annual arithmetic return assumption is converted into a
continuously compounded drift.

```math
\mu = \ln(1+r)
```

This parameterization produces the following expected terminal value.

```math
\mathbb{E}[S_T] = S_0(1+r)^T
```

The analytical variance is

```math
\operatorname{Var}(S_T)
=
S_0^2 e^{2\mu T}
\left(e^{\sigma^2T}-1\right)
```

These analytical expressions provide benchmarks for numerical
validation.

### 2.2 Monte Carlo estimation

For independent observations, the sample mean estimator is

```math
\hat{\theta}_N =
\frac{1}{N}\sum_{i=1}^{N}X_i
```

The estimated standard error is

```math
SE(\hat{\theta}_N)=\frac{s}{\sqrt{N}}
```

where $`s`$ is the sample standard deviation.

Under standard finite-variance assumptions, Monte Carlo root mean
squared error decreases at the rate

```math
O(N^{-1/2})
```

Consequently, reducing sampling error by a factor of ten generally
requires approximately one hundred times as many independent samples.

### 2.3 Confidence intervals

Approximate two-sided confidence intervals are constructed using

```math
\hat{\theta}_N \pm
z_{1-\alpha/2}SE(\hat{\theta}_N)
```

These intervals quantify sampling uncertainty under the assumed
model. Parameter uncertainty and model misspecification are outside
their scope.

---

## 3. Variance reduction

### 3.1 Antithetic variates

Antithetic sampling pairs a standard normal observation with its
negative.

```math
Y_i=\frac{f(Z_i)+f(-Z_i)}{2}
```

The estimator averages independent pairs.

Negative covariance between paired outcomes can reduce estimator
variance. Standard errors must account for the dependence within
each pair.

### 3.2 Control variates

A control variate uses an auxiliary variable with a known expectation.

```math
Y=X-\beta(C-\mathbb{E}[C])
```

The variance-minimizing coefficient is

```math
\beta^*=
\frac{\operatorname{Cov}(X,C)}
{\operatorname{Var}(C)}
```

When the control is strongly correlated with the target variable,
the adjusted estimator can substantially reduce sampling error.

---

## 4. Estimator convergence

### 4.1 Experimental design

| Parameter | Value |
|---|---:|
| Initial value | 100 |
| Annual expected return | 7% |
| Annual volatility | 20% |
| Horizon | 2 years |
| Repetitions | 100 |
| Base random seed | 42 |
| Minimum outcomes | 64 |
| Maximum outcomes | 16,384 |

The analytical expected terminal value is

```math
100(1.07)^2=114.49
```

Estimator accuracy is measured using root mean squared error.

```math
RMSE=
\sqrt{
\frac{1}{R}
\sum_{j=1}^{R}
(\hat{\theta}_j-\theta)^2
}
```

### 4.2 Experimental results

| Outcomes | Ordinary | Antithetic | Control |
|---:|---:|---:|---:|
| 64 | 4.18863 | 1.04279 | 0.88072 |
| 256 | 1.91928 | 0.63347 | 0.44099 |
| 1,024 | 1.03602 | 0.28851 | 0.19854 |
| 4,096 | 0.54384 | 0.13470 | 0.11406 |
| 16,384 | 0.26956 | 0.06724 | 0.05198 |

![Estimator convergence](../results/figures/convergence.png)

At the largest simulation size, antithetic sampling reduced observed
RMSE by approximately 75.1% relative to ordinary simulation.

Control variates reduced observed RMSE by approximately 80.7%.

All three estimators exhibited decreasing error across the tested
simulation sizes.

The results are consistent with the theoretical inverse-square-root
convergence rate.

[Convergence dataset](../results/data/convergence.csv)

---

## 5. Computational efficiency

Numerical accuracy is evaluated alongside computational runtime.

The efficiency measure is defined as

```math
C=RMSE^2 \times t
```

where $`t`$ represents median execution time in milliseconds.

Lower values indicate a more favorable combination of squared error
and measured runtime.

### 5.1 Runtime comparison

![Computational runtime](../results/figures/runtime.png)

### 5.2 Accuracy-adjusted cost

![Computational efficiency](../results/figures/efficiency.png)

### 5.3 Results at 16,384 outcomes

| Estimator | RMSE | Median ms | MSE × ms |
|---|---:|---:|---:|
| Ordinary | 0.26956 | 0.21785 | 0.015830 |
| Antithetic | 0.06724 | 0.10508 | 0.000475 |
| Control | 0.05198 | 0.22554 | 0.000609 |

The control variate estimator achieved the lowest observed RMSE.

Antithetic sampling achieved the lowest accuracy-adjusted computational
cost at the largest tested simulation size.

This distinction illustrates how estimator selection can depend on
the computational budget and desired precision.

Runtime measurements depend on hardware, operating system,
background activity and numerical library versions.

[Efficiency dataset](../results/data/efficiency.csv)

---

## 6. Tail risk analysis

### 6.1 Value at Risk

Let terminal loss be defined as

```math
L=-\left(\frac{S_T}{S_0}-1\right)
```

Value at Risk at confidence level $`\alpha`$ is

```math
VaR_\alpha(L)=
\inf\{l:P(L\leq l)\geq\alpha\}
```

### 6.2 Expected shortfall

Expected shortfall measures the average loss within the upper
tail of the loss distribution.

```math
ES_\alpha(L)=
\frac{1}{1-\alpha}
\int_\alpha^1 VaR_u(L)\,du
```

### 6.3 Downside deviation

Downside deviation relative to a target return $`\tau`$ is

```math
DD=
\sqrt{
\frac{1}{N}
\sum_{i=1}^{N}
\min(R_i-\tau,0)^2
}
```

### 6.4 Experimental findings

The following experiment uses 20,000 simulated paths per scenario,
monthly observations and a 7% annual expected return assumption.

| Volatility | 1Y VaR 95% | 1Y ES 95% | Loss probability |
|---:|---:|---:|---:|
| 10% | 9.65% | 13.13% | 26.76% |
| 20% | 24.46% | 30.09% | 40.96% |
| 30% | 37.48% | 44.23% | 47.23% |
| 40% | 48.77% | 55.90% | 51.20% |

![Tail risk sensitivity](../results/figures/tail_risk.png)

Higher volatility produced larger simulated tail losses across
the tested one-year scenarios.

Expected shortfall exceeded Value at Risk in each scenario,
reflecting the severity of losses beyond the quantile threshold.

---

## 7. Maximum drawdown

Maximum drawdown measures the largest observed decline from a
previous peak.

```math
MDD=
\max_{0\leq t\leq T}
\left(
1-\frac{S_t}{\max_{0\leq u\leq t}S_u}
\right)
```

Unlike terminal loss, maximum drawdown depends on the entire
simulated trajectory.

![Maximum drawdown](../results/figures/drawdown.png)

### Five-year results

| Volatility | Mean maximum drawdown | 95th percentile |
|---:|---:|---:|
| 10% | 14.02% | 24.78% |
| 20% | 32.36% | 53.95% |
| 30% | 47.84% | 73.40% |
| 40% | 60.24% | 85.29% |

The experiments demonstrate substantial sensitivity to volatility
and observation horizon.

Monthly sampling can underestimate drawdowns occurring between
observation dates.

[Risk and drawdown dataset](../results/data/risk_drawdown.csv)

---

## 8. Merton jump-diffusion

The jump-diffusion model introduces discontinuous price movements
through a compound Poisson process.

```math
\frac{dS_t}{S_{t^-}}
=
(\mu-\lambda\kappa)dt
+\sigma dW_t
+(J-1)dN_t
```

Here $`\lambda`$ is the expected annual jump frequency and
$`N_t`$ is a Poisson counting process.

Jump multipliers follow a lognormal distribution.

```math
\ln J\sim\mathcal{N}(\mu_J,\sigma_J^2)
```

The compensator is

```math
\kappa=
e^{\mu_J+\sigma_J^2/2}-1
```

The compensated drift preserves the specified expected growth
rate under the model assumptions.

### 8.1 Jump sensitivity

![Jump sensitivity](../results/figures/jump_sensitivity.png)

| Annual intensity | Mean log jump | VaR 95% | ES 95% |
|---:|---:|---:|---:|
| 0 | 0% | 24.46% | 30.09% |
| 0.5 | -10% | 30.12% | 38.12% |
| 1 | -10% | 35.38% | 43.65% |
| 2 | -10% | 42.35% | 51.47% |
| 2 | -20% | 52.09% | 61.88% |

Under the most severe tested jump configuration, expected
shortfall increased from approximately 30.09% to 61.88%.

The experiment demonstrates how discontinuous movements can alter
tail behavior while maintaining similar expected terminal values.

[Jump-diffusion dataset](../results/data/jump_sensitivity.csv)

---

## 9. Correlated multi-asset simulation

Correlated Gaussian innovations are generated through Cholesky
decomposition.

For a positive-definite correlation matrix $`R`$,

```math
R=LL^\top
```

Independent standard normal innovations are transformed using

```math
\epsilon=LZ
```

This produces innovations with covariance matrix $`R`$.

### 9.1 Portfolio variance

For portfolio weights $`w`$ and return covariance matrix $`\Sigma`$,

```math
\sigma_p^2=w^\top\Sigma w
```

The experiment considers two equally weighted assets with identical
return and volatility assumptions.

For a one-year horizon, the exact portfolio return variance is

```math
\sigma_p^2=
\frac{(1+r)^2}{2}
\left[
e^{\sigma^2}-1+
e^{\rho\sigma^2}-1
\right]
```

where $`\rho`$ denotes log-return correlation.

### 9.2 Experimental findings

| Target correlation | Sample correlation | Simulated SD | Analytical SD |
|---:|---:|---:|---:|
| -0.90 | -0.8982 | 5.63% | 5.59% |
| -0.50 | -0.4957 | 11.05% | 10.97% |
| 0.00 | 0.0009 | 15.35% | 15.28% |
| 0.50 | 0.4969 | 18.72% | 18.69% |
| 0.90 | 0.8984 | 21.07% | 21.06% |

![Portfolio correlation](../results/figures/correlation.png)

Each scenario uses 50,000 simulated observations.

The observed portfolio standard deviations closely match the
analytical benchmarks.

Lower correlation produced lower portfolio volatility under the
specified equal-weight assumptions.

[Correlation dataset](../results/data/correlation.csv)

---

## 10. Ornstein–Uhlenbeck process

The Ornstein–Uhlenbeck process provides a model for mean-reverting
stochastic dynamics.

```math
dX_t=\kappa(\theta-X_t)dt+\sigma dW_t
```

The exact transition for positive mean-reversion speed is

```math
X_{t+\Delta t}
=
\theta+(X_t-\theta)e^{-\kappa\Delta t}
+
\sigma
\sqrt{\frac{1-e^{-2\kappa\Delta t}}{2\kappa}}Z
```

### 10.1 Theoretical moments

The conditional expectation is

```math
\mathbb{E}[X_t]
=
\theta+(X_0-\theta)e^{-\kappa t}
```

The conditional variance is

```math
\operatorname{Var}(X_t)
=
\frac{\sigma^2}{2\kappa}
(1-e^{-2\kappa t})
```

The half-life of a deviation from the long-run mean is

```math
t_{1/2}=\frac{\ln 2}{\kappa}
```

### 10.2 Experimental parameters

| Parameter | Value |
|---|---:|
| Initial state | 3 |
| Long-run mean | 1 |
| Diffusion coefficient | 0.5 |
| Simulated paths | 20,000 |
| Horizon | 5 years |
| Observations per year | 12 |

### 10.3 Mean convergence

![Mean reversion](../results/figures/mean_reversion.png)

| Reversion speed | Half-life in years |
|---:|---:|
| 0.25 | 2.773 |
| 0.50 | 1.386 |
| 1.00 | 0.693 |
| 2.00 | 0.347 |

Higher adjustment speeds produce faster convergence toward
the long-run mean.

### 10.4 Variance convergence

![Variance convergence](../results/figures/variance_convergence.png)

The stationary variance is

```math
\lim_{t\to\infty}\operatorname{Var}(X_t)
=
\frac{\sigma^2}{2\kappa}
```

At a reversion speed of 2, the theoretical stationary variance
is 0.0625.

The observed five-year sample variance was approximately 0.0619.

The study contains 244 observations across four adjustment speeds
and 61 observation dates.

[Mean-reversion dataset](../results/data/mean_reversion.csv)

---

## 11. Numerical validation

The validation framework includes automated checks for the following
properties.

- Deterministic random seed behavior
- Simulation dimensions
- Input validation
- Zero-volatility limits
- Analytical terminal moments
- Time-scaled drift and diffusion
- Confidence interval construction
- Variance reduction
- Correlation recovery
- Drawdown calculations
- Jump compensation
- Mean-reversion dynamics
- Experimental dataset consistency
- Research figure generation

The research visualization milestone passed 110 automated tests.

Passing these tests provides evidence for the tested numerical
properties. Additional independent validation would be necessary
for broader applications.

---

## 12. Reproducibility

### Development environment

| Component | Version |
|---|---|
| Python | 3.14.6 |
| NumPy | 2.5.5 |
| Matplotlib | 3.11.2 |
| pytest | 9.2.0 |

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Execute validation

```bash
python -m pytest -q
```

### Reproduce experimental datasets

```bash
python experiments.py
python efficiency_study.py
python risk_study.py
python jump_study.py
python correlation_study.py
python ou_study.py
```

### Regenerate research figures

```bash
python estimator_figures.py
python risk_figures.py
python process_figures.py
```

Computational runtime measurements can vary between executions.
Fixed random seeds support reproducibility within compatible
numerical environments.

---

## 13. Limitations

The study operates under several simplifying assumptions.

- Model parameters are specified externally.
- Experiments use synthetic observations.
- Constant volatility limits the baseline diffusion model.
- Correlation parameters remain fixed within each scenario.
- Jump arrivals follow a homogeneous Poisson process.
- Monthly sampling limits path-dependent risk measurement.
- Finite simulation sizes introduce sampling uncertainty.
- Runtime comparisons depend on the execution environment.
- Transaction costs, liquidity constraints and market impact are excluded.

The experiments evaluate numerical models under controlled
conditions. Their results do not establish predictive accuracy
for real financial markets.

---

## 14. Conclusions

The experimental results support five principal findings.

1. Increasing simulation size reduced observed estimation error.
2. Variance reduction substantially improved precision in the
   tested terminal-value experiment.
3. Computational efficiency depended on both execution time
   and estimator accuracy.
4. Jump dynamics and volatility assumptions materially affected
   simulated downside risk.
5. Correlated simulations and mean-reverting processes closely
   reproduced their analytical benchmarks.

Future extensions could investigate quasi-Monte Carlo methods,
importance sampling, stochastic volatility, parameter estimation
and time-varying dependence structures.

---

## References

1. Glasserman, P. (2004). *Monte Carlo Methods in Financial Engineering*.
   Springer.

2. Hull, J. C. (2022). *Options, Futures, and Other Derivatives*.
   11th edition. Pearson.

3. Merton, R. C. (1976). Option Pricing When Underlying Stock
   Returns Are Discontinuous. *Journal of Financial Economics*,
   3(1–2), 125–144.

4. Uhlenbeck, G. E., and Ornstein, L. S. (1930).
   On the Theory of the Brownian Motion.
   *Physical Review*, 36, 823–841.

5. Markowitz, H. (1952). Portfolio Selection.
   *The Journal of Finance*, 7(1), 77–91.

6. Rockafellar, R. T., and Uryasev, S. (2000).
   Optimization of Conditional Value-at-Risk.
   *Journal of Risk*, 2(3), 21–41.

---

[Return to repository](../README.md) · [Coding Journey](https://lakshsuri.github.io/coding-journey/#projects)
