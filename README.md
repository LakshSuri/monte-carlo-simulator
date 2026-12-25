# Monte Carlo Research Laboratory

A computational research project investigating stochastic simulation, variance reduction, numerical convergence and financial risk measurement. Established 2026.

**[Coding Journey — Portfolio Hub](https://lakshsuri.github.io/coding-journey/#projects) · [Live Application](https://monte-carlo-research-lab.streamlit.app/) · [Technical Report](research/technical_report.md) · [Research Data](results/data/) · [Releases](https://github.com/LakshSuri/monte-carlo-simulator/releases)**

---

## Overview

The Monte Carlo Research Laboratory explores how stochastic models and numerical estimation techniques influence simulated financial outcomes.

The project combines analytical benchmarks, reproducible computational experiments, interactive visualization and automated numerical validation.

| Research infrastructure | Count |
|---|---:|
| Interactive workspaces | 8 |
| Stochastic models | 4 |
| Monte Carlo estimators | 3 |
| Experimental datasets | 6 |
| Research figures | 9 |
| Automated tests | 143 |

## Interactive application

The Streamlit application provides eight interconnected research workspaces.

| Workspace | Research focus |
|---|---|
| Overview | Experimental findings and estimator convergence |
| Monte Carlo Simulation | Geometric Brownian motion and terminal distributions |
| Variance Reduction | Antithetic and control variate estimators |
| Convergence & Efficiency | Numerical accuracy and computational cost |
| Tail Risk & Drawdown | Quantile losses and path-dependent risk |
| Jump-Diffusion | Discontinuous stochastic dynamics |
| Multi-Asset Correlation | Dependence structures and diversification |
| Mean Reversion | Ornstein–Uhlenbeck dynamics and moment convergence |

The application supports adjustable model parameters, reproducible random seeds, interactive Plotly visualizations and downloadable CSV results.

---

## Research findings

### 1. Monte Carlo convergence

The convergence experiment compares three estimators across five simulation budgets and 100 repetitions per configuration.

![Monte Carlo estimator convergence](results/figures/convergence.png)

| Outcomes | Ordinary RMSE | Antithetic RMSE | Control RMSE |
|---:|---:|---:|---:|
| 64 | 4.18863 | 1.04279 | 0.88072 |
| 256 | 1.91928 | 0.63347 | 0.44099 |
| 1,024 | 1.03602 | 0.28851 | 0.19854 |
| 4,096 | 0.54384 | 0.13470 | 0.11406 |
| 16,384 | 0.26956 | 0.06724 | 0.05198 |

At 16,384 simulated outcomes, antithetic sampling reduced observed root mean squared error by approximately 75.1%. Control variates achieved an approximately 80.7% reduction relative to ordinary simulation.

[View convergence dataset](results/data/convergence.csv)

### 2. Computational efficiency

Estimator performance is evaluated using median execution time and mean squared error multiplied by execution time.

![Computational runtime](results/figures/runtime.png)

![Accuracy-adjusted computational cost](results/figures/efficiency.png)

At the largest tested simulation budget, control variates achieved the lowest observed RMSE, while antithetic sampling achieved the lowest measured accuracy-adjusted computational cost.

Runtime results depend on the execution environment.

[View efficiency dataset](results/data/efficiency.csv)

### 3. Tail risk and maximum drawdown

The risk experiments examine four volatility assumptions across one-year, three-year and five-year horizons.

Each configuration contains 20,000 simulated trajectories with monthly observations.

![Tail risk sensitivity](results/figures/tail_risk.png)

![Maximum drawdown](results/figures/drawdown.png)

| Annual volatility | One-year VaR 95% | One-year ES 95% |
|---:|---:|---:|
| 10% | 9.65% | 13.13% |
| 20% | 24.46% | 30.09% |
| 30% | 37.48% | 44.23% |
| 40% | 48.77% | 55.90% |

The experiments distinguish terminal loss from path-dependent declines and illustrate the sensitivity of downside risk to model assumptions.

[View risk dataset](results/data/risk_drawdown.csv)

### 4. Jump-diffusion sensitivity

The Merton jump-diffusion experiment introduces compound Poisson arrivals and lognormally distributed jump multipliers.

![Jump-diffusion sensitivity](results/figures/jump_sensitivity.png)

Under the most severe tested jump configuration, simulated expected shortfall increased from approximately 30.09% to 61.88%.

[View jump-diffusion dataset](results/data/jump_sensitivity.csv)

### 5. Multi-asset correlation

Correlated Gaussian innovations are generated through Cholesky decomposition and compared with analytical portfolio variance benchmarks.

![Portfolio correlation](results/figures/correlation.png)

| Target correlation | Simulated SD | Analytical SD |
|---:|---:|---:|
| -0.90 | 5.63% | 5.59% |
| -0.50 | 11.05% | 10.97% |
| 0.00 | 15.35% | 15.28% |
| 0.50 | 18.72% | 18.69% |
| 0.90 | 21.07% | 21.06% |

Each configuration uses 50,000 simulated outcomes.

[View correlation dataset](results/data/correlation.csv)

### 6. Mean-reversion dynamics

The Ornstein–Uhlenbeck experiment evaluates theoretical and simulated moments across four adjustment speeds.

![Mean-reversion dynamics](results/figures/mean_reversion.png)

![Variance convergence](results/figures/variance_convergence.png)

The study contains 244 time-indexed observations across four parameter configurations, with 20,000 simulated paths per configuration.

[View mean-reversion dataset](results/data/mean_reversion.csv)

---

## Mathematical models

| Model | Implementation |
|---|---|
| Geometric Brownian motion | [gbm.py](gbm.py) |
| Merton jump-diffusion | [jump_diffusion.py](jump_diffusion.py) |
| Correlated geometric Brownian motion | [multi_asset.py](multi_asset.py) |
| Ornstein–Uhlenbeck process | [ou.py](ou.py) |

## Numerical methods

| Method | Implementation |
|---|---|
| Analytical terminal moments | [benchmarks.py](benchmarks.py) |
| Confidence intervals and estimation error | [uncertainty.py](uncertainty.py) |
| Antithetic variates | [antithetic.py](antithetic.py) |
| Control variates | [control.py](control.py) |
| Convergence analysis | [convergence.py](convergence.py) |
| Computational efficiency | [efficiency.py](efficiency.py) |
| Empirical risk measurement | [risk.py](risk.py) |
| Maximum drawdown | [drawdown.py](drawdown.py) |

Detailed mathematical derivations, experimental parameters, numerical comparisons, limitations and academic references are available in the [technical research report](research/technical_report.md).

---

## Application architecture

| Component | Purpose |
|---|---|
| [app.py](app.py) | Application navigation, research overview and simulation |
| [estimator_workspaces.py](estimator_workspaces.py) | Variance reduction and computational efficiency |
| [risk_workspaces.py](risk_workspaces.py) | Tail risk and jump-diffusion analysis |
| [process_workspaces.py](process_workspaces.py) | Correlation and mean-reversion analysis |
| [static/](static/) | Typography and application styling |
| [assets/](assets/) | Laboratory visual identity |
| [tests/](tests/) | Automated validation |
| [research/](research/) | Technical documentation |
| [results/](results/) | Experimental datasets and figures |

## Technology

- Python
- NumPy
- Pandas
- Matplotlib
- Plotly
- Streamlit
- Pytest

## Installation

The development environment uses Python 3.14.6.

Clone the repository and create an isolated environment.

    git clone https://github.com/LakshSuri/monte-carlo-simulator.git
    cd monte-carlo-simulator
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

### Launch the interactive application

    python -m streamlit run app.py

### Run the automated tests

    python -m pytest -q

### Launch the original simulator

    python main.py

The original command-line simulator remains available for investment growth scenarios, goal probability calculations and basic distribution analysis.

---

## Reproducibility

### Generate experimental datasets

    python experiments.py
    python efficiency_study.py
    python risk_study.py
    python jump_study.py
    python correlation_study.py
    python ou_study.py

### Regenerate research figures

    python estimator_figures.py
    python risk_figures.py
    python process_figures.py

Fixed random seeds support repeatable simulations within compatible numerical environments. Computational timing measurements can vary between executions.

## Numerical validation

The automated test suite covers:

- Simulation dimensions and deterministic seeds
- Analytical expectations and variance
- Time-scaled stochastic transitions
- Statistical uncertainty
- Variance reduction
- Correlation recovery
- Tail risk calculations
- Maximum drawdown
- Jump compensation
- Mean-reversion dynamics
- Experimental dataset consistency
- Research figure generation
- Interactive application navigation
- Parameter controls and application behavior

## Limitations

The experiments use synthetic data and explicitly specified model parameters.

Constant volatility, fixed dependence structures, discrete observation frequencies and finite sampling introduce limitations. Transaction costs, liquidity constraints and real-time market calibration are outside the current scope.

The application is intended for educational and computational research. Simulation outputs do not establish predictive accuracy or constitute investment recommendations.

---

## Research portfolio

This project forms part of [Coding Journey](https://lakshsuri.github.io/coding-journey/#projects), a collection of computational mathematics and quantitative finance projects.

### Related projects

- [Finance Calculator](https://github.com/LakshSuri/finance-calculator)
- [Derivatives Pricing Laboratory](https://github.com/LakshSuri/derivatives-pricing-lab)
- [Stochastic Volatility Laboratory](https://github.com/LakshSuri/stochastic-volatility-lab)

---

**Laksh Suri** · Quantitative Finance Research · Established 2026
