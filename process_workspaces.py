"""Interactive correlation and mean-reversion experiments."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from multi_asset import multi_paths
from ou import ou_paths


BLUE = "#99BCE8"
GREEN = "#A5D5BD"
ORANGE = "#FF925F"
GRAY = "#D1CCBA"


def portfolio_sd(rate, sigma, rho, weight):
    variance = np.expm1(sigma ** 2)
    covariance = np.expm1(rho * sigma ** 2)

    return (1 + rate) * np.sqrt(
        (weight ** 2 + (1 - weight) ** 2) * variance
        + 2 * weight * (1 - weight) * covariance
    )


def correlation(hero, style_chart, show_chart):
    hero(
        "07",
        "Multi-Asset Correlation",
        "Multi-Asset Correlation",
        "Explore dependence between simulated assets, "
        "portfolio dispersion and analytical covariance."
    )

    with st.container(border=True):
        st.markdown("#### Model parameters")

        a, b, c = st.columns(3)

        rate = a.slider(
            "Annual expected return (%)",
            -20, 30, 7,
            key="corr_rate"
        ) / 100

        sigma = b.slider(
            "Annual volatility (%)",
            1, 60, 20,
            key="corr_sigma"
        ) / 100

        rho = c.slider(
            "Log-return correlation",
            -0.95, 0.95, 0.50, 0.05,
            key="corr_rho"
        )

        d, e, f = st.columns(3)

        weight = d.slider(
            "Asset A weight (%)",
            0, 100, 50,
            key="corr_weight"
        ) / 100

        count = e.selectbox(
            "Simulated outcomes",
            [1000, 5000, 10000, 20000, 50000],
            index=3,
            key="corr_count"
        )

        seed = f.number_input(
            "Random seed",
            min_value=0,
            max_value=1000000,
            value=42,
            step=1,
            key="corr_seed"
        )

    paths = multi_paths(
        [100, 100],
        [rate, rate],
        [sigma, sigma],
        [[1, rho], [rho, 1]],
        1,
        count,
        seed=int(seed)
    )

    returns = paths[:, -1, :] / 100 - 1
    logs = np.log1p(returns)

    sample_corr = np.corrcoef(logs.T)[0, 1]

    portfolio = (
        weight * returns[:, 0]
        + (1 - weight) * returns[:, 1]
    )

    sample_sd = portfolio.std(ddof=1)
    exact_sd = portfolio_sd(rate, sigma, rho, weight)

    single_sd = (1 + rate) * np.sqrt(
        np.expm1(sigma ** 2)
    )

    reduction = 1 - exact_sd / single_sd

    a, b, c, d = st.columns(4)

    a.metric(
        "Sample correlation",
        f"{sample_corr:.4f}"
    )

    b.metric(
        "Simulated SD",
        f"{sample_sd:.2%}"
    )

    c.metric(
        "Analytical SD",
        f"{exact_sd:.2%}"
    )

    d.metric(
        "SD reduction",
        f"{reduction:.2%}"
    )

    st.caption(
        "One-year horizon · Identical marginal assumptions · "
        "Standard deviation reduction relative to one asset."
    )

    tabs = st.tabs([
        "Asset dependence",
        "Diversification",
        "Numerical results",
        "Methodology"
    ])

    with tabs[0]:
        st.subheader("Joint log-return distribution")

        fig = go.Figure()

        fig.add_trace(
            go.Scattergl(
                x=logs[:3000, 0],
                y=logs[:3000, 1],
                mode="markers",
                marker=dict(
                    color=BLUE,
                    size=5,
                    opacity=0.35
                ),
                hovertemplate=(
                    "Asset A: %{x:.2%}<br>"
                    "Asset B: %{y:.2%}<extra></extra>"
                ),
                showlegend=False
            )
        )

        style_chart(
            fig,
            "Joint distribution",
            "Asset A log return",
            "Asset B log return"
        )

        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(tickformat=".0%")

        show_chart(fig)

        st.caption(
            "Up to 3,000 observations are displayed. "
            "Statistical measurements use the complete sample."
        )

    with tabs[1]:
        st.subheader("Correlation sensitivity")

        grid = np.linspace(-0.99, 0.99, 199)

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=grid,
                y=portfolio_sd(
                    rate, sigma, grid, weight
                ),
                mode="lines",
                line=dict(color=GREEN, width=3),
                name="Analytical portfolio SD"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[rho],
                y=[sample_sd],
                mode="markers",
                marker=dict(
                    color=ORANGE,
                    size=13
                ),
                name="Simulated observation"
            )
        )

        fig.add_hline(
            y=single_sd,
            line_color=GRAY,
            line_dash="dash",
            annotation_text="Single asset"
        )

        style_chart(
            fig,
            "Correlation sensitivity",
            "Log-return correlation",
            "Portfolio standard deviation"
        )

        fig.update_yaxes(tickformat=".1%")

        show_chart(fig)

        st.caption(
            "The analytical curve holds marginal return "
            "assumptions and portfolio weights constant."
        )

    with tabs[2]:
        st.subheader("Numerical comparison")

        summary = pd.DataFrame({
            "Measurement": [
                "Target log correlation",
                "Sample log correlation",
                "Sample portfolio mean",
                "Sample portfolio SD",
                "Analytical portfolio SD",
                "Absolute SD error",
                "Single-asset SD",
                "SD reduction"
            ],
            "Value": [
                rho,
                sample_corr,
                portfolio.mean(),
                sample_sd,
                exact_sd,
                abs(sample_sd - exact_sd),
                single_sd,
                reduction
            ]
        })

        st.dataframe(
            summary,
            width="stretch",
            hide_index=True
        )

        export = pd.DataFrame({
            "asset_a_return": returns[:, 0],
            "asset_b_return": returns[:, 1],
            "portfolio_return": portfolio
        })

        a, b = st.columns(2)

        a.download_button(
            "Download numerical summary",
            summary.to_csv(index=False),
            "correlation_summary.csv",
            "text/csv"
        )

        b.download_button(
            "Download simulated outcomes",
            export.to_csv(index=False),
            "correlated_outcomes.csv",
            "text/csv"
        )

    with tabs[3]:
        st.subheader("Cholesky decomposition")

        st.latex(r"R=LL^\top")

        st.latex(r"\epsilon=LZ")

        st.write(
            "Independent Gaussian innovations are transformed "
            "using the Cholesky factor of a positive-definite "
            "correlation matrix."
        )

        st.subheader("Portfolio variance")

        st.latex(
            r"\sigma_p^2=w^\top\Sigma w"
        )

        st.write(
            "Portfolio variance depends on individual asset "
            "variances, covariance and allocation weights."
        )

        st.caption(
            "The correlation parameter applies to log returns. "
            "Simple return correlation may differ."
        )


def ou_moments(start, level, speed, sigma, time):
    time = np.asarray(time, dtype=float)

    if speed == 0:
        return (
            np.full_like(time, start),
            sigma ** 2 * time
        )

    mean = level + (start - level) * np.exp(
        -speed * time
    )

    variance = (
        sigma ** 2
        * (-np.expm1(-2 * speed * time))
        / (2 * speed)
    )

    return mean, variance


def mean_reversion(hero, style_chart, show_chart):
    hero(
        "08",
        "Mean Reversion",
        "Mean Reversion",
        "Investigate Ornstein–Uhlenbeck dynamics, "
        "adjustment speeds and convergence toward "
        "a long-run equilibrium."
    )

    with st.container(border=True):
        st.markdown("#### Process parameters")

        a, b, c = st.columns(3)

        start = a.number_input(
            "Initial state",
            min_value=-100.0,
            max_value=100.0,
            value=3.0,
            key="ou_start"
        )

        level = b.number_input(
            "Long-run mean",
            min_value=-100.0,
            max_value=100.0,
            value=1.0,
            key="ou_level"
        )

        speed = c.slider(
            "Mean-reversion speed",
            0.0, 5.0, 1.0, 0.05,
            key="ou_speed"
        )

        d, e, f = st.columns(3)

        sigma = d.slider(
            "Diffusion coefficient",
            0.0, 3.0, 0.5, 0.05,
            key="ou_sigma"
        )

        years = e.slider(
            "Horizon (years)",
            1, 15, 5,
            key="ou_years"
        )

        count = f.selectbox(
            "Simulated paths",
            [500, 1000, 2500, 5000, 10000],
            index=3,
            key="ou_count"
        )

        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=1000000,
            value=42,
            step=1,
            key="ou_seed"
        )

    paths = ou_paths(
        start,
        level,
        speed,
        sigma,
        years,
        count,
        seed=int(seed),
        steps_per_year=12
    )

    time = np.arange(paths.shape[1]) / 12

    exact_mean, exact_var = ou_moments(
        start, level, speed, sigma, time
    )

    sample_mean = paths.mean(axis=0)
    sample_var = paths.var(axis=0, ddof=1)

    half_life = (
        np.log(2) / speed
        if speed > 0 else np.inf
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Half-life (years)",
        f"{half_life:.3f}" if speed > 0 else "∞"
    )

    b.metric(
        "Sample mean",
        f"{sample_mean[-1]:.4f}"
    )

    c.metric(
        "Theoretical mean",
        f"{exact_mean[-1]:.4f}"
    )

    d.metric(
        "Stationary variance",
        f"{sigma**2 / (2 * speed):.4f}"
        if speed > 0 else "N/A"
    )

    st.caption(
        "Exact Gaussian transitions · Monthly observations · "
        f"{count:,} simulated paths"
    )

    tabs = st.tabs([
        "Process trajectories",
        "Moment convergence",
        "Numerical results",
        "Methodology"
    ])

    with tabs[0]:
        st.subheader("Mean-reverting trajectories")

        fig = go.Figure()

        for row in paths[:35]:
            fig.add_trace(
                go.Scatter(
                    x=time,
                    y=row,
                    mode="lines",
                    line=dict(
                        color="rgba(153,188,232,0.22)",
                        width=1
                    ),
                    showlegend=False,
                    hoverinfo="skip"
                )
            )

        fig.add_trace(
            go.Scatter(
                x=time,
                y=sample_mean,
                mode="lines",
                line=dict(color=GREEN, width=3),
                name="Sample mean"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=time,
                y=exact_mean,
                mode="lines",
                line=dict(
                    color=ORANGE,
                    width=2.5,
                    dash="dash"
                ),
                name="Theoretical mean"
            )
        )

        if speed > 0:
            fig.add_hline(
                y=level,
                line_color=GRAY,
                line_dash="dot",
                annotation_text="Long-run mean"
            )

        style_chart(
            fig,
            "Process trajectories",
            "Time (years)",
            "Process value"
        )

        show_chart(fig)

        st.caption(
            "Thirty-five paths are displayed. "
            "The sample mean uses all simulated observations."
        )

    with tabs[1]:
        st.subheader("Theoretical and simulated moments")

        statistic = st.radio(
            "Statistical moment",
            ["Mean", "Variance"],
            horizontal=True,
            key="ou_statistic"
        )

        observed = (
            sample_mean if statistic == "Mean"
            else sample_var
        )

        theoretical = (
            exact_mean if statistic == "Mean"
            else exact_var
        )

        fig = go.Figure()

        for name, values, color, dash in [
            ("Simulated", observed, BLUE, "solid"),
            ("Theoretical", theoretical, ORANGE, "dash")
        ]:
            fig.add_trace(
                go.Scatter(
                    x=time,
                    y=values,
                    mode="lines",
                    name=name,
                    line=dict(
                        color=color,
                        width=2.5,
                        dash=dash
                    )
                )
            )

        style_chart(
            fig,
            "Moment convergence",
            "Time (years)",
            statistic
        )

        show_chart(fig)

        a, b = st.columns(2)

        a.metric(
            "Terminal absolute error",
            f"{abs(observed[-1] - theoretical[-1]):.6f}"
        )

        b.metric(
            "Maximum absolute error",
            f"{np.max(np.abs(observed - theoretical)):.6f}"
        )

    with tabs[2]:
        st.subheader("Moment observations")

        frame = pd.DataFrame({
            "Time (years)": time,
            "Sample mean": sample_mean,
            "Exact mean": exact_mean,
            "Sample variance": sample_var,
            "Exact variance": exact_var
        })

        st.dataframe(
            frame,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download moment observations",
            frame.to_csv(index=False),
            "mean_reversion_moments.csv",
            "text/csv"
        )

    with tabs[3]:
        st.subheader("Ornstein–Uhlenbeck dynamics")

        st.latex(
            r"dX_t=\kappa(\theta-X_t)dt+\sigma dW_t"
        )

        st.write(
            "The drift pulls the process toward its long-run "
            "mean at a rate determined by the adjustment speed."
        )

        st.subheader("Conditional expectation")

        st.latex(
            r"\mathbb{E}[X_t]="
            r"\theta+(X_0-\theta)e^{-\kappa t}"
        )

        st.subheader("Conditional variance")

        st.latex(
            r"\mathrm{Var}(X_t)="
            r"\frac{\sigma^2}{2\kappa}"
            r"(1-e^{-2\kappa t})"
        )

        st.subheader("Half-life")

        st.latex(
            r"t_{1/2}=\frac{\ln 2}{\kappa}"
        )

        st.caption(
            "The variance and half-life expressions assume "
            "positive adjustment speed. At zero speed the "
            "process follows arithmetic Brownian motion "
            "with zero drift."
        )
