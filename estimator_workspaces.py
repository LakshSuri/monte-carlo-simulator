"""Interactive estimator research workspaces."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from antithetic import antithetic_mean
from benchmarks import gbm_moments
from control import control_mean
from efficiency import ordinary_mean


ROOT = Path(__file__).resolve().parent

COLORS = {
    "Ordinary": "#99BCE8",
    "Antithetic": "#A5D5BD",
    "Control": "#FF925F"
}


def variance_reduction(hero, style_chart, show_chart):
    hero(
        "03",
        "Variance Reduction",
        "Variance Reduction",
        "Compare three Monte Carlo estimators under identical "
        "simulation budgets and model assumptions."
    )

    with st.container(border=True):
        st.markdown("#### Experimental parameters")

        a, b, c = st.columns(3)

        start = a.number_input(
            "Initial value",
            min_value=1.0,
            max_value=1000000.0,
            value=100.0,
            key="vr_start"
        )

        rate = b.slider(
            "Annual expected return (%)",
            -20, 30, 7,
            key="vr_rate"
        ) / 100

        sigma = c.slider(
            "Annual volatility (%)",
            1, 60, 20,
            key="vr_sigma"
        ) / 100

        d, e, f = st.columns(3)

        years = d.slider(
            "Horizon (years)",
            1, 10, 2,
            key="vr_years"
        )

        count = e.selectbox(
            "Simulated outcomes",
            [1000, 5000, 10000, 20000, 50000, 100000],
            index=3,
            key="vr_count"
        )

        seed = f.number_input(
            "Random seed",
            min_value=0,
            max_value=1000000,
            value=42,
            step=1,
            key="vr_seed"
        )

    args = (start, rate, sigma, years, count)

    target = gbm_moments(
        start, rate, sigma, years
    ).mean

    results = {
        "Ordinary": ordinary_mean(
            *args, seed=int(seed)
        ),
        "Antithetic": antithetic_mean(
            *args, seed=int(seed)
        ),
        "Control": control_mean(
            *args, seed=int(seed)
        )
    }

    baseline = results["Ordinary"].standard_error

    rows = []

    for name, result in results.items():
        reduction = (
            100 * (1 - result.standard_error / baseline)
            if baseline > 0 else 0.0
        )

        rows.append({
            "Estimator": name,
            "Estimated mean": result.mean,
            "Standard error": result.standard_error,
            "Absolute error": result.absolute_error,
            "Lower 95%": result.lower,
            "Upper 95%": result.upper,
            "SE reduction (%)": reduction
        })

    frame = pd.DataFrame(rows)

    a, b, c = st.columns(3)

    a.metric(
        "Analytical mean",
        f"{target:,.4f}"
    )

    b.metric(
        "Antithetic SE reduction",
        f"{rows[1]['SE reduction (%)']:.2f}%"
    )

    c.metric(
        "Control SE reduction",
        f"{rows[2]['SE reduction (%)']:.2f}%"
    )

    st.caption(
        "Standard error reductions are measured relative "
        "to ordinary Monte Carlo using the same outcome budget."
    )

    tabs = st.tabs([
        "Estimator precision",
        "Confidence intervals",
        "Numerical results",
        "Methodology"
    ])

    with tabs[0]:
        st.subheader("Standard error comparison")

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=frame["Estimator"],
                y=frame["Standard error"],
                marker_color=list(COLORS.values()),
                text=frame["Standard error"],
                texttemplate="%{text:.5f}",
                textposition="auto",
                hovertemplate=(
                    "%{x}<br>Standard error: "
                    "%{y:.6f}<extra></extra>"
                )
            )
        )

        style_chart(
            fig,
            "Estimator precision",
            "Estimator",
            "Standard error"
        )

        show_chart(fig)

        st.caption(
            "Smaller standard errors indicate greater estimated "
            "precision for the selected experiment."
        )

    with tabs[1]:
        st.subheader("Estimated means and uncertainty")

        fig = go.Figure()

        for name, result in results.items():
            fig.add_trace(
                go.Scatter(
                    x=[name],
                    y=[result.mean],
                    mode="markers",
                    name=name,
                    marker=dict(
                        size=12,
                        color=COLORS[name]
                    ),
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=[result.upper - result.mean],
                        arrayminus=[result.mean - result.lower],
                        thickness=2,
                        width=8
                    ),
                    showlegend=False
                )
            )

        fig.add_hline(
            y=target,
            line_dash="dash",
            line_color="#D1CCBA",
            annotation_text="Analytical mean"
        )

        style_chart(
            fig,
            "Confidence intervals",
            "Estimator",
            "Estimated terminal mean"
        )

        show_chart(fig)

        st.caption(
            "Intervals use a 95% normal approximation. "
            "Coverage varies across independent experiments."
        )

    with tabs[2]:
        st.subheader("Estimator results")

        st.dataframe(
            frame,
            hide_index=True,
            width="stretch"
        )

        export = frame.assign(
            initial_value=start,
            annual_return=rate,
            volatility=sigma,
            years=years,
            outcomes=count,
            seed=seed,
            analytical_mean=target
        )

        st.download_button(
            "Download estimator results",
            export.to_csv(index=False),
            "variance_reduction.csv",
            "text/csv"
        )

    with tabs[3]:
        st.subheader("Ordinary Monte Carlo")

        st.latex(
            r"\hat{\theta}=\frac{1}{N}\sum_{i=1}^{N}X_i"
        )

        st.write(
            "Independent terminal observations are averaged "
            "to estimate the expected terminal value."
        )

        st.subheader("Antithetic variates")

        st.latex(
            r"Y_i=\frac{f(Z_i)+f(-Z_i)}{2}"
        )

        st.write(
            "Opposite Gaussian shocks form paired observations. "
            "Uncertainty is estimated from independent pair averages."
        )

        st.subheader("Control variates")

        st.latex(
            r"Y=M\left(e^u-u\right)"
        )

        st.latex(
            r"u=\sigma\sqrt{T}Z"
        )

        st.write(
            "The analytical terminal median M scales the "
            "exponential outcome. Subtracting the zero-mean "
            "linear shock removes its first-order contribution."
        )

        st.caption(
            "Observed precision improvements depend on "
            "model parameters and random sampling."
        )


def convergence_efficiency(hero, style_chart, show_chart):
    hero(
        "04",
        "Convergence & Efficiency",
        "Convergence & Efficiency",
        "Investigate the relationship between simulation size, "
        "estimation accuracy and computational runtime."
    )

    data = pd.read_csv(
        ROOT / "results" / "data" / "efficiency.csv"
    )

    data["Estimator"] = data["method"].map({
        "ordinary": "Ordinary",
        "antithetic": "Antithetic",
        "control": "Control"
    })

    a, b, c = st.columns(3)

    a.metric(
        "Experimental repetitions",
        f"{int(data['repeats'].iloc[0]):,}"
    )

    b.metric(
        "Maximum outcomes",
        f"{int(data['outcomes'].max()):,}"
    )

    c.metric(
        "Estimators",
        str(data["Estimator"].nunique())
    )

    st.caption(
        "Recorded experiment · Initial value 100 · "
        "Annual return 7% · Volatility 20% · Horizon 2 years"
    )

    st.subheader("Experimental comparison")

    left, right = st.columns(2)

    metric = left.selectbox(
        "Performance measure",
        [
            "Root mean squared error",
            "Median runtime",
            "Accuracy-adjusted cost"
        ],
        key="ce_metric"
    )

    scale = right.radio(
        "Vertical axis",
        ["Logarithmic", "Linear"],
        horizontal=True,
        key="ce_scale"
    )

    settings = {
        "Root mean squared error": (
            "rmse",
            "Root mean squared error"
        ),
        "Median runtime": (
            "median_ms",
            "Median runtime (ms)"
        ),
        "Accuracy-adjusted cost": (
            "mse_ms",
            "MSE × milliseconds"
        )
    }

    column, ylabel = settings[metric]

    fig = go.Figure()

    for name, color in COLORS.items():
        subset = data[
            data["Estimator"] == name
        ].sort_values("outcomes")

        fig.add_trace(
            go.Scatter(
                x=subset["outcomes"],
                y=subset[column],
                name=name,
                mode="lines+markers",
                line=dict(
                    color=color,
                    width=2.5
                ),
                marker=dict(size=8),
                hovertemplate=(
                    "Outcomes: %{x:,.0f}<br>"
                    "Value: %{y:.7f}"
                    "<extra>%{fullData.name}</extra>"
                )
            )
        )

    style_chart(
        fig,
        metric,
        "Simulated outcomes",
        ylabel
    )

    fig.update_xaxes(
        type="log",
        tickmode="array",
        tickvals=sorted(data["outcomes"].unique()),
        tickformat=","
    )

    fig.update_yaxes(
        type="log" if scale == "Logarithmic" else "linear"
    )

    show_chart(fig)

    st.divider()

    st.subheader("Simulation budget analysis")

    budgets = sorted(
        int(n) for n in data["outcomes"].unique()
    )

    budget = st.select_slider(
        "Simulated outcomes",
        options=budgets,
        value=budgets[-1],
        key="ce_budget"
    )

    selected = data[
        data["outcomes"] == budget
    ].copy()

    accurate = selected.loc[
        selected["rmse"].idxmin()
    ]

    fastest = selected.loc[
        selected["median_ms"].idxmin()
    ]

    efficient = selected.loc[
        selected["mse_ms"].idxmin()
    ]

    a, b, c = st.columns(3)

    a.metric(
        "Lowest RMSE",
        accurate["Estimator"]
    )

    b.metric(
        "Lowest runtime",
        fastest["Estimator"]
    )

    c.metric(
        "Lowest combined cost",
        efficient["Estimator"]
    )

    table = selected[
        ["Estimator", "rmse", "median_ms", "mse_ms"]
    ].rename(columns={
        "rmse": "RMSE",
        "median_ms": "Median runtime (ms)",
        "mse_ms": "MSE × ms"
    })

    st.dataframe(
        table,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download complete efficiency dataset",
        data.to_csv(index=False),
        "computational_efficiency.csv",
        "text/csv"
    )

    with st.expander("Experimental methodology"):
        st.markdown("#### Root mean squared error")

        st.latex(
            r"RMSE=\sqrt{\frac{1}{R}"
            r"\sum_{j=1}^{R}(\hat{\theta}_j-\theta)^2}"
        )

        st.write(
            "Each experimental configuration is repeated "
            "to estimate error relative to the analytical mean."
        )

        st.markdown("#### Computational efficiency")

        st.latex(
            r"C=RMSE^2\times t"
        )

        st.write(
            "The combined cost multiplies mean squared error "
            "by median execution time in milliseconds. "
            "Lower values indicate a more favorable measured "
            "accuracy and runtime combination."
        )

        st.caption(
            "Runtime observations were recorded on the original "
            "benchmark environment and can vary across hardware."
        )
