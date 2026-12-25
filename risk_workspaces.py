"""Interactive risk and jump-diffusion research workspaces."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from drawdown import maximum_drawdown
from gbm import gbm_paths
from jump_diffusion import jump_paths
from risk import risk_metrics


BLUE = "#99BCE8"
GREEN = "#A5D5BD"
ORANGE = "#FF925F"
GRAY = "#D1CCBA"


def parameters(prefix):
    a, b, c = st.columns(3)

    start = a.number_input(
        "Initial value",
        min_value=1.0,
        max_value=1000000.0,
        value=100.0,
        key=f"{prefix}_start"
    )

    rate = b.slider(
        "Annual expected return (%)",
        -20, 30, 7,
        key=f"{prefix}_rate"
    ) / 100

    sigma = c.slider(
        "Annual volatility (%)",
        1, 60, 20,
        key=f"{prefix}_sigma"
    ) / 100

    d, e, f = st.columns(3)

    years = d.slider(
        "Horizon (years)",
        1, 10, 1,
        key=f"{prefix}_years"
    )

    count = e.selectbox(
        "Simulated paths",
        [1000, 2500, 5000, 10000, 20000],
        index=3,
        key=f"{prefix}_count"
    )

    seed = f.number_input(
        "Random seed",
        min_value=0,
        max_value=1000000,
        value=42,
        step=1,
        key=f"{prefix}_seed"
    )

    return start, rate, sigma, years, count, int(seed)


def statistics(paths, confidence):
    returns = paths[:, -1] / paths[:, 0] - 1

    drawdowns = maximum_drawdown(paths)

    risk = risk_metrics(
        returns,
        confidence=confidence
    )

    return {
        "Value at Risk": risk.var,
        "Expected shortfall": risk.cvar,
        "Downside deviation": risk.downside_deviation,
        "Loss probability": float(np.mean(returns < 0)),
        "Mean maximum drawdown": float(drawdowns.mean()),
        "95th percentile drawdown": float(
            np.quantile(drawdowns, 0.95)
        )
    }


def histogram(values, color, label):
    return go.Histogram(
        x=values,
        name=label,
        nbinsx=75,
        histnorm="probability",
        marker_color=color,
        opacity=0.72,
        hovertemplate=(
            "Value: %{x:.2%}<br>"
            "Frequency: %{y:.2%}"
            "<extra>%{fullData.name}</extra>"
        )
    )


def percentage_axes(fig):
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".1%")
    return fig


def tail_risk(hero, style_chart, show_chart):
    hero(
        "05",
        "Tail Risk & Drawdown",
        "Tail Risk & Drawdown",
        "Measure terminal losses, downside dispersion and "
        "peak-to-trough declines across simulated trajectories."
    )

    with st.container(border=True):
        st.markdown("#### Model parameters")

        start, rate, sigma, years, count, seed = (
            parameters("risk")
        )

        confidence = st.select_slider(
            "Confidence level (%)",
            options=[90, 95, 97.5, 99],
            value=95,
            key="risk_confidence"
        ) / 100

    paths = gbm_paths(
        start,
        rate,
        sigma,
        years,
        count,
        seed=seed,
        steps_per_year=12
    )

    returns = paths[:, -1] / start - 1
    losses = -returns

    dd = maximum_drawdown(paths)
    results = statistics(paths, confidence)

    a, b, c, d = st.columns(4)

    a.metric(
        "Value at Risk",
        f"{results['Value at Risk']:.2%}"
    )

    b.metric(
        "Expected shortfall",
        f"{results['Expected shortfall']:.2%}"
    )

    c.metric(
        "Loss probability",
        f"{results['Loss probability']:.2%}"
    )

    d.metric(
        "Mean maximum drawdown",
        f"{results['Mean maximum drawdown']:.2%}"
    )

    st.caption(
        f"{count:,} simulated paths · Monthly observations · "
        f"{confidence:.1%} confidence level"
    )

    tabs = st.tabs([
        "Loss distribution",
        "Maximum drawdown",
        "Numerical results",
        "Methodology"
    ])

    with tabs[0]:
        st.subheader("Terminal loss distribution")

        fig = go.Figure()

        fig.add_trace(
            histogram(losses, BLUE, "Terminal loss")
        )

        fig.add_vline(
            x=results["Value at Risk"],
            line_color=ORANGE,
            line_dash="dash",
            annotation_text="VaR",
            annotation_position="top left"
        )

        fig.add_vline(
            x=results["Expected shortfall"],
            line_color=GREEN,
            line_dash="dot",
            annotation_text="ES",
            annotation_position="bottom right"
        )

        style_chart(
            fig,
            "Terminal loss distribution",
            "Terminal loss",
            "Relative frequency"
        )

        percentage_axes(fig)
        show_chart(fig)

        st.caption(
            "Positive loss values represent declines from "
            "the initial value. Negative losses represent gains."
        )

    with tabs[1]:
        st.subheader("Maximum drawdown distribution")

        fig = go.Figure()

        fig.add_trace(
            histogram(dd, GREEN, "Maximum drawdown")
        )

        fig.add_vline(
            x=float(dd.mean()),
            line_color=ORANGE,
            line_dash="dash",
            annotation_text="Mean"
        )

        fig.add_vline(
            x=float(np.quantile(dd, 0.95)),
            line_color=GRAY,
            line_dash="dot",
            annotation_text="95th percentile"
        )

        style_chart(
            fig,
            "Maximum drawdown",
            "Peak-to-trough decline",
            "Relative frequency"
        )

        percentage_axes(fig)
        show_chart(fig)

        a, b = st.columns(2)

        a.metric(
            "Median maximum drawdown",
            f"{np.median(dd):.2%}"
        )

        b.metric(
            "95th percentile drawdown",
            f"{np.quantile(dd, 0.95):.2%}"
        )

        st.caption(
            "Monthly observations can miss declines "
            "occurring between sampling dates."
        )

    with tabs[2]:
        st.subheader("Risk measurements")

        summary = pd.DataFrame({
            "Risk measure": list(results.keys()),
            "Value": [
                f"{value:.4%}"
                for value in results.values()
            ]
        })

        st.dataframe(
            summary,
            width="stretch",
            hide_index=True
        )

        export = pd.DataFrame({
            "path": np.arange(1, count + 1),
            "terminal_value": paths[:, -1],
            "terminal_return": returns,
            "terminal_loss": losses,
            "maximum_drawdown": dd
        })

        a, b = st.columns(2)

        a.download_button(
            "Download risk summary",
            pd.DataFrame([{
                "initial_value": start,
                "annual_return": rate,
                "volatility": sigma,
                "years": years,
                "count": count,
                "seed": seed,
                "confidence": confidence,
                **results
            }]).to_csv(index=False),
            "risk_summary.csv",
            "text/csv"
        )

        b.download_button(
            "Download path outcomes",
            export.to_csv(index=False),
            "risk_outcomes.csv",
            "text/csv"
        )

    with tabs[3]:
        st.subheader("Value at Risk")

        st.latex(
            r"VaR_\alpha(L)="
            r"\inf\{l:P(L\leq l)\geq\alpha\}"
        )

        st.write(
            "Value at Risk identifies a quantile of "
            "the simulated loss distribution."
        )

        st.subheader("Expected shortfall")

        st.latex(
            r"ES_\alpha(L)="
            r"\frac{1}{1-\alpha}"
            r"\int_\alpha^1 VaR_u(L)\,du"
        )

        st.write(
            "Expected shortfall measures average loss "
            "within the upper tail of the distribution."
        )

        st.subheader("Maximum drawdown")

        st.latex(
            r"MDD=\max_t\left("
            r"1-\frac{S_t}{\max_{u\leq t}S_u}"
            r"\right)"
        )

        st.write(
            "Maximum drawdown measures the largest decline "
            "from a previously observed peak."
        )

        st.subheader("Downside deviation")

        st.latex(
            r"DD=\sqrt{\frac{1}{N}"
            r"\sum_{i=1}^{N}\min(R_i,0)^2}"
        )

        st.caption(
            "The downside deviation calculation uses "
            "a zero target return."
        )


def jump_diffusion(hero, style_chart, show_chart):
    hero(
        "06",
        "Jump-Diffusion",
        "Jump-Diffusion",
        "Investigate discontinuous price movements and "
        "compare compensated jump dynamics with geometric "
        "Brownian motion."
    )

    with st.container(border=True):
        st.markdown("#### Diffusion parameters")

        start, rate, sigma, years, count, seed = (
            parameters("jump")
        )

        st.markdown("#### Jump parameters")

        a, b, c = st.columns(3)

        intensity = a.slider(
            "Expected jumps per year",
            0.0, 5.0, 1.0, 0.1,
            key="jump_intensity"
        )

        jump_mean = b.slider(
            "Mean log jump (%)",
            -40, 20, -10,
            key="jump_mean"
        ) / 100

        jump_std = c.slider(
            "Log jump volatility (%)",
            0, 40, 15,
            key="jump_std"
        ) / 100

    args = (start, rate, sigma, years, count)

    baseline = gbm_paths(
        *args,
        seed=seed,
        steps_per_year=12
    )

    jumps = jump_paths(
        *args,
        seed=seed,
        intensity=intensity,
        jump_mean=jump_mean,
        jump_std=jump_std,
        steps_per_year=12
    )

    base_stats = statistics(baseline, 0.95)
    jump_stats = statistics(jumps, 0.95)

    base_return = baseline[:, -1] / start - 1
    jump_return = jumps[:, -1] / start - 1

    a, b, c, d = st.columns(4)

    a.metric(
        "Expected jumps",
        f"{intensity * years:.2f}"
    )

    b.metric(
        "Baseline ES",
        f"{base_stats['Expected shortfall']:.2%}"
    )

    c.metric(
        "Jump-model ES",
        f"{jump_stats['Expected shortfall']:.2%}"
    )

    d.metric(
        "Jump-model loss probability",
        f"{jump_stats['Loss probability']:.2%}"
    )

    st.caption(
        "Expected shortfall is measured at 95% confidence. "
        "Jump arrivals follow a Poisson process."
    )

    tabs = st.tabs([
        "Simulation paths",
        "Distribution comparison",
        "Risk comparison",
        "Methodology"
    ])

    with tabs[0]:
        st.subheader("Simulated jump trajectories")

        time = np.arange(jumps.shape[1]) / 12

        fig = go.Figure()

        for row in jumps[:35]:
            fig.add_trace(
                go.Scatter(
                    x=time,
                    y=row,
                    mode="lines",
                    line=dict(
                        width=1,
                        color="rgba(153,188,232,0.25)"
                    ),
                    hoverinfo="skip",
                    showlegend=False
                )
            )

        fig.add_trace(
            go.Scatter(
                x=time,
                y=np.median(jumps, axis=0),
                mode="lines",
                name="Jump-model median",
                line=dict(
                    color=ORANGE,
                    width=3
                )
            )
        )

        fig.add_trace(
            go.Scatter(
                x=time,
                y=np.median(baseline, axis=0),
                mode="lines",
                name="GBM median",
                line=dict(
                    color=GREEN,
                    width=3
                )
            )
        )

        fig.add_trace(
            go.Scatter(
                x=time,
                y=start * (1 + rate) ** time,
                mode="lines",
                name="Analytical expectation",
                line=dict(
                    color=GRAY,
                    width=2,
                    dash="dash"
                )
            )
        )

        style_chart(
            fig,
            "Jump trajectories",
            "Time (years)",
            "Process value"
        )

        show_chart(fig)

        st.caption(
            "Thirty-five individual jump-diffusion paths "
            "are displayed. Median trajectories use all paths."
        )

    with tabs[1]:
        st.subheader("Terminal return distributions")

        fig = go.Figure()

        fig.add_trace(
            histogram(
                base_return,
                BLUE,
                "Geometric Brownian motion"
            )
        )

        fig.add_trace(
            histogram(
                jump_return,
                ORANGE,
                "Jump-diffusion"
            )
        )

        fig.update_layout(barmode="overlay")
        fig.update_traces(bingroup="returns")

        style_chart(
            fig,
            "Return distributions",
            "Terminal return",
            "Relative frequency"
        )

        percentage_axes(fig)
        show_chart(fig)

        a, b, c = st.columns(3)

        a.metric(
            "Analytical mean",
            f"{start * (1 + rate) ** years:,.2f}"
        )

        b.metric(
            "GBM sample mean",
            f"{baseline[:, -1].mean():,.2f}"
        )

        c.metric(
            "Jump sample mean",
            f"{jumps[:, -1].mean():,.2f}"
        )

    with tabs[2]:
        st.subheader("Model sensitivity")

        frame = pd.DataFrame({
            "Risk measure": list(base_stats.keys()),
            "GBM": list(base_stats.values()),
            "Jump-diffusion": list(jump_stats.values())
        })

        frame["Difference"] = (
            frame["Jump-diffusion"] - frame["GBM"]
        )

        fig = go.Figure()

        for name, color in [
            ("GBM", BLUE),
            ("Jump-diffusion", ORANGE)
        ]:
            fig.add_trace(
                go.Bar(
                    x=frame["Risk measure"],
                    y=frame[name],
                    name=name,
                    marker_color=color,
                    hovertemplate=(
                        "%{x}<br>%{y:.2%}"
                        "<extra>%{fullData.name}</extra>"
                    )
                )
            )

        fig.update_layout(barmode="group")

        style_chart(
            fig,
            "Risk comparison",
            "",
            "Risk measurement"
        )

        fig.update_yaxes(tickformat=".0%")
        fig.update_xaxes(automargin=True)

        show_chart(fig)

        st.dataframe(
            frame.style.format({
                "GBM": "{:.2%}",
                "Jump-diffusion": "{:.2%}",
                "Difference": "{:+.2%}"
            }),
            width="stretch",
            hide_index=True
        )

        export = frame.assign(
            initial_value=start,
            annual_return=rate,
            volatility=sigma,
            years=years,
            count=count,
            seed=seed,
            intensity=intensity,
            jump_mean=jump_mean,
            jump_std=jump_std
        )

        st.download_button(
            "Download model comparison",
            export.to_csv(index=False),
            "jump_comparison.csv",
            "text/csv"
        )

    with tabs[3]:
        st.subheader("Merton jump-diffusion")

        st.latex(
            r"\frac{dS_t}{S_{t^-}}="
            r"(\mu-\lambda\kappa)dt"
            r"+\sigma dW_t+(J-1)dN_t"
        )

        st.write(
            "A compound Poisson process introduces "
            "discontinuous movements alongside continuous "
            "Gaussian diffusion."
        )

        st.subheader("Jump distribution")

        st.latex(
            r"\ln J\sim\mathcal{N}(\mu_J,\sigma_J^2)"
        )

        st.subheader("Drift compensation")

        st.latex(
            r"\kappa=e^{\mu_J+\sigma_J^2/2}-1"
        )

        st.write(
            "The drift adjustment preserves the specified "
            "expected growth rate under the model assumptions."
        )

        st.caption(
            "Jump sizes are specified in logarithmic units. "
            "All parameters are hypothetical."
        )
