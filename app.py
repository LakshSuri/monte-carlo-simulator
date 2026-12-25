"""Monte Carlo Research Laboratory."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from estimator_workspaces import (
    variance_reduction,
    convergence_efficiency
)

from risk_workspaces import (
    tail_risk,
    jump_diffusion
)

from process_workspaces import (
    correlation,
    mean_reversion
)

from gbm import gbm_paths
from benchmarks import gbm_moments
from uncertainty import estimate_mean


ROOT = Path(__file__).resolve().parent

REPOSITORY = (
    "https://github.com/LakshSuri/monte-carlo-simulator"
)

PORTFOLIO = (
    "https://lakshsuri.github.io/coding-journey/#projects"
)

REPORT = (
    REPOSITORY + "/blob/main/research/technical_report.md"
)


NAVY = "#F1EFE7"
TEAL = "#A5D5BD"
GOLD = "#FF925F"
BLUE = "#99BCE8"


st.set_page_config(
    page_title="Monte Carlo Research Laboratory",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.html(ROOT / "static" / "laboratory.css")


def style_chart(fig, title, xlabel, ylabel):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#191A17",
        plot_bgcolor="#191A17",
        font=dict(
            family="Arial, sans-serif",
            size=12,
            color="#F1EFE7"
        ),
        margin=dict(l=55, r=25, t=35, b=50),
        height=400,
        hovermode="closest",
        legend=dict(
            orientation="h",
            y=1.08,
            x=0
        ),
        xaxis_title=xlabel,
        yaxis_title=ylabel
    )

    fig.update_xaxes(
        gridcolor="#44473D",
        linecolor="#44473D",
        zerolinecolor="#44473D"
    )

    fig.update_yaxes(
        gridcolor="#44473D",
        linecolor="#44473D",
        zerolinecolor="#44473D"
    )

    return fig


def hero(number, page, title, description):
    st.caption(
        f"MONTE CARLO RESEARCH LABORATORY / {number} / {page.upper()}"
    )
    st.title(title)
    st.markdown(description)
    st.divider()


def show_chart(fig):
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config={
            "displaylogo": False,
            "scrollZoom": False
        }
    )



def sidebar():
    with st.sidebar:
        logo = (ROOT / "assets" / "logo.svg").read_text(
            encoding="utf-8"
        )

        logo = logo.replace(
            'width="512" height="512"',
            'width="40" height="40"'
        )

        logo = "".join(
            line.strip() + " "
            for line in logo.splitlines()
        )

        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:12px;">
                {logo}
                <div>
                    <div class="laboratory-wordmark">
                        MONTE CARLO LAB
                    </div>
                    <div class="laboratory-subtitle">
                        Computational Research
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.divider()

        page = st.radio(
            "Research workspace",
            [
                "Overview",
                "Monte Carlo Simulation",
                "Variance Reduction",
                "Convergence & Efficiency",
                "Tail Risk & Drawdown",
                "Jump-Diffusion",
                "Multi-Asset Correlation",
                "Mean Reversion"
            ]
        )

        st.divider()

        st.caption("RESOURCES")

        st.markdown(
            f"[Coding Journey — Portfolio Hub]({PORTFOLIO})"
        )
        st.markdown(
            f"[GitHub Repository]({REPOSITORY})"
        )
        st.markdown(
            f"[Technical Report]({REPORT})"
        )
        st.markdown(
            f"[Release History]({REPOSITORY}/releases)"
        )

        st.divider()
        st.caption("Laksh Suri · Established 2026")

    return page



def overview():
    hero(
        "01",
        "Overview",
        "Monte Carlo Research Laboratory",
        "A computational study of stochastic simulation, "
        "variance reduction, numerical convergence and "
        "financial risk measurement."
    )

    a, b, c, d = st.columns(4)

    a.metric("Stochastic models", "4")
    b.metric("Estimators", "3")
    c.metric("Research datasets", "6")
    d.metric("Research figures", "9")

    st.markdown("")

    st.subheader("Estimator convergence")

    st.write(
        "Compare estimation accuracy across simulation sizes "
        "using 100 repetitions per experimental configuration."
    )

    data = pd.read_csv(
        ROOT / "results" / "data" / "convergence.csv"
    )

    fig = go.Figure()

    methods = {
        "ordinary": ("Ordinary", BLUE),
        "antithetic": ("Antithetic", TEAL),
        "control": ("Control", GOLD)
    }

    for method, (label, color) in methods.items():
        subset = data[
            data["method"] == method
        ].sort_values("outcomes")

        fig.add_trace(
            go.Scatter(
                x=subset["outcomes"],
                y=subset["rmse"],
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=3),
                marker=dict(size=9),
                hovertemplate=(
                    "Outcomes: %{x:,.0f}<br>"
                    "RMSE: %{y:.5f}"
                    "<extra>%{fullData.name}</extra>"
                )
            )
        )

    style_chart(
        fig,
        "Estimation accuracy",
        "Simulated outcomes",
        "Root mean squared error"
    )

    fig.update_xaxes(
        type="log",
        tickmode="array",
        tickvals=sorted(data["outcomes"].unique()),
        tickformat=","
    )

    fig.update_yaxes(type="log")

    show_chart(fig)

    largest = data[
        data["outcomes"] == data["outcomes"].max()
    ].set_index("method")

    ordinary = largest.loc["ordinary", "rmse"]

    antithetic = (
        1 - largest.loc["antithetic", "rmse"] / ordinary
    )

    control = (
        1 - largest.loc["control", "rmse"] / ordinary
    )

    left, right = st.columns(2)

    left.metric(
        "Antithetic RMSE reduction",
        f"{antithetic:.1%}"
    )

    right.metric(
        "Control variate RMSE reduction",
        f"{control:.1%}"
    )

    st.caption(
        "Relative to ordinary Monte Carlo at 16,384 outcomes "
        "under the recorded experimental assumptions."
    )

    with st.expander("View experimental observations"):
        st.dataframe(
            data,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download convergence dataset",
            data.to_csv(index=False),
            "convergence.csv",
            "text/csv"
        )

    st.divider()

    st.subheader("Research coverage")

    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            st.markdown("#### Stochastic processes")
            st.markdown(
                "- Geometric Brownian motion\n"
                "- Merton jump-diffusion\n"
                "- Correlated asset dynamics\n"
                "- Ornstein–Uhlenbeck processes"
            )

    with right:
        with st.container(border=True):
            st.markdown("#### Numerical analysis")
            st.markdown(
                "- Variance reduction\n"
                "- Confidence intervals\n"
                "- Computational efficiency\n"
                "- Tail risk and drawdown"
            )


@st.cache_data(max_entries=12)
def simulate(start, rate, sigma, years, count, seed):
    return gbm_paths(
        start,
        rate,
        sigma,
        years,
        count,
        seed=seed,
        steps_per_year=12
    )



def simulation():
    hero(
        "02",
        "Monte Carlo Simulation",
        "Monte Carlo Simulation",
        "Explore geometric Brownian motion and compare simulated "
        "terminal values with analytical predictions."
    )

    with st.container(border=True):
        st.markdown("#### Model parameters")

        a, b, c = st.columns(3)

        start = a.number_input(
            "Initial value",
            min_value=1.0,
            max_value=1000000.0,
            value=100.0,
            step=10.0
        )

        rate = b.slider(
            "Annual expected return (%)",
            -20,
            30,
            7
        ) / 100

        sigma = c.slider(
            "Annual volatility (%)",
            0,
            80,
            20
        ) / 100

        d, e, f = st.columns(3)

        years = d.slider(
            "Horizon (years)",
            1,
            20,
            5
        )

        count = e.selectbox(
            "Simulated paths",
            [500, 1000, 2500, 5000, 10000],
            index=3
        )

        seed = f.number_input(
            "Random seed",
            min_value=0,
            max_value=1000000,
            value=42,
            step=1
        )

    paths = simulate(
        start,
        rate,
        sigma,
        years,
        count,
        int(seed)
    )

    terminal = paths[:, -1]

    theoretical = gbm_moments(
        start,
        rate,
        sigma,
        years
    )

    estimate = estimate_mean(
        terminal,
        theoretical.mean
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Simulated mean",
        f"{terminal.mean():,.2f}"
    )

    b.metric(
        "Analytical mean",
        f"{theoretical.mean:,.2f}"
    )

    c.metric(
        "Median outcome",
        f"{np.median(terminal):,.2f}"
    )

    d.metric(
        "Loss probability",
        f"{np.mean(terminal < start):.2%}"
    )

    time = np.arange(paths.shape[1]) / 12

    tabs = st.tabs([
        "Simulation paths",
        "Distribution",
        "Statistical analysis",
        "Methodology"
    ])

    with tabs[0]:
        fig = go.Figure()

        lower, median, upper = np.percentile(
            paths,
            [5, 50, 95],
            axis=0
        )

        fig.add_trace(
            go.Scatter(
                x=time,
                y=upper,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=time,
                y=lower,
                fill="tonexty",
                fillcolor="rgba(165,213,189,0.14)",
                line=dict(width=0),
                name="5th–95th percentiles",
                hoverinfo="skip"
            )
        )

        for row in paths[:40]:
            fig.add_trace(
                go.Scatter(
                    x=time,
                    y=row,
                    mode="lines",
                    line=dict(
                        width=1,
                        color="rgba(153,188,232,0.22)"
                    ),
                    showlegend=False,
                    hoverinfo="skip"
                )
            )

        fig.add_trace(
            go.Scatter(
                x=time,
                y=median,
                mode="lines",
                line=dict(color=TEAL, width=3),
                name="Median"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=time,
                y=start * (1 + rate) ** time,
                mode="lines",
                line=dict(
                    color=GOLD,
                    width=3,
                    dash="dash"
                ),
                name="Expected value"
            )
        )

        show_chart(
            style_chart(
                fig,
                "Simulated trajectories",
                "Time (years)",
                "Process value"
            )
        )

        st.caption(
            "Forty individual paths are displayed. "
            "Percentiles use the full simulation sample."
        )

    with tabs[1]:
        fig = go.Figure()

        fig.add_trace(
            go.Histogram(
                x=terminal,
                nbinsx=65,
                marker_color=TEAL,
                opacity=0.85,
                name="Terminal values"
            )
        )

        fig.add_vline(
            x=start,
            line_dash="dash",
            line_color=NAVY,
            annotation_text="Initial value"
        )

        fig.add_vline(
            x=theoretical.mean,
            line_dash="dot",
            line_color=GOLD,
            annotation_text="Expected value",
            annotation_position="bottom right"
        )

        show_chart(
            style_chart(
                fig,
                "Terminal value distribution",
                "Terminal value",
                "Frequency"
            )
        )

    with tabs[2]:
        summary = pd.DataFrame({
            "Statistic": [
                "Sample mean",
                "Analytical mean",
                "Standard error",
                "Absolute estimation error",
                "95% confidence interval lower",
                "95% confidence interval upper",
                "5th percentile",
                "25th percentile",
                "Median",
                "75th percentile",
                "95th percentile"
            ],
            "Value": [
                estimate.mean,
                theoretical.mean,
                estimate.standard_error,
                estimate.absolute_error,
                estimate.lower,
                estimate.upper,
                np.percentile(terminal, 5),
                np.percentile(terminal, 25),
                np.median(terminal),
                np.percentile(terminal, 75),
                np.percentile(terminal, 95)
            ]
        })

        st.dataframe(
            summary,
            width="stretch",
            hide_index=True
        )

        export = pd.DataFrame({
            "path": np.arange(1, count + 1),
            "terminal_value": terminal,
            "total_return": terminal / start - 1
        })

        left, right = st.columns(2)

        left.download_button(
            "Download statistical summary",
            summary.to_csv(index=False),
            "simulation_summary.csv",
            "text/csv"
        )

        right.download_button(
            "Download terminal outcomes",
            export.to_csv(index=False),
            "terminal_outcomes.csv",
            "text/csv"
        )

    with tabs[3]:
        st.subheader("Geometric Brownian motion")

        st.latex(
            r"dS_t=\mu S_t\,dt+\sigma S_t\,dW_t"
        )

        st.write(
            "The model uses exact lognormal transitions "
            "at monthly observation intervals."
        )

        st.latex(
            r"\mu=\ln(1+r)"
        )

        st.latex(
            r"\mathbb{E}[S_T]=S_0(1+r)^T"
        )

        st.write(
            "The confidence interval measures uncertainty "
            "in the estimated mean. The percentile band "
            "describes the distribution of simulated values."
        )

        st.info(
            "This model assumes constant drift and volatility. "
            "It excludes transaction costs, changing market "
            "conditions and discontinuous price movements."
        )



def footer():
    st.divider()

    st.caption(
        "Monte Carlo Research Laboratory | "
        "Educational and computational research"
    )

    st.caption(
        "Laksh Suri · Established 2026. "
        "Hypothetical inputs only; no market data, "
        "trading functionality or investment recommendations."
    )


page = sidebar()

if page == "Overview":
    overview()
elif page == "Monte Carlo Simulation":
    simulation()
elif page == "Variance Reduction":
    variance_reduction(hero, style_chart, show_chart)
elif page == "Convergence & Efficiency":
    convergence_efficiency(hero, style_chart, show_chart)
elif page == "Tail Risk & Drawdown":
    tail_risk(hero, style_chart, show_chart)
elif page == "Jump-Diffusion":
    jump_diffusion(hero, style_chart, show_chart)
elif page == "Multi-Asset Correlation":
    correlation(hero, style_chart, show_chart)
elif page == "Mean Reversion":
    mean_reversion(hero, style_chart, show_chart)

footer()
