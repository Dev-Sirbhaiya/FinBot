"""
Report Chart Generator — Finance-grade charts for decision reports.

Generates charts ONLY when a report is requested (on-demand).
All charts are static PNGs (base64) linked to a report ID.

Mandatory charts (5):
  1. Price chart with decision markers (buy/sell/hold)
  2. Equity curve from paper trading
  3. Drawdown curve
  4. Returns distribution histogram
  5. Volatility / regime indicator panel

Additional charts:
  6. Agent agreement heatmap
  7. Model prediction comparison
  8. Risk metrics radar
  9. Counterfactual sensitivity bars
"""

from __future__ import annotations

import base64
import io
import logging
import uuid
from typing import Any, Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.reports.snapshot import ChartData, DecisionReport

logger = logging.getLogger(__name__)

# ── Dark theme for institutional reports ──────────────────────────

DARK = {
    "bg": "#0f1117",
    "paper": "#181b24",
    "grid": "#2a2e3a",
    "text": "#c9cdd5",
    "muted": "#6b7280",
    "green": "#22c55e",
    "red": "#ef4444",
    "blue": "#3b82f6",
    "orange": "#f59e0b",
    "purple": "#a855f7",
    "cyan": "#06b6d4",
    "white": "#e5e7eb",
}

LAYOUT_BASE = dict(
    plot_bgcolor=DARK["bg"],
    paper_bgcolor=DARK["paper"],
    font=dict(color=DARK["text"], family="Inter, sans-serif", size=12),
    margin=dict(l=60, r=30, t=50, b=40),
    xaxis=dict(gridcolor=DARK["grid"], showgrid=True, zeroline=False),
    yaxis=dict(gridcolor=DARK["grid"], showgrid=True, zeroline=False),
)


def _fig_to_b64(fig: go.Figure) -> str:
    """Convert Plotly figure to base64 PNG."""
    try:
        img_bytes = fig.to_image(format="png", scale=2)
        return base64.b64encode(img_bytes).decode()
    except Exception as e:
        logger.warning(f"Chart render failed (need kaleido): {e}")
        # Fallback: return empty string
        return ""


def _make_chart(chart_type: str, title: str, fig: go.Figure, w: int = 1000, h: int = 500) -> ChartData:
    return ChartData(
        chart_id=str(uuid.uuid4()),
        chart_type=chart_type,
        title=title,
        base64_png=_fig_to_b64(fig),
        width=w,
        height=h,
    )


# ══════════════════════════════════════════════════════════════════
# CHART 1 — Price with Decision Markers
# ══════════════════════════════════════════════════════════════════

def chart_price_with_decisions(report: DecisionReport) -> ChartData:
    """Price line + buy/sell/hold marker at current decision point."""
    md = report.market_data
    if not md or not md.prices_60d:
        return _empty_chart("price_decisions", "Price (no data)")

    prices = md.prices_60d
    dates = md.dates_60d if md.dates_60d else [str(i) for i in range(len(prices))]

    fig = go.Figure()

    # Price area
    fig.add_trace(go.Scatter(
        x=dates, y=prices, mode="lines",
        line=dict(color=DARK["blue"], width=2),
        fill="tozeroy", fillcolor="rgba(59,130,246,0.08)",
        name="Close",
    ))

    # 20-day SMA if enough data
    if len(prices) >= 20:
        sma20 = [float(np.mean(prices[max(0, i - 19):i + 1])) for i in range(len(prices))]
        fig.add_trace(go.Scatter(
            x=dates, y=sma20, mode="lines",
            line=dict(color=DARK["orange"], width=1, dash="dot"),
            name="SMA 20",
        ))

    # Decision marker at the latest point
    marker_color = (
        DARK["green"] if report.action == "BUY"
        else DARK["red"] if report.action == "SELL"
        else DARK["orange"]
    )
    marker_symbol = (
        "triangle-up" if report.action == "BUY"
        else "triangle-down" if report.action == "SELL"
        else "diamond"
    )
    fig.add_trace(go.Scatter(
        x=[dates[-1]], y=[prices[-1]],
        mode="markers+text",
        marker=dict(size=16, color=marker_color, symbol=marker_symbol,
                    line=dict(color="white", width=1)),
        text=[f"{report.action} ({report.confidence:.0%})"],
        textposition="top center",
        textfont=dict(color=marker_color, size=11),
        name="Decision",
    ))

    # 52-week range bands
    if md.high_52w > 0:
        fig.add_hline(y=md.high_52w, line_dash="dash", line_color=DARK["green"],
                      opacity=0.3, annotation_text="52w High")
    if md.low_52w > 0:
        fig.add_hline(y=md.low_52w, line_dash="dash", line_color=DARK["red"],
                      opacity=0.3, annotation_text="52w Low")

    fig.update_layout(
        **LAYOUT_BASE,
        title=f"{report.ticker} — Price & Decision",
        yaxis_title="Price ($)",
        height=450, width=1000,
        legend=dict(orientation="h", y=1.08),
        showlegend=True,
    )

    return _make_chart("price_decisions", f"{report.ticker} Price & Decision", fig, 1000, 450)


# ══════════════════════════════════════════════════════════════════
# CHART 2 — Equity Curve (Paper Trading)
# ══════════════════════════════════════════════════════════════════

def chart_equity_curve(report: DecisionReport) -> ChartData:
    """Equity curve from RL paper trading trade log."""
    rl = report.rl_validation
    if not rl or not rl.trade_log:
        return _empty_chart("equity_curve", "Equity Curve (no trade data)")

    steps = [t.get("step", i) for i, t in enumerate(rl.trade_log)]
    values = [t.get("portfolio_value", 100000) for t in rl.trade_log]
    initial = values[0] if values else 100_000

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=steps, y=values, mode="lines",
        line=dict(color=DARK["cyan"], width=2),
        fill="tozeroy", fillcolor="rgba(6,182,212,0.06)",
        name="Portfolio Value",
    ))
    fig.add_hline(y=initial, line_dash="dot", line_color=DARK["muted"],
                  annotation_text=f"Initial ${initial:,.0f}")

    # Color band: above initial = green tint, below = red tint
    above = [v if v >= initial else None for v in values]
    below = [v if v < initial else None for v in values]
    fig.add_trace(go.Scatter(
        x=steps, y=above, mode="lines",
        line=dict(color=DARK["green"], width=0),
        fill="tozeroy", fillcolor="rgba(34,197,94,0.05)",
        showlegend=False,
    ))

    fig.update_layout(
        **LAYOUT_BASE,
        title=f"{report.ticker} — Paper Trading Equity Curve",
        yaxis_title="Portfolio Value ($)",
        height=400, width=1000,
    )

    return _make_chart("equity_curve", f"{report.ticker} Equity Curve", fig, 1000, 400)


# ══════════════════════════════════════════════════════════════════
# CHART 3 — Drawdown Curve
# ══════════════════════════════════════════════════════════════════

def chart_drawdown(report: DecisionReport) -> ChartData:
    """Drawdown curve from price history."""
    md = report.market_data
    if not md or not md.prices_60d:
        return _empty_chart("drawdown", "Drawdown (no data)")

    prices = np.array(md.prices_60d)
    dates = md.dates_60d if md.dates_60d else [str(i) for i in range(len(prices))]
    running_max = np.maximum.accumulate(prices)
    drawdown = (prices - running_max) / running_max * 100  # in %

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=drawdown.tolist(), mode="lines",
        line=dict(color=DARK["red"], width=2),
        fill="tozeroy", fillcolor="rgba(239,68,68,0.1)",
        name="Drawdown %",
    ))
    fig.add_hline(y=-5, line_dash="dot", line_color=DARK["orange"], opacity=0.4,
                  annotation_text="-5%")
    fig.add_hline(y=-10, line_dash="dot", line_color=DARK["red"], opacity=0.4,
                  annotation_text="-10%")

    fig.update_layout(
        **LAYOUT_BASE,
        title=f"{report.ticker} — Drawdown from Peak",
        yaxis_title="Drawdown (%)",
        height=350, width=1000,
    )

    return _make_chart("drawdown", f"{report.ticker} Drawdown", fig, 1000, 350)


# ══════════════════════════════════════════════════════════════════
# CHART 4 — Returns Distribution
# ══════════════════════════════════════════════════════════════════

def chart_returns_distribution(report: DecisionReport) -> ChartData:
    """Histogram of daily returns with VaR markers."""
    md = report.market_data
    if not md or not md.daily_returns_60d or len(md.daily_returns_60d) < 5:
        return _empty_chart("returns_dist", "Returns Distribution (no data)")

    returns = np.array(md.daily_returns_60d) * 100  # to percent

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=returns.tolist(), nbinsx=30,
        marker_color=DARK["blue"], opacity=0.7,
        name="Daily Returns",
    ))

    # Mean line
    mean_r = float(np.mean(returns))
    fig.add_vline(x=mean_r, line_dash="dash", line_color=DARK["cyan"],
                  annotation_text=f"Mean {mean_r:.2f}%")

    # VaR lines
    var95 = float(np.percentile(returns, 5))
    fig.add_vline(x=var95, line_dash="dot", line_color=DARK["orange"],
                  annotation_text=f"VaR 95%: {var95:.2f}%")

    var99 = float(np.percentile(returns, 1))
    fig.add_vline(x=var99, line_dash="dot", line_color=DARK["red"],
                  annotation_text=f"VaR 99%: {var99:.2f}%")

    # Stats annotation
    std_r = float(np.std(returns))
    skew_r = float(((returns - mean_r) ** 3).mean() / (std_r ** 3 + 1e-10))
    kurt_r = float(((returns - mean_r) ** 4).mean() / (std_r ** 4 + 1e-10) - 3)

    fig.add_annotation(
        x=0.98, y=0.95, xref="paper", yref="paper",
        text=f"σ={std_r:.2f}% | Skew={skew_r:.2f} | Kurt={kurt_r:.2f}",
        showarrow=False, font=dict(size=10, color=DARK["muted"]),
        bgcolor=DARK["paper"], bordercolor=DARK["grid"],
    )

    fig.update_layout(
        **LAYOUT_BASE,
        title=f"{report.ticker} — Daily Returns Distribution (60d)",
        xaxis_title="Daily Return (%)",
        yaxis_title="Frequency",
        height=380, width=1000,
        bargap=0.05,
    )

    return _make_chart("returns_dist", f"{report.ticker} Returns Distribution", fig, 1000, 380)


# ══════════════════════════════════════════════════════════════════
# CHART 5 — Volatility / Regime Panel
# ══════════════════════════════════════════════════════════════════

def chart_volatility_regime(report: DecisionReport) -> ChartData:
    """Rolling volatility with regime classification bands."""
    md = report.market_data
    if not md or not md.daily_returns_60d or len(md.daily_returns_60d) < 20:
        return _empty_chart("volatility_regime", "Volatility Regime (no data)")

    returns = np.array(md.daily_returns_60d)
    dates = md.dates_60d[-len(returns):] if md.dates_60d else [str(i) for i in range(len(returns))]

    # Rolling 10-day and 20-day vol (annualized)
    def rolling_vol(r, window):
        out = []
        for i in range(len(r)):
            start = max(0, i - window + 1)
            out.append(float(np.std(r[start:i + 1]) * np.sqrt(252) * 100))
        return out

    vol10 = rolling_vol(returns, 10)
    vol20 = rolling_vol(returns, 20)

    fig = go.Figure()

    # Regime bands
    fig.add_hrect(y0=0, y1=15, fillcolor="rgba(34,197,94,0.05)", line_width=0,
                  annotation_text="LOW", annotation_position="top left")
    fig.add_hrect(y0=15, y1=25, fillcolor="rgba(245,158,11,0.05)", line_width=0,
                  annotation_text="NORMAL")
    fig.add_hrect(y0=25, y1=40, fillcolor="rgba(239,68,68,0.05)", line_width=0,
                  annotation_text="HIGH")
    fig.add_hrect(y0=40, y1=80, fillcolor="rgba(239,68,68,0.1)", line_width=0,
                  annotation_text="EXTREME")

    fig.add_trace(go.Scatter(
        x=dates, y=vol10, mode="lines",
        line=dict(color=DARK["orange"], width=1.5),
        name="10d Vol (ann.)",
    ))
    fig.add_trace(go.Scatter(
        x=dates, y=vol20, mode="lines",
        line=dict(color=DARK["red"], width=2),
        name="20d Vol (ann.)",
    ))

    # Current regime badge
    current_vol = vol20[-1] if vol20 else 0
    regime = (
        "LOW" if current_vol < 15
        else "NORMAL" if current_vol < 25
        else "HIGH" if current_vol < 40
        else "EXTREME"
    )
    fig.add_annotation(
        x=0.98, y=0.95, xref="paper", yref="paper",
        text=f"Regime: {regime} ({current_vol:.1f}%)",
        showarrow=False,
        font=dict(size=12, color=DARK["white"]),
        bgcolor=DARK["paper"], bordercolor=DARK["grid"],
    )

    fig.update_layout(
        **LAYOUT_BASE,
        title=f"{report.ticker} — Volatility & Regime",
        yaxis_title="Annualized Volatility (%)",
        height=380, width=1000,
        legend=dict(orientation="h", y=1.08),
    )

    return _make_chart("volatility_regime", f"{report.ticker} Volatility Regime", fig, 1000, 380)


# ══════════════════════════════════════════════════════════════════
# CHART 6 — Agent Agreement Heatmap
# ══════════════════════════════════════════════════════════════════

def chart_agent_agreement(report: DecisionReport) -> ChartData:
    """Heatmap: agent stances and confidence."""
    agents = report.agent_outputs
    if not agents:
        return _empty_chart("agent_agreement", "Agent Agreement (no data)")

    stance_map = {"STRONG_BULLISH": 2, "BULLISH": 1, "NEUTRAL": 0, "BEARISH": -1, "STRONG_BEARISH": -2}
    names = [a.display_name for a in agents]
    stances = [stance_map.get(a.stance, 0) for a in agents]
    confs = [a.confidence for a in agents]

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Stance", "Confidence"),
                        column_widths=[0.5, 0.5])

    # Stance bars
    colors = [DARK["green"] if s > 0 else DARK["red"] if s < 0 else DARK["orange"] for s in stances]
    fig.add_trace(go.Bar(
        y=names, x=stances, orientation="h", marker_color=colors,
        showlegend=False, text=[f"{s:+d}" for s in stances], textposition="auto",
    ), row=1, col=1)

    # Confidence bars
    fig.add_trace(go.Bar(
        y=names, x=confs, orientation="h",
        marker_color=DARK["blue"], opacity=0.7, showlegend=False,
        text=[f"{c:.0%}" for c in confs], textposition="auto",
    ), row=1, col=2)

    fig.update_layout(
        **LAYOUT_BASE,
        title=f"{report.ticker} — Agent Agreement",
        height=max(250, 50 * len(agents) + 100), width=900,
    )
    fig.update_xaxes(range=[-2.5, 2.5], row=1, col=1)
    fig.update_xaxes(range=[0, 1], row=1, col=2)

    return _make_chart("agent_agreement", f"{report.ticker} Agent Agreement", fig, 900, max(250, 50 * len(agents) + 100))


# ══════════════════════════════════════════════════════════════════
# CHART 7 — Model Prediction Comparison
# ══════════════════════════════════════════════════════════════════

def chart_model_predictions(report: DecisionReport) -> ChartData:
    """Bar chart of per-model predicted returns and ensemble comparison."""
    ml = report.ml_prediction
    if not ml or not ml.model_predictions:
        return _empty_chart("model_predictions", "Model Predictions (no data)")

    names = [m.get("name", m.get("model_name", f"M{i}")) for i, m in enumerate(ml.model_predictions)]
    mags = [m.get("magnitude", 0) for m in ml.model_predictions]
    confs = [m.get("confidence", 0) for m in ml.model_predictions]
    colors = [DARK["green"] if m > 0 else DARK["red"] for m in mags]

    fig = make_subplots(rows=2, cols=1, subplot_titles=("Predicted Return (%)", "Model Confidence"),
                        vertical_spacing=0.18, row_heights=[0.6, 0.4])

    fig.add_trace(go.Bar(x=names, y=mags, marker_color=colors, showlegend=False), row=1, col=1)
    fig.add_hline(y=ml.ensemble_magnitude, row=1, col=1,
                  line_dash="dash", line_color=DARK["cyan"],
                  annotation_text=f"Ensemble: {ml.ensemble_magnitude:.2f}%")

    fig.add_trace(go.Bar(x=names, y=confs, marker_color=DARK["blue"], opacity=0.7,
                         showlegend=False), row=2, col=1)

    fig.update_layout(**LAYOUT_BASE, title=f"{report.ticker} — ML Model Predictions",
                      height=450, width=900)

    return _make_chart("model_predictions", f"{report.ticker} Model Predictions", fig, 900, 450)


# ══════════════════════════════════════════════════════════════════
# CHART 8 — Risk Metrics Radar
# ══════════════════════════════════════════════════════════════════

def chart_risk_radar(report: DecisionReport) -> ChartData:
    """Radar chart of normalised risk metrics."""
    rm = report.risk_metrics
    if not rm:
        return _empty_chart("risk_radar", "Risk Radar (no data)")

    categories = ["VaR 95%", "Volatility", "Drawdown", "Beta", "Risk Score"]
    # Normalize each to 0-100 scale
    values = [
        min(100, rm.var_95_pct * 20),
        min(100, rm.annualized_volatility_pct * 2),
        min(100, abs(rm.max_drawdown_pct) * 3),
        min(100, rm.beta * 33),
        rm.risk_score,
    ]
    values.append(values[0])  # close the polygon
    categories.append(categories[0])

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values, theta=categories, fill="toself",
        fillcolor="rgba(239,68,68,0.15)",
        line_color=DARK["red"],
        name="Risk",
    ))
    fig.update_layout(
        polar=dict(
            bgcolor=DARK["bg"],
            radialaxis=dict(visible=True, range=[0, 100], gridcolor=DARK["grid"]),
            angularaxis=dict(gridcolor=DARK["grid"]),
        ),
        paper_bgcolor=DARK["paper"],
        font=dict(color=DARK["text"]),
        title=f"{report.ticker} — Risk Profile",
        height=420, width=500,
        showlegend=False,
    )

    return _make_chart("risk_radar", f"{report.ticker} Risk Radar", fig, 500, 420)


# ══════════════════════════════════════════════════════════════════
# CHART 9 — Counterfactual Sensitivity
# ══════════════════════════════════════════════════════════════════

def chart_counterfactual_sensitivity(report: DecisionReport) -> ChartData:
    """Horizontal bar chart showing how decisions change under scenarios."""
    cfs = report.counterfactuals
    if not cfs:
        return _empty_chart("counterfactual", "Counterfactual (no scenarios)")

    names = [c.scenario_name for c in cfs]
    deltas = [c.confidence_delta * 100 for c in cfs]
    changed = [c.action_changed for c in cfs]
    colors = [DARK["red"] if ch else DARK["green"] for ch in changed]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=names, x=deltas, orientation="h",
        marker_color=colors, opacity=0.8,
        text=[f"{'CHANGED' if ch else 'STABLE'}" for ch in changed],
        textposition="auto",
    ))

    fig.update_layout(
        **LAYOUT_BASE,
        title=f"{report.ticker} — Counterfactual Sensitivity",
        xaxis_title="Confidence Change (%)",
        height=max(250, 45 * len(cfs) + 80), width=900,
    )

    return _make_chart("counterfactual", f"{report.ticker} Counterfactual", fig, 900, max(250, 45 * len(cfs) + 80))


# ══════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════

def _empty_chart(chart_type: str, title: str) -> ChartData:
    """Return an empty chart placeholder."""
    return ChartData(
        chart_id=str(uuid.uuid4()),
        chart_type=chart_type,
        title=title,
        base64_png="",
        width=0, height=0,
    )


def generate_all_charts(report: DecisionReport) -> list[ChartData]:
    """Generate all charts for a decision report. Call once at report creation."""
    generators = [
        chart_price_with_decisions,
        chart_equity_curve,
        chart_drawdown,
        chart_returns_distribution,
        chart_volatility_regime,
        chart_agent_agreement,
        chart_model_predictions,
        chart_risk_radar,
        chart_counterfactual_sensitivity,
    ]
    charts = []
    for gen in generators:
        try:
            chart = gen(report)
            if chart.base64_png:  # skip empty
                charts.append(chart)
        except Exception as e:
            logger.warning(f"Chart generation failed ({gen.__name__}): {e}")
    return charts
