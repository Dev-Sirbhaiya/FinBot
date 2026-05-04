"""
Report Chart Generator — Finance-grade charts for decision reports.

Uses matplotlib (Agg backend) — no browser/kaleido/Chrome required.
All charts are static PNGs (base64) generated in-process.

Charts generated:
  1. Price chart with decision markers (buy/sell/hold)
  2. Equity curve from paper trading
  3. Drawdown curve
  4. Returns distribution histogram
  5. Volatility / regime indicator panel
  6. Agent agreement panel
  7. Model prediction comparison
  8. Risk metrics radar
  9. Counterfactual sensitivity bars
"""

from __future__ import annotations

import base64
import io
import logging
import uuid
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from src.reports.snapshot import ChartData, DecisionReport

logger = logging.getLogger(__name__)

# ── Dark theme ────────────────────────────────────────────────────

BG      = "#181b24"
AX      = "#0f1117"
GRID    = "#2a2e3a"
TEXT    = "#c9cdd5"
MUTED   = "#6b7280"
GREEN   = "#22c55e"
RED     = "#ef4444"
BLUE    = "#3b82f6"
ORANGE  = "#f59e0b"
PURPLE  = "#a855f7"
CYAN    = "#06b6d4"

_RC = {
    "figure.facecolor": BG,
    "axes.facecolor": AX,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "text.color": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "legend.facecolor": BG,
    "legend.edgecolor": GRID,
    "legend.labelcolor": TEXT,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
}


def _fig_to_b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def _make_chart(chart_type: str, title: str, b64: str, w: int = 1000, h: int = 450) -> ChartData:
    return ChartData(
        chart_id=str(uuid.uuid4()),
        chart_type=chart_type,
        title=title,
        base64_png=b64,
        width=w,
        height=h,
    )


def _empty_chart(chart_type: str, title: str) -> ChartData:
    return ChartData(
        chart_id=str(uuid.uuid4()),
        chart_type=chart_type,
        title=title,
        base64_png="",
        width=0,
        height=0,
    )


def _xtick_sparse(ax, labels: list[str], max_ticks: int = 8) -> None:
    """Show evenly-spaced x-tick labels to avoid crowding."""
    n = len(labels)
    if n == 0:
        return
    step = max(1, n // max_ticks)
    idx = list(range(0, n, step))
    ax.set_xticks(idx)
    ax.set_xticklabels([labels[i] for i in idx], rotation=30, ha="right", fontsize=7)


# ══════════════════════════════════════════════════════════════════
# CHART 1 — Price with Decision Markers
# ══════════════════════════════════════════════════════════════════

def chart_price_with_decisions(report: DecisionReport) -> ChartData:
    md = report.market_data
    if not md or not md.prices_60d:
        return _empty_chart("price_decisions", "Price (no data)")

    prices = md.prices_60d
    dates  = md.dates_60d if md.dates_60d else [str(i) for i in range(len(prices))]
    xs     = list(range(len(prices)))

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(10, 4.5))

        ax.plot(xs, prices, color=BLUE, linewidth=1.8, label="Close")
        ax.fill_between(xs, prices, alpha=0.08, color=BLUE)

        if len(prices) >= 20:
            sma = [float(np.mean(prices[max(0, i - 19):i + 1])) for i in range(len(prices))]
            ax.plot(xs, sma, color=ORANGE, linewidth=1.0, linestyle="--", label="SMA 20")

        # Decision marker
        mc = GREEN if report.action == "BUY" else RED if report.action == "SELL" else ORANGE
        mk = "^" if report.action == "BUY" else "v" if report.action == "SELL" else "D"
        ax.scatter([xs[-1]], [prices[-1]], color=mc, marker=mk, s=120, zorder=5,
                   label=f"{report.action} ({report.confidence:.0%})")

        # 52-week bands
        if md.high_52w > 0:
            ax.axhline(md.high_52w, color=GREEN, linewidth=0.8, linestyle="--", alpha=0.5, label="52w High")
        if md.low_52w > 0:
            ax.axhline(md.low_52w, color=RED, linewidth=0.8, linestyle="--", alpha=0.5, label="52w Low")

        ax.set_title(f"{report.ticker} — Price & Decision")
        ax.set_ylabel("Price ($)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
        _xtick_sparse(ax, dates)

    return _make_chart("price_decisions", f"{report.ticker} Price & Decision", _fig_to_b64(fig), 1000, 450)


# ══════════════════════════════════════════════════════════════════
# CHART 2 — Equity Curve
# ══════════════════════════════════════════════════════════════════

def chart_equity_curve(report: DecisionReport) -> ChartData:
    rl = report.rl_validation
    if not rl or not rl.trade_log:
        return _empty_chart("equity_curve", "Equity Curve (no trade data)")

    steps  = [t.get("step", i) for i, t in enumerate(rl.trade_log)]
    values = [t.get("portfolio_value", 100_000) for t in rl.trade_log]
    init   = values[0] if values else 100_000

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(steps, values, color=CYAN, linewidth=1.8, label="Portfolio Value")
        ax.fill_between(steps, values, init,
                        where=[v >= init for v in values], alpha=0.12, color=GREEN)
        ax.fill_between(steps, values, init,
                        where=[v < init for v in values], alpha=0.12, color=RED)
        ax.axhline(init, color=MUTED, linewidth=0.8, linestyle=":", label=f"Initial ${init:,.0f}")
        ax.set_title(f"{report.ticker} — Paper Trading Equity Curve")
        ax.set_ylabel("Portfolio Value ($)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    return _make_chart("equity_curve", f"{report.ticker} Equity Curve", _fig_to_b64(fig), 1000, 400)


# ══════════════════════════════════════════════════════════════════
# CHART 3 — Drawdown
# ══════════════════════════════════════════════════════════════════

def chart_drawdown(report: DecisionReport) -> ChartData:
    md = report.market_data
    if not md or not md.prices_60d:
        return _empty_chart("drawdown", "Drawdown (no data)")

    prices      = np.array(md.prices_60d)
    dates       = md.dates_60d if md.dates_60d else [str(i) for i in range(len(prices))]
    xs          = list(range(len(prices)))
    running_max = np.maximum.accumulate(prices)
    drawdown    = (prices - running_max) / running_max * 100

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(xs, drawdown, color=RED, linewidth=1.5, label="Drawdown %")
        ax.fill_between(xs, drawdown, 0, alpha=0.2, color=RED)
        ax.axhline(-5,  color=ORANGE, linewidth=0.7, linestyle=":", alpha=0.7, label="-5%")
        ax.axhline(-10, color=RED,    linewidth=0.7, linestyle=":", alpha=0.7, label="-10%")
        ax.set_title(f"{report.ticker} — Drawdown from Peak")
        ax.set_ylabel("Drawdown (%)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
        _xtick_sparse(ax, dates)

    return _make_chart("drawdown", f"{report.ticker} Drawdown", _fig_to_b64(fig), 1000, 350)


# ══════════════════════════════════════════════════════════════════
# CHART 4 — Returns Distribution
# ══════════════════════════════════════════════════════════════════

def chart_returns_distribution(report: DecisionReport) -> ChartData:
    md = report.market_data
    if not md or not md.daily_returns_60d or len(md.daily_returns_60d) < 5:
        return _empty_chart("returns_dist", "Returns Distribution (no data)")

    returns = np.array(md.daily_returns_60d) * 100
    var95   = float(np.percentile(returns, 5))
    var99   = float(np.percentile(returns, 1))
    mean_r  = float(np.mean(returns))

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(10, 3.8))
        ax.hist(returns, bins=30, color=BLUE, alpha=0.7, label="Daily Returns")
        ax.axvline(mean_r, color=CYAN,   linewidth=1.2, linestyle="--", label=f"Mean {mean_r:.2f}%")
        ax.axvline(var95,  color=ORANGE, linewidth=1.2, linestyle=":",  label=f"VaR 95%: {var95:.2f}%")
        ax.axvline(var99,  color=RED,    linewidth=1.2, linestyle=":",  label=f"VaR 99%: {var99:.2f}%")
        ax.set_title(f"{report.ticker} — Daily Returns Distribution (60d)")
        ax.set_xlabel("Daily Return (%)")
        ax.set_ylabel("Frequency")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    return _make_chart("returns_dist", f"{report.ticker} Returns Distribution", _fig_to_b64(fig), 1000, 380)


# ══════════════════════════════════════════════════════════════════
# CHART 5 — Volatility / Regime
# ══════════════════════════════════════════════════════════════════

def chart_volatility_regime(report: DecisionReport) -> ChartData:
    md = report.market_data
    if not md or not md.daily_returns_60d or len(md.daily_returns_60d) < 20:
        return _empty_chart("volatility_regime", "Volatility Regime (no data)")

    returns = np.array(md.daily_returns_60d)
    dates   = md.dates_60d[-len(returns):] if md.dates_60d else [str(i) for i in range(len(returns))]
    xs      = list(range(len(returns)))

    def rolling_vol(r, w):
        return [float(np.std(r[max(0, i - w + 1):i + 1]) * np.sqrt(252) * 100) for i in range(len(r))]

    vol10 = rolling_vol(returns, 10)
    vol20 = rolling_vol(returns, 20)

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(10, 3.8))
        ax.axhspan(0,  15, alpha=0.05, color=GREEN,  label="LOW")
        ax.axhspan(15, 25, alpha=0.05, color=ORANGE, label="NORMAL")
        ax.axhspan(25, 40, alpha=0.05, color=RED,    label="HIGH")
        ax.axhspan(40, 80, alpha=0.08, color=RED,    label="EXTREME")
        ax.plot(xs, vol10, color=ORANGE, linewidth=1.2, label="10d Vol (ann.)")
        ax.plot(xs, vol20, color=RED,    linewidth=1.8, label="20d Vol (ann.)")
        current = vol20[-1] if vol20 else 0
        regime  = "LOW" if current < 15 else "NORMAL" if current < 25 else "HIGH" if current < 40 else "EXTREME"
        ax.set_title(f"{report.ticker} — Volatility & Regime  [{regime} {current:.1f}%]")
        ax.set_ylabel("Annualized Volatility (%)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")
        _xtick_sparse(ax, dates)

    return _make_chart("volatility_regime", f"{report.ticker} Volatility Regime", _fig_to_b64(fig), 1000, 380)


# ══════════════════════════════════════════════════════════════════
# CHART 6 — Agent Agreement
# ══════════════════════════════════════════════════════════════════

def chart_agent_agreement(report: DecisionReport) -> ChartData:
    agents = report.agent_outputs
    if not agents:
        return _empty_chart("agent_agreement", "Agent Agreement (no data)")

    stance_map = {"STRONG_BULLISH": 2, "BULLISH": 1, "NEUTRAL": 0, "BEARISH": -1, "STRONG_BEARISH": -2}
    names   = [a.display_name for a in agents]
    stances = [stance_map.get(a.stance, 0) for a in agents]
    confs   = [a.confidence for a in agents]
    colors  = [GREEN if s > 0 else RED if s < 0 else ORANGE for s in stances]

    h = max(3.0, 0.5 * len(agents) + 1.5)
    with plt.rc_context(_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, h))
        ys = list(range(len(names)))

        ax1.barh(ys, stances, color=colors, alpha=0.8)
        ax1.set_yticks(ys)
        ax1.set_yticklabels(names, fontsize=8)
        ax1.set_xlim(-2.5, 2.5)
        ax1.axvline(0, color=MUTED, linewidth=0.8)
        ax1.set_title("Stance")
        ax1.grid(True, axis="x", alpha=0.3)

        ax2.barh(ys, confs, color=BLUE, alpha=0.7)
        ax2.set_yticks(ys)
        ax2.set_yticklabels([])
        ax2.set_xlim(0, 1)
        ax2.set_title("Confidence")
        ax2.grid(True, axis="x", alpha=0.3)

        fig.suptitle(f"{report.ticker} — Agent Agreement", y=1.02)

    return _make_chart("agent_agreement", f"{report.ticker} Agent Agreement", _fig_to_b64(fig), 900, int(h * 100))


# ══════════════════════════════════════════════════════════════════
# CHART 7 — Model Prediction Comparison
# ══════════════════════════════════════════════════════════════════

def chart_model_predictions(report: DecisionReport) -> ChartData:
    ml = report.ml_prediction
    if not ml or not ml.model_predictions:
        return _empty_chart("model_predictions", "Model Predictions (no data)")

    names  = [m.get("name", f"M{i}") for i, m in enumerate(ml.model_predictions)]
    mags   = [m.get("magnitude", 0) for m in ml.model_predictions]
    confs  = [m.get("confidence", 0) for m in ml.model_predictions]
    colors = [GREEN if m > 0 else RED for m in mags]

    with plt.rc_context(_RC):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 4.5), gridspec_kw={"height_ratios": [0.6, 0.4]})

        xs = list(range(len(names)))
        ax1.bar(xs, mags, color=colors, alpha=0.8)
        ax1.axhline(ml.ensemble_magnitude, color=CYAN, linewidth=1.2, linestyle="--",
                    label=f"Ensemble: {ml.ensemble_magnitude:.2f}%")
        ax1.set_xticks(xs)
        ax1.set_xticklabels(names, fontsize=8)
        ax1.set_ylabel("Predicted Return (%)")
        ax1.legend(fontsize=7)
        ax1.grid(True, axis="y", alpha=0.3)

        ax2.bar(xs, confs, color=BLUE, alpha=0.7)
        ax2.set_xticks(xs)
        ax2.set_xticklabels(names, fontsize=8)
        ax2.set_ylabel("Confidence")
        ax2.set_ylim(0, 1)
        ax2.grid(True, axis="y", alpha=0.3)

        fig.suptitle(f"{report.ticker} — ML Model Predictions")

    return _make_chart("model_predictions", f"{report.ticker} Model Predictions", _fig_to_b64(fig), 900, 450)


# ══════════════════════════════════════════════════════════════════
# CHART 8 — Risk Radar
# ══════════════════════════════════════════════════════════════════

def chart_risk_radar(report: DecisionReport) -> ChartData:
    rm = report.risk_metrics
    if not rm:
        return _empty_chart("risk_radar", "Risk Radar (no data)")

    categories = ["VaR 95%", "Volatility", "Drawdown", "Beta", "Risk Score"]
    values = [
        min(100, rm.var_95_pct * 20),
        min(100, rm.annualized_volatility_pct * 2),
        min(100, abs(rm.max_drawdown_pct) * 3),
        min(100, rm.beta * 33),
        rm.risk_score,
    ]
    values_closed = values + [values[0]]
    N = len(categories)
    angles = [n / N * 2 * np.pi for n in range(N)] + [0]

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(5, 5), subplot_kw={"projection": "polar"})
        ax.set_facecolor(AX)
        fig.patch.set_facecolor(BG)

        ax.plot(angles, values_closed, color=RED, linewidth=1.8)
        ax.fill(angles, values_closed, color=RED, alpha=0.15)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=8, color=TEXT)
        ax.set_ylim(0, 100)
        ax.yaxis.set_tick_params(colors=MUTED)
        ax.grid(color=GRID, linewidth=0.5)
        ax.set_title(f"{report.ticker} — Risk Profile", pad=15)

    return _make_chart("risk_radar", f"{report.ticker} Risk Radar", _fig_to_b64(fig), 500, 500)


# ══════════════════════════════════════════════════════════════════
# CHART 9 — Counterfactual Sensitivity
# ══════════════════════════════════════════════════════════════════

def chart_counterfactual_sensitivity(report: DecisionReport) -> ChartData:
    cfs = report.counterfactuals
    if not cfs:
        return _empty_chart("counterfactual", "Counterfactual (no scenarios)")

    names   = [c.scenario_name for c in cfs]
    deltas  = [c.confidence_delta * 100 for c in cfs]
    changed = [c.action_changed for c in cfs]
    colors  = [RED if ch else GREEN for ch in changed]

    h = max(3.0, 0.45 * len(cfs) + 1.5)
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(9, h))
        ys = list(range(len(names)))
        ax.barh(ys, deltas, color=colors, alpha=0.8)
        ax.set_yticks(ys)
        ax.set_yticklabels(names, fontsize=8)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_xlabel("Confidence Change (%)")
        ax.set_title(f"{report.ticker} — Counterfactual Sensitivity")
        ax.grid(True, axis="x", alpha=0.3)

        patches = [
            mpatches.Patch(color=RED,   label="Action changed"),
            mpatches.Patch(color=GREEN, label="Stable"),
        ]
        ax.legend(handles=patches, fontsize=7, loc="lower right")

    return _make_chart("counterfactual", f"{report.ticker} Counterfactual", _fig_to_b64(fig), 900, int(h * 100))


# ══════════════════════════════════════════════════════════════════
# Entry Point
# ══════════════════════════════════════════════════════════════════

def generate_all_charts(report: DecisionReport) -> list[ChartData]:
    """Generate all charts. Uses matplotlib — no browser/kaleido required."""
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
            if chart.base64_png:
                charts.append(chart)
        except Exception as e:
            logger.warning("Chart generation failed (%s): %s", gen.__name__, e)
    return charts
