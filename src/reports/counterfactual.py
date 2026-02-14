"""
Counterfactual Decision Analysis — "What-if" scenario reasoning.

Rule-based + simulation-based engine that answers:
  "How would the decision change if conditions were different?"

Scenarios:
  1. Volatility spike (+30%, +50%, +100%)
  2. Price breaks support / resistance
  3. Market crash (-10%, -20%)
  4. Sentiment flip (bullish → bearish, or vice versa)
  5. Model disagreement (majority flips)
  6. Rate shock (implied vol spike)
  7. Custom threshold breach

Each scenario produces a CounterfactualScenario with:
  - condition description
  - original vs changed action
  - confidence delta
  - risk impact assessment
"""

from __future__ import annotations

import logging
from typing import Any

from src.reports.snapshot import (
    CounterfactualScenario,
    DecisionReport,
    FrozenBlending,
)

logger = logging.getLogger(__name__)


def generate_counterfactuals(report: DecisionReport) -> list[CounterfactualScenario]:
    """Generate all counterfactual scenarios for a decision report."""
    scenarios: list[CounterfactualScenario] = []

    scenarios.append(_vol_spike(report, 0.30))
    scenarios.append(_vol_spike(report, 1.00))
    scenarios.append(_price_break_support(report))
    scenarios.append(_market_crash(report, -0.10))
    scenarios.append(_market_crash(report, -0.20))
    scenarios.append(_sentiment_flip(report))
    scenarios.append(_model_disagreement(report))
    scenarios.append(_risk_limit_breach(report))

    return [s for s in scenarios if s is not None]


# ── Scenario Generators ──────────────────────────────────────────

def _vol_spike(report: DecisionReport, spike_pct: float) -> CounterfactualScenario:
    """What happens if volatility spikes by X%?"""
    rm = report.risk_metrics
    current_vol = rm.annualized_volatility_pct if rm else 20.0
    new_vol = current_vol * (1 + spike_pct)

    original = report.action
    confidence = report.confidence

    # Decision rules: high vol reduces confidence, extreme vol forces HOLD
    if new_vol > 60:
        new_action = "HOLD" if original == "BUY" else original
        conf_delta = -0.30
        explanation = (
            f"Volatility would reach {new_vol:.0f}% (EXTREME regime). "
            f"Aggressive positions are too risky — action shifts to HOLD."
        )
    elif new_vol > 40:
        new_action = "HOLD" if original == "BUY" and confidence < 0.7 else original
        conf_delta = -0.15
        explanation = (
            f"Volatility would reach {new_vol:.0f}% (HIGH regime). "
            f"Confidence drops materially; only high-conviction buys survive."
        )
    else:
        new_action = original
        conf_delta = -0.05
        explanation = (
            f"Volatility would reach {new_vol:.0f}%, still within normal bounds. "
            f"Decision remains unchanged with minor confidence reduction."
        )

    return CounterfactualScenario(
        scenario_name=f"Volatility +{spike_pct:.0%}",
        condition=f"If annualized volatility increases by {spike_pct:.0%} (to {new_vol:.0f}%)",
        original_action=original,
        changed_action=new_action,
        action_changed=new_action != original,
        confidence_delta=conf_delta,
        explanation=explanation,
        risk_impact="INCREASED",
    )


def _price_break_support(report: DecisionReport) -> CounterfactualScenario:
    """What if price breaks below key support (52w low)?"""
    md = report.market_data
    if not md or not md.current_price or not md.low_52w:
        return CounterfactualScenario(
            scenario_name="Support Break",
            condition="Insufficient market data to evaluate support break",
            original_action=report.action,
            changed_action=report.action,
            action_changed=False,
            confidence_delta=0.0,
            explanation="Cannot evaluate — no market data available.",
            risk_impact="UNKNOWN",
        )
    current = md.current_price
    low = md.low_52w

    original = report.action
    distance_pct = ((current - low) / (current + 1e-8)) * 100

    if original == "BUY":
        new_action = "HOLD" if distance_pct < 15 else "SELL"
        conf_delta = -0.25
        explanation = (
            f"Breaking 52-week low (${low:.2f}) signals strong downtrend. "
            f"Buy thesis invalidated — shifts to {new_action}."
        )
    elif original == "HOLD":
        new_action = "SELL"
        conf_delta = -0.15
        explanation = (
            f"Breaking support at ${low:.2f} indicates weakness. "
            f"HOLD no longer justified — shifts to SELL."
        )
    else:
        new_action = "SELL"
        conf_delta = -0.05
        explanation = "Break below support confirms bearish bias. SELL maintained."

    return CounterfactualScenario(
        scenario_name="Support Break",
        condition=f"If price breaks below 52-week low (${low:.2f}, {distance_pct:.1f}% below current)",
        original_action=original,
        changed_action=new_action,
        action_changed=new_action != original,
        confidence_delta=conf_delta,
        explanation=explanation,
        risk_impact="INCREASED",
    )


def _market_crash(report: DecisionReport, crash_pct: float) -> CounterfactualScenario:
    """What if a broad market crash of X% occurs?"""
    original = report.action
    beta = report.risk_metrics.beta if report.risk_metrics else 1.0
    implied_loss = crash_pct * beta

    if original == "BUY":
        new_action = "HOLD" if crash_pct > -0.15 else "SELL"
        conf_delta = crash_pct * 1.5
    elif original == "HOLD":
        new_action = "SELL" if crash_pct <= -0.15 else "HOLD"
        conf_delta = crash_pct
    else:
        new_action = "SELL"
        conf_delta = crash_pct * 0.3

    explanation = (
        f"A {abs(crash_pct):.0%} market crash implies ~{abs(implied_loss):.1%} loss for this stock "
        f"(beta={beta:.2f}). "
        f"{'Position is too risky to maintain.' if new_action != original else 'Decision maintained with lower confidence.'}"
    )

    return CounterfactualScenario(
        scenario_name=f"Market Crash {crash_pct:.0%}",
        condition=f"If the broad market drops {abs(crash_pct):.0%} (implied stock loss: {abs(implied_loss):.1%})",
        original_action=original,
        changed_action=new_action,
        action_changed=new_action != original,
        confidence_delta=conf_delta,
        explanation=explanation,
        risk_impact="INCREASED",
    )


def _sentiment_flip(report: DecisionReport) -> CounterfactualScenario:
    """What if the overall sentiment flips (bullish↔bearish)?"""
    original = report.action

    # Count bulls vs bears
    bulls = sum(1 for a in report.agent_outputs if a.stance in ("BULLISH", "STRONG_BULLISH"))
    bears = sum(1 for a in report.agent_outputs if a.stance in ("BEARISH", "STRONG_BEARISH"))
    total = len(report.agent_outputs)

    if bulls > bears:
        # Currently bullish → flip to bearish
        if original == "BUY":
            new_action = "HOLD"
            conf_delta = -0.20
        else:
            new_action = "SELL"
            conf_delta = -0.15
        explanation = (
            f"If bullish agents ({bulls}/{total}) flipped to bearish, "
            f"consensus would shift dramatically. Action changes to {new_action}."
        )
    elif bears > bulls:
        # Currently bearish → flip to bullish
        if original == "SELL":
            new_action = "HOLD"
            conf_delta = 0.15
        else:
            new_action = "BUY"
            conf_delta = 0.20
        explanation = (
            f"If bearish agents ({bears}/{total}) flipped to bullish, "
            f"sentiment reversal would trigger a position change to {new_action}."
        )
    else:
        new_action = original
        conf_delta = -0.05
        explanation = "Agents are evenly split — a sentiment flip has marginal impact."

    return CounterfactualScenario(
        scenario_name="Sentiment Flip",
        condition="If the majority agent sentiment reversed (bullish↔bearish)",
        original_action=original,
        changed_action=new_action,
        action_changed=new_action != original,
        confidence_delta=conf_delta,
        explanation=explanation,
        risk_impact="INCREASED" if conf_delta < -0.1 else "UNCHANGED",
    )


def _model_disagreement(report: DecisionReport) -> CounterfactualScenario:
    """What if the ML model majority direction flipped?"""
    ml = report.ml_prediction
    original = report.action

    if not ml or not ml.model_predictions:
        return CounterfactualScenario(
            scenario_name="Model Disagreement",
            condition="If ML models disagreed with the current prediction",
            original_action=original, changed_action=original,
            action_changed=False, confidence_delta=0.0,
            explanation="No ML predictions available — scenario not applicable.",
            risk_impact="UNCHANGED",
        )

    directions = [m.get("direction", "FLAT") for m in ml.model_predictions]
    ups = sum(1 for d in directions if d == "UP")
    downs = sum(1 for d in directions if d == "DOWN")
    total = len(directions)

    if ups > downs:
        flip_target = "DOWN"
        impact = "bearish"
    else:
        flip_target = "UP"
        impact = "bullish"

    if original == "BUY" and flip_target == "DOWN":
        new_action = "HOLD"
        conf_delta = -0.20
    elif original == "SELL" and flip_target == "UP":
        new_action = "HOLD"
        conf_delta = 0.15
    else:
        new_action = original
        conf_delta = -0.05

    explanation = (
        f"If the ML majority ({max(ups, downs)}/{total}) flipped to {impact}, "
        f"the blended signal would weaken. Action: {original} → {new_action}."
    )

    return CounterfactualScenario(
        scenario_name="Model Disagreement",
        condition=f"If the ML model majority flipped to {impact} ({flip_target})",
        original_action=original, changed_action=new_action,
        action_changed=new_action != original,
        confidence_delta=conf_delta,
        explanation=explanation,
        risk_impact="INCREASED" if conf_delta < -0.1 else "UNCHANGED",
    )


def _risk_limit_breach(report: DecisionReport) -> CounterfactualScenario:
    """What if a critical risk limit is breached?"""
    rm = report.risk_metrics
    original = report.action

    if not rm:
        return CounterfactualScenario(
            scenario_name="Risk Limit Breach",
            condition="If a critical risk limit is breached",
            original_action=original, changed_action="HOLD",
            action_changed=original != "HOLD",
            confidence_delta=-0.25,
            explanation="No risk data — assuming worst case HOLD.",
            risk_impact="INCREASED",
        )

    # Simulate: VaR exceeds 5% AND drawdown exceeds 20%
    new_action = "HOLD" if original == "BUY" else "SELL" if original == "HOLD" else "SELL"
    conf_delta = -0.30
    explanation = (
        f"If VaR exceeded 5% (currently {rm.var_95_pct:.2f}%) AND drawdown exceeded 20% "
        f"(currently {rm.current_drawdown_pct:.1f}%), risk governance would force "
        f"positions closed. Action: {original} → {new_action}."
    )

    return CounterfactualScenario(
        scenario_name="Risk Limit Breach",
        condition="If VaR > 5% AND current drawdown > 20% simultaneously",
        original_action=original,
        changed_action=new_action,
        action_changed=new_action != original,
        confidence_delta=conf_delta,
        explanation=explanation,
        risk_impact="INCREASED",
    )
