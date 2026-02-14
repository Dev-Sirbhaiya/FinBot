"""
Chart Generator - Creates Plotly charts for output embedding in memos and frontend.
"""

from __future__ import annotations

import base64
import io
import logging
from typing import Any, Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data.schemas import EnsemblePrediction, ValidationResult

logger = logging.getLogger(__name__)


class ChartGenerator:
    """Generates static and interactive charts for analysis output."""

    def __init__(self, width: int = 1000, height: int = 600):
        self.width = width
        self.height = height
        self.theme = {
            "bg": "#ffffff",
            "grid": "#e2e8f0",
            "text": "#2d3748",
            "green": "#27ae60",
            "red": "#e74c3c",
            "blue": "#3498db",
            "orange": "#f39c12",
            "purple": "#9b59b6",
        }

    def generate_prediction_comparison_chart(
        self,
        prediction: EnsemblePrediction,
    ) -> str:
        """Bar chart comparing model predictions. Returns base64 PNG."""
        models = prediction.model_predictions
        if not models:
            return ""

        names = [m.model_name for m in models]
        magnitudes = [m.magnitude for m in models]
        confidences = [m.confidence for m in models]
        bar_colors = [
            self.theme["green"] if m > 0 else self.theme["red"]
            for m in magnitudes
        ]

        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=("Predicted Return (%)", "Model Confidence"),
            vertical_spacing=0.15,
            row_heights=[0.6, 0.4],
        )

        fig.add_trace(go.Bar(
            x=names, y=magnitudes, marker_color=bar_colors,
            name="Magnitude", showlegend=False,
        ), row=1, col=1)

        # Ensemble line
        fig.add_hline(
            y=prediction.ensemble_magnitude, row=1, col=1,
            line_dash="dash", line_color=self.theme["blue"],
            annotation_text=f"Ensemble: {prediction.ensemble_magnitude:.2f}%",
        )

        fig.add_trace(go.Bar(
            x=names, y=confidences,
            marker_color=self.theme["blue"], opacity=0.7,
            name="Confidence", showlegend=False,
        ), row=2, col=1)

        fig.update_layout(
            title=f"ML Model Predictions - {prediction.ticker}",
            height=self.height,
            width=self.width,
            plot_bgcolor=self.theme["bg"],
            font=dict(color=self.theme["text"]),
        )

        return self._fig_to_base64(fig)

    def generate_rl_portfolio_chart(
        self,
        validation: ValidationResult,
    ) -> str:
        """Line chart of RL agent portfolio value over time. Returns base64 PNG."""
        if not validation.trade_log:
            return ""

        _action_to_num = {"BUY": 1, "SELL": -1, "HOLD": 0}
        steps = [t.step for t in validation.trade_log]
        portfolio_values = [t.portfolio_value for t in validation.trade_log]
        positions = [_action_to_num.get(str(t.action).upper(), 0) for t in validation.trade_log]
        prices = [t.price for t in validation.trade_log]

        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=("Portfolio Value ($)", "Price", "Position"),
            vertical_spacing=0.08,
            row_heights=[0.45, 0.3, 0.25],
            shared_xaxes=True,
        )

        fig.add_trace(go.Scatter(
            x=steps, y=portfolio_values,
            mode="lines", name="Portfolio",
            line=dict(color=self.theme["blue"], width=2),
            fill="tozeroy", fillcolor="rgba(52,152,219,0.1)",
        ), row=1, col=1)

        # Initial balance reference
        if portfolio_values:
            fig.add_hline(
                y=portfolio_values[0], row=1, col=1,
                line_dash="dot", line_color=self.theme["grid"],
                annotation_text="Initial",
            )

        fig.add_trace(go.Scatter(
            x=steps, y=prices,
            mode="lines", name="Price",
            line=dict(color=self.theme["text"], width=1.5),
        ), row=2, col=1)

        # Position as colored bars
        pos_colors = [
            self.theme["green"] if p > 0 else self.theme["red"] if p < 0 else self.theme["grid"]
            for p in positions
        ]
        fig.add_trace(go.Bar(
            x=steps, y=positions, marker_color=pos_colors,
            name="Position", showlegend=False,
        ), row=3, col=1)

        fig.update_layout(
            title=f"RL Paper Trading - {validation.ticker}",
            height=self.height + 100,
            width=self.width,
            plot_bgcolor=self.theme["bg"],
            font=dict(color=self.theme["text"]),
            showlegend=False,
        )

        return self._fig_to_base64(fig)

    def generate_agent_stance_chart(
        self,
        agent_analyses: list[dict[str, Any]],
    ) -> str:
        """Polar/radar chart of agent stances and confidences. Returns base64 PNG."""
        if not agent_analyses:
            return ""

        stance_to_score = {
            "STRONG_BULLISH": 2, "BULLISH": 1, "NEUTRAL": 0,
            "BEARISH": -1, "STRONG_BEARISH": -2,
        }

        names = [a.get("display_name", a.get("agent_name", "")) for a in agent_analyses]
        stances = [stance_to_score.get(a.get("stance", "NEUTRAL"), 0) for a in agent_analyses]
        confidences = [a.get("confidence", 0.5) for a in agent_analyses]

        fig = go.Figure()

        # Stance bars
        bar_colors = [
            self.theme["green"] if s > 0 else self.theme["red"] if s < 0 else self.theme["orange"]
            for s in stances
        ]

        fig.add_trace(go.Bar(
            x=names, y=stances,
            marker_color=bar_colors, opacity=0.8,
            name="Stance Score",
        ))

        # Confidence overlay
        fig.add_trace(go.Scatter(
            x=names, y=[c * 2 for c in confidences],
            mode="markers+lines",
            marker=dict(size=12, color=self.theme["blue"]),
            line=dict(dash="dot", color=self.theme["blue"]),
            name="Confidence (scaled)",
            yaxis="y2",
        ))

        fig.update_layout(
            title="Agent Stances & Confidence",
            yaxis=dict(
                title="Stance (-2=Strong Bear, +2=Strong Bull)",
                range=[-2.5, 2.5],
            ),
            yaxis2=dict(
                title="Confidence",
                overlaying="y", side="right",
                range=[0, 2.5],
            ),
            height=400,
            width=self.width,
            plot_bgcolor=self.theme["bg"],
            font=dict(color=self.theme["text"]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )

        return self._fig_to_base64(fig)

    def generate_vote_breakdown_chart(
        self,
        vote_breakdown: dict[str, float],
    ) -> str:
        """Pie chart of debate vote breakdown. Returns base64 PNG."""
        labels = list(vote_breakdown.keys())
        values = list(vote_breakdown.values())
        color_map = {
            "BUY": self.theme["green"],
            "HOLD": self.theme["orange"],
            "SELL": self.theme["red"],
        }
        pie_colors = [color_map.get(l, self.theme["blue"]) for l in labels]

        fig = go.Figure(data=[go.Pie(
            labels=labels, values=values,
            marker=dict(colors=pie_colors),
            textinfo="label+percent",
            hole=0.4,
        )])

        fig.update_layout(
            title="Debate Vote Breakdown",
            height=350,
            width=450,
            font=dict(color=self.theme["text"]),
        )

        return self._fig_to_base64(fig)

    def _fig_to_base64(self, fig: go.Figure) -> str:
        """Convert a Plotly figure to base64-encoded PNG."""
        try:
            img_bytes = fig.to_image(format="png", scale=2)
            return base64.b64encode(img_bytes).decode("utf-8")
        except Exception as e:
            logger.warning(f"Chart rendering failed (kaleido may not be installed): {e}")
            # Fallback: return empty string
            return ""
        finally:
            # M19: Release figure memory after rendering
            fig.data = []
            fig.layout = {}

    def fig_to_html(self, fig: go.Figure) -> str:
        """Convert Plotly figure to embeddable HTML div."""
        return fig.to_html(full_html=False, include_plotlyjs="cdn")
