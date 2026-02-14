"use client";

import { useEffect, useRef } from "react";

interface PriceComparisonChartProps {
  ticker: string;
  currentPrice?: number;
  predictedMagnitude?: number; // % change predicted
  predictedDirection?: string;
  predictionHorizon?: number; // days
  tradeLog?: {
    step: number;
    price: number;
    portfolio_value: number;
    action: number;
    daily_return: number;
  }[];
}

export default function PriceComparisonChart({
  ticker,
  currentPrice,
  predictedMagnitude,
  predictedDirection,
  predictionHorizon = 5,
  tradeLog,
}: PriceComparisonChartProps) {
  const chartRef = useRef<HTMLDivElement>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const plotlyRef = useRef<any>(null);

  useEffect(() => {
    let cancelled = false;
    const node = chartRef.current;

    // Dynamically import Plotly (basic dist for smaller bundle)
    import("plotly.js-basic-dist-min").then((Plotly) => {
      if (cancelled || !node) return;
      plotlyRef.current = Plotly;

      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const traces: any[] = [];

      // If we have a trade log, plot the RL price path
      if (tradeLog && tradeLog.length > 0) {
        const steps = tradeLog.map((t) => t.step);
        const prices = tradeLog.map((t) => t.price);
        const portfolioValues = tradeLog.map((t) => t.portfolio_value);

        // Price line
        traces.push({
          x: steps,
          y: prices,
          type: "scatter",
          mode: "lines",
          name: "Market Price",
          line: { color: "#60a5fa", width: 2 },
          yaxis: "y",
        });

        // Portfolio value on secondary axis
        traces.push({
          x: steps,
          y: portfolioValues,
          type: "scatter",
          mode: "lines",
          name: "Portfolio Value",
          line: { color: "#34d399", width: 2, dash: "dot" },
          yaxis: "y2",
        });

        // Buy/sell markers
        const buySteps = tradeLog.filter((t) => t.action > 0.1);
        const sellSteps = tradeLog.filter((t) => t.action < -0.1);

        if (buySteps.length > 0) {
          traces.push({
            x: buySteps.map((t) => t.step),
            y: buySteps.map((t) => t.price),
            type: "scatter",
            mode: "markers",
            name: "Buy Signal",
            marker: { color: "#22c55e", symbol: "triangle-up", size: 10 },
            yaxis: "y",
          });
        }
        if (sellSteps.length > 0) {
          traces.push({
            x: sellSteps.map((t) => t.step),
            y: sellSteps.map((t) => t.price),
            type: "scatter",
            mode: "markers",
            name: "Sell Signal",
            marker: { color: "#ef4444", symbol: "triangle-down", size: 10 },
            yaxis: "y",
          });
        }
      }

      // If we have a current price and prediction, add a projection line
      if (currentPrice && predictedMagnitude != null) {
        const predictedPrice =
          currentPrice * (1 + predictedMagnitude / 100);
        const hasTradeLog = tradeLog && tradeLog.length > 0;
        const lastStep = hasTradeLog
          ? tradeLog[tradeLog.length - 1].step
          : 0;

        traces.push({
          x: [lastStep, lastStep + predictionHorizon],
          y: [currentPrice, predictedPrice],
          type: "scatter",
          mode: "lines+markers",
          name: `ML Prediction (${predictionHorizon}d)`,
          line: {
            color: predictedDirection === "UP" ? "#22c55e" : "#ef4444",
            width: 3,
            dash: "dash",
          },
          marker: { size: 8 },
          yaxis: "y",
        });

        // Confidence band (±prediction std)
        const band = Math.abs(predictedMagnitude) * 0.5; // rough band
        traces.push({
          x: [
            lastStep,
            lastStep + predictionHorizon,
            lastStep + predictionHorizon,
            lastStep,
          ],
          y: [
            currentPrice,
            currentPrice * (1 + (predictedMagnitude + band) / 100),
            currentPrice * (1 + (predictedMagnitude - band) / 100),
            currentPrice,
          ],
          fill: "toself",
          fillcolor:
            predictedDirection === "UP"
              ? "rgba(34,197,94,0.1)"
              : "rgba(239,68,68,0.1)",
          line: { color: "transparent" },
          type: "scatter",
          name: "Prediction Range",
          showlegend: false,
          yaxis: "y",
        });
      }

      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const layout: any = {
        title: {
          text: `${ticker} — Price vs Prediction`,
          font: { color: "#e2e8f0", size: 16 },
        },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
        font: { color: "#94a3b8" },
        xaxis: {
          title: tradeLog ? "Step" : "Time",
          gridcolor: "rgba(148, 163, 184, 0.1)",
          zeroline: false,
        },
        yaxis: {
          title: "Price ($)",
          gridcolor: "rgba(148, 163, 184, 0.1)",
          zeroline: false,
          side: "left",
        },
        yaxis2: {
          title: "Portfolio ($)",
          overlaying: "y",
          side: "right",
          gridcolor: "rgba(148, 163, 184, 0.05)",
          zeroline: false,
        },
        legend: {
          x: 0,
          y: 1.12,
          orientation: "h",
          font: { size: 11 },
        },
        margin: { t: 60, r: 60, b: 50, l: 60 },
        hovermode: "x unified",
      };

      Plotly.newPlot(node, traces, layout, {
        responsive: true,
        displayModeBar: false,
      });
    });

    return () => {
      cancelled = true;
      if (node && plotlyRef.current) {
        try {
          plotlyRef.current.purge(node);
        } catch {
          // safe to ignore if Plotly wasn't fully initialized
        }
      }
    };
  }, [
    ticker,
    currentPrice,
    predictedMagnitude,
    predictedDirection,
    predictionHorizon,
    tradeLog,
  ]);

  // Show a fallback if no data at all
  const hasData =
    (tradeLog && tradeLog.length > 0) ||
    (currentPrice && predictedMagnitude != null);

  if (!hasData) {
    return (
      <div className="card text-center py-8">
        <p className="text-[var(--text-secondary)]">
          No price data available for chart visualization.
        </p>
      </div>
    );
  }

  return (
    <div className="card">
      <div ref={chartRef} style={{ width: "100%", height: 400 }} />
      <div className="flex items-center justify-between text-xs text-[var(--text-secondary)] mt-2 px-2">
        <span>
          {currentPrice
            ? `Current: $${currentPrice.toFixed(2)}`
            : ""}
        </span>
        {predictedMagnitude != null && (
          <span
            className={
              predictedDirection === "UP" ? "text-green-400" : "text-red-400"
            }
          >
            Predicted: {predictedMagnitude > 0 ? "+" : ""}
            {predictedMagnitude.toFixed(2)}% over {predictionHorizon} days
          </span>
        )}
      </div>
    </div>
  );
}
