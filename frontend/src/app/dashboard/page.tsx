"use client";

import { useState, useEffect, useCallback } from "react";
import dynamic from "next/dynamic";
import MetricCard from "@/components/MetricCard";

const PlotlyChart = dynamic(() => import("@/components/PlotlyChart"), {
  ssr: false,
  loading: () => <div className="chart-skeleton" />,
});

// ── Types ─────────────────────────────────────────────────────────

interface SectorReturn {
  sector: string;
  etf: string;
  total_return_pct: number;
  sharpe_ratio: number;
  volatility_pct: number;
  max_drawdown_pct: number;
}

interface TickerSummary {
  ticker: string;
  long_name: string;
  sector: string;
  geography: string;
  total_return_pct: number;
  annualized_return_pct: number;
  sharpe_ratio: number;
  max_drawdown_pct: number;
  volatility_pct: number;
  win_rate_pct: number;
}

interface FeatureDriver {
  feature: string;
  pearson_correlation: number;
  direction: string;
}

// ── Default watchlist ─────────────────────────────────────────────

const DEFAULT_TICKERS = "AAPL,MSFT,GOOGL,AMZN,NVDA,TSLA,META,JPM,BRK-B,SPY";
const API = process.env.NEXT_PUBLIC_API_URL || "/api/v1";

async function fetchAnalytics<T>(path: string): Promise<T | null> {
  try {
    const res = await fetch(`${API}${path}`);
    if (!res.ok) return null;
    return res.json();
  } catch {
    return null;
  }
}

// ── Colour helpers ────────────────────────────────────────────────

function returnColor(value: number): string {
  return value >= 0 ? "#22c55e" : "#ef4444";
}

function barColors(values: number[]): string[] {
  return values.map((v) => (v >= 0 ? "#22c55e" : "#ef4444"));
}

// ── Main Page ─────────────────────────────────────────────────────

export default function DashboardPage() {
  const [period, setPeriod] = useState("1y");
  const [tickers, setTickers] = useState(DEFAULT_TICKERS);
  const [loading, setLoading] = useState(false);

  const [sectorData, setSectorData] = useState<SectorReturn[]>([]);
  const [tickerData, setTickerData] = useState<TickerSummary[]>([]);
  const [featureDrivers, setFeatureDrivers] = useState<FeatureDriver[]>([]);
  const [correlationMatrix, setCorrelationMatrix] = useState<{
    tickers: string[];
    matrix: number[][];
  } | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      const [sectors, comparison, features, heatmap] = await Promise.all([
        fetchAnalytics<{ sectors: SectorReturn[] }>(
          `/analytics/sectors/returns?period=${period}`
        ),
        fetchAnalytics<{ summaries: TickerSummary[] }>(
          `/analytics/tickers/compare?tickers=${encodeURIComponent(tickers)}&period=${period}`
        ),
        fetchAnalytics<{ top_drivers: FeatureDriver[] }>(
          `/analytics/AAPL/features?period=${period}&top_n=15`
        ),
        fetchAnalytics<{ tickers: string[]; matrix: number[][] }>(
          `/analytics/market/heatmap?tickers=${encodeURIComponent(tickers)}&period=${period}`
        ),
      ]);

      if (sectors) setSectorData(sectors.sectors || []);
      if (comparison) setTickerData(comparison.summaries || []);
      if (features) setFeatureDrivers(features.top_drivers || []);
      if (heatmap) setCorrelationMatrix(heatmap);
    } finally {
      setLoading(false);
    }
  }, [period, tickers]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  // ── Portfolio metrics (computed from ticker data) ─────────────
  const avgReturn =
    tickerData.length > 0
      ? tickerData.reduce((s, t) => s + t.annualized_return_pct, 0) / tickerData.length
      : 0;
  const avgSharpe =
    tickerData.length > 0
      ? tickerData.reduce((s, t) => s + t.sharpe_ratio, 0) / tickerData.length
      : 0;
  const avgDrawdown =
    tickerData.length > 0
      ? tickerData.reduce((s, t) => s + t.max_drawdown_pct, 0) / tickerData.length
      : 0;
  const bestTicker = tickerData[0] || null;
  const worstTicker = tickerData[tickerData.length - 1] || null;

  // ── Chart data ────────────────────────────────────────────────

  const assetReturnChart = [
    {
      type: "bar",
      x: tickerData.map((t) => t.ticker),
      y: tickerData.map((t) => t.annualized_return_pct),
      marker: { color: barColors(tickerData.map((t) => t.annualized_return_pct)) },
      hovertemplate: "<b>%{x}</b><br>Return: %{y:.1f}%<extra></extra>",
      name: "Ann. Return %",
    },
  ];

  const sectorChart = [
    {
      type: "bar",
      orientation: "h",
      x: sectorData.map((s) => s.total_return_pct),
      y: sectorData.map((s) => s.sector),
      marker: { color: barColors(sectorData.map((s) => s.total_return_pct)) },
      hovertemplate: "<b>%{y}</b><br>Return: %{x:.1f}%<extra></extra>",
    },
  ];

  const sharpeChart = [
    {
      type: "bar",
      x: tickerData.map((t) => t.ticker),
      y: tickerData.map((t) => t.sharpe_ratio),
      marker: {
        color: tickerData.map((t) => (t.sharpe_ratio > 1 ? "#3b82f6" : t.sharpe_ratio > 0 ? "#f59e0b" : "#ef4444")),
      },
      hovertemplate: "<b>%{x}</b><br>Sharpe: %{y:.2f}<extra></extra>",
    },
  ];

  const featureChart = featureDrivers.length > 0 ? [
    {
      type: "bar",
      orientation: "h",
      x: featureDrivers.map((d) => d.pearson_correlation),
      y: featureDrivers.map((d) => d.feature),
      marker: {
        color: featureDrivers.map((d) =>
          d.pearson_correlation > 0 ? "#22c55e" : "#ef4444"
        ),
      },
      hovertemplate: "<b>%{y}</b><br>Correlation: %{x:.3f}<extra></extra>",
    },
  ] : [];

  const heatmapChart =
    correlationMatrix && correlationMatrix.matrix.length > 0
      ? [
          {
            type: "heatmap",
            x: correlationMatrix.tickers,
            y: correlationMatrix.tickers,
            z: correlationMatrix.matrix,
            colorscale: [
              [0, "#ef4444"],
              [0.5, "#1e293b"],
              [1, "#22c55e"],
            ],
            zmin: -1,
            zmax: 1,
            hovertemplate: "%{y} × %{x}<br>Corr: %{z:.2f}<extra></extra>",
          },
        ]
      : [];

  return (
    <div className="min-h-screen space-y-8">
      {/* ── Header ─────────────────────────────────────── */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-slate-100">
            Investment Dashboard
          </h1>
          <p className="text-slate-500 text-sm mt-1">
            End-to-end financial analytics · Real-time market data
          </p>
        </div>
        <div className="flex items-center gap-3">
          <select
            value={period}
            onChange={(e) => setPeriod(e.target.value)}
            className="select-input"
          >
            <option value="3mo">3 Months</option>
            <option value="6mo">6 Months</option>
            <option value="1y">1 Year</option>
            <option value="2y">2 Years</option>
            <option value="5y">5 Years</option>
          </select>
          <button
            onClick={loadData}
            disabled={loading}
            className="btn-primary"
          >
            {loading ? (
              <span className="flex items-center gap-2">
                <span className="spinner" /> Refreshing
              </span>
            ) : (
              "Refresh"
            )}
          </button>
        </div>
      </div>

      {/* ── Ticker filter ───────────────────────────────── */}
      <div className="glass-card flex items-center gap-3">
        <label className="text-xs text-slate-500 whitespace-nowrap font-medium uppercase tracking-wider">
          Watchlist
        </label>
        <input
          type="text"
          value={tickers}
          onChange={(e) => setTickers(e.target.value.toUpperCase())}
          onBlur={loadData}
          placeholder="AAPL,MSFT,GOOGL..."
          className="text-input flex-1"
        />
        <span className="text-xs text-slate-600">comma-separated</span>
      </div>

      {/* ── KPI Cards ───────────────────────────────────── */}
      <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-5 gap-4">
        <MetricCard
          label="Avg Ann. Return"
          value={`${avgReturn.toFixed(1)}%`}
          trend={avgReturn > 0 ? "up" : "down"}
          color={avgReturn > 0 ? "green" : "red"}
          icon="📈"
          description="Mean annualized return across watchlist"
        />
        <MetricCard
          label="Avg Sharpe Ratio"
          value={avgSharpe.toFixed(2)}
          color={avgSharpe > 1 ? "green" : avgSharpe > 0 ? "yellow" : "red"}
          icon="⚡"
          description="Risk-adjusted return (annualized)"
        />
        <MetricCard
          label="Avg Max Drawdown"
          value={`${avgDrawdown.toFixed(1)}%`}
          trend="down"
          color="red"
          icon="📉"
          description="Average peak-to-trough decline"
        />
        <MetricCard
          label="Best Performer"
          value={bestTicker?.ticker ?? "—"}
          subvalue={bestTicker ? `+${bestTicker.annualized_return_pct.toFixed(1)}% ann.` : undefined}
          color="green"
          icon="🏆"
        />
        <MetricCard
          label="Worst Performer"
          value={worstTicker?.ticker ?? "—"}
          subvalue={worstTicker ? `${worstTicker.annualized_return_pct.toFixed(1)}% ann.` : undefined}
          color="red"
          icon="⚠️"
        />
      </div>

      {/* ── Asset Performance Chart ─────────────────────── */}
      <div className="glass-card">
        <div className="chart-header">
          <h2 className="chart-title">Asset Performance Comparison</h2>
          <span className="chart-badge">Annualized Return %</span>
        </div>
        {loading ? (
          <div className="chart-skeleton" />
        ) : assetReturnChart[0]?.x?.length ? (
          <PlotlyChart
            data={assetReturnChart}
            layout={{
              height: 280,
              xaxis: { title: { text: "" } },
              yaxis: { title: { text: "Return (%)" }, ticksuffix: "%" },
              showlegend: false,
            }}
          />
        ) : (
          <EmptyChart message="No asset data loaded — click Refresh" />
        )}
      </div>

      {/* ── Two-column: Sector + Sharpe ─────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Sector Distribution */}
        <div className="glass-card">
          <div className="chart-header">
            <h2 className="chart-title">Sector Return Distribution</h2>
            <span className="chart-badge">Total Return %</span>
          </div>
          {loading ? (
            <div className="chart-skeleton" />
          ) : sectorChart[0]?.x?.length ? (
            <PlotlyChart
              data={sectorChart}
              layout={{
                height: 320,
                margin: { t: 10, r: 20, b: 40, l: 160 },
                xaxis: { ticksuffix: "%" },
                yaxis: { automargin: true },
                showlegend: false,
              }}
            />
          ) : (
            <EmptyChart message="No sector data loaded" />
          )}
        </div>

        {/* Sharpe Ratio Comparison */}
        <div className="glass-card">
          <div className="chart-header">
            <h2 className="chart-title">Risk-Adjusted Returns</h2>
            <span className="chart-badge">Sharpe Ratio</span>
          </div>
          {loading ? (
            <div className="chart-skeleton" />
          ) : sharpeChart[0]?.x?.length ? (
            <PlotlyChart
              data={sharpeChart}
              layout={{
                height: 320,
                xaxis: { title: { text: "" } },
                yaxis: { title: { text: "Sharpe Ratio" } },
                showlegend: false,
                shapes: [
                  {
                    type: "line",
                    x0: -0.5,
                    x1: (sharpeChart[0].x?.length ?? 1) - 0.5,
                    y0: 1,
                    y1: 1,
                    line: { color: "#3b82f6", dash: "dot", width: 1.5 },
                  },
                ],
              }}
            />
          ) : (
            <EmptyChart message="No data loaded" />
          )}
        </div>
      </div>

      {/* ── Feature Importance + Heatmap ─────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Return Drivers */}
        <div className="glass-card">
          <div className="chart-header">
            <h2 className="chart-title">Return Drivers (AAPL)</h2>
            <span className="chart-badge">Pearson Correlation with Fwd Return</span>
          </div>
          <p className="text-xs text-slate-600 mb-3">
            Features most predictive of 5-day forward returns
          </p>
          {loading ? (
            <div className="chart-skeleton" />
          ) : featureChart.length > 0 ? (
            <PlotlyChart
              data={featureChart}
              layout={{
                height: 380,
                margin: { t: 10, r: 20, b: 40, l: 160 },
                xaxis: { title: { text: "Correlation" } },
                yaxis: { automargin: true },
                showlegend: false,
              }}
            />
          ) : (
            <EmptyChart message="No feature data — train ML models first" />
          )}
        </div>

        {/* Correlation Heatmap */}
        <div className="glass-card">
          <div className="chart-header">
            <h2 className="chart-title">Correlation Heatmap</h2>
            <span className="chart-badge">Pearson · {period}</span>
          </div>
          {loading ? (
            <div className="chart-skeleton" />
          ) : heatmapChart.length > 0 ? (
            <PlotlyChart
              data={heatmapChart}
              layout={{
                height: 380,
                margin: { t: 10, r: 80, b: 60, l: 60 },
                xaxis: { tickangle: -45 },
              }}
            />
          ) : (
            <EmptyChart message="No correlation data loaded" />
          )}
        </div>
      </div>

      {/* ── Ticker Table ─────────────────────────────────── */}
      <div className="glass-card">
        <div className="chart-header mb-4">
          <h2 className="chart-title">Portfolio Analytics Summary</h2>
          <span className="chart-badge">{tickerData.length} assets</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-800">
                {["Ticker", "Name", "Sector", "Geography", "Ann. Return", "Sharpe", "Max DD", "Volatility", "Win Rate"].map((h) => (
                  <th key={h} className="text-left py-2 px-3 text-xs text-slate-500 font-medium uppercase tracking-wider">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {tickerData.length === 0 ? (
                <tr>
                  <td colSpan={9} className="py-8 text-center text-slate-600 text-sm">
                    {loading ? "Loading data..." : "No data — click Refresh"}
                  </td>
                </tr>
              ) : (
                tickerData.map((t) => (
                  <tr
                    key={t.ticker}
                    className="border-b border-slate-800/50 hover:bg-slate-800/30 transition-colors"
                  >
                    <td className="py-2.5 px-3 font-mono font-semibold text-slate-200">
                      {t.ticker}
                    </td>
                    <td className="py-2.5 px-3 text-slate-400 text-xs max-w-[150px] truncate">
                      {t.long_name}
                    </td>
                    <td className="py-2.5 px-3">
                      <span className="text-xs bg-slate-800 text-slate-400 px-2 py-0.5 rounded-full">
                        {t.sector}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 text-xs text-slate-500">{t.geography}</td>
                    <td className={`py-2.5 px-3 font-mono font-semibold ${t.annualized_return_pct >= 0 ? "text-emerald-400" : "text-red-400"}`}>
                      {t.annualized_return_pct >= 0 ? "+" : ""}{t.annualized_return_pct.toFixed(1)}%
                    </td>
                    <td className={`py-2.5 px-3 font-mono ${t.sharpe_ratio > 1 ? "text-blue-400" : t.sharpe_ratio > 0 ? "text-yellow-400" : "text-red-400"}`}>
                      {t.sharpe_ratio.toFixed(2)}
                    </td>
                    <td className="py-2.5 px-3 font-mono text-red-400">
                      {t.max_drawdown_pct.toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 font-mono text-slate-400">
                      {t.volatility_pct.toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3">
                      <div className="flex items-center gap-2">
                        <div className="w-16 bg-slate-800 rounded-full h-1.5">
                          <div
                            className="bg-blue-500 h-1.5 rounded-full"
                            style={{ width: `${Math.min(t.win_rate_pct, 100)}%` }}
                          />
                        </div>
                        <span className="text-xs font-mono text-slate-400">
                          {t.win_rate_pct.toFixed(0)}%
                        </span>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* ── Sector breakdown cards ───────────────────────── */}
      {sectorData.length > 0 && (
        <div className="glass-card">
          <div className="chart-header mb-4">
            <h2 className="chart-title">Sector Performance Breakdown</h2>
            <span className="chart-badge">{period} period</span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-3">
            {sectorData.map((s) => (
              <div key={s.sector} className="sector-card">
                <div className="text-xs text-slate-500 font-medium truncate mb-1">
                  {s.sector}
                </div>
                <div
                  className={`text-lg font-bold font-mono ${s.total_return_pct >= 0 ? "text-emerald-400" : "text-red-400"}`}
                >
                  {s.total_return_pct >= 0 ? "+" : ""}{s.total_return_pct.toFixed(1)}%
                </div>
                <div className="text-xs text-slate-600 mt-1">
                  Sharpe: {s.sharpe_ratio.toFixed(2)}
                </div>
                <div className="text-xs text-slate-700">{s.etf}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function EmptyChart({ message }: { message: string }) {
  return (
    <div className="flex items-center justify-center h-40 text-slate-600 text-sm">
      {message}
    </div>
  );
}
