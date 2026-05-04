"use client";

import { Suspense } from "react";
import { useParams, useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";
import AgentCard from "@/components/AgentCard";
import BlendingCard from "@/components/BlendingCard";
import DebateTimeline from "@/components/DebateTimeline";
import MLExplanation from "@/components/MLExplanation";
import MemoViewer from "@/components/MemoViewer";
import PaperPortfolioCard from "@/components/PaperPortfolioCard";
import PriceComparisonChart from "@/components/PriceComparisonChart";
import RLTradeLog from "@/components/RLTradeLog";
import {
  getAnalysis,
  getAnalysisMemo,
  getFullAnalysis,
  getRLPrediction,
  executePaperTrade,
  getPortfolioDetail,
  getPositionChart,
  type FullAnalysisResponse,
  type RLPrediction,
  type PortfolioDetail,
  type PositionChart,
} from "@/lib/api";

type Tab = "overview" | "agents" | "debate" | "ml" | "rl" | "portfolio";

// Maps pipeline status to approximate progress percentage
const STATUS_PROGRESS: Record<string, number> = {
  PENDING: 5,
  RUNNING: 20,
  AGENTS_COMPLETE: 35,
  DEBATING: 50,
  PREDICTING: 70,
  VALIDATING: 85,
  COMPLETED: 100,
  FAILED: 0,
  loading: 2,
};

function AnalysisDashboardInner() {
  const params = useParams();
  const searchParams = useSearchParams();
  const ticker = (params.ticker as string)?.toUpperCase();
  const taskIdParam = searchParams.get("task_id");

  // H24: Validate task_id is a UUID to prevent invalid API calls
  const isValidUUID = (s: string) => /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(s);
  const validTaskId = taskIdParam && isValidUUID(taskIdParam) ? taskIdParam : null;

  const [memo, setMemo] = useState<Record<string, unknown> | null>(null);
  const [fullData, setFullData] = useState<FullAnalysisResponse | null>(null);
  const [activeTab, setActiveTab] = useState<Tab>("overview");
  const [pollStatus, setPollStatus] = useState<string>("loading");

  // Unified data loading and polling
  useEffect(() => {
    if (!validTaskId) {
      setPollStatus("idle");
      return;
    }

    // Try fetching immediately in case already completed
    getFullAnalysis(validTaskId)
      .then((d) => {
        setFullData(d);
        setPollStatus(d.status);
      })
      .catch(() => {});
    getAnalysisMemo(validTaskId)
      .then(setMemo)
      .catch(() => {});

    // Start polling for completion
    const poll = setInterval(async () => {
      try {
        const data = await getAnalysis(validTaskId);
        const status = (data as Record<string, unknown>).status as string;
        setPollStatus(status);
        if (status === "COMPLETED" || status === "FAILED") {
          clearInterval(poll);
          getFullAnalysis(validTaskId)
            .then(setFullData)
            .catch(() => {});
          getAnalysisMemo(validTaskId)
            .then(setMemo)
            .catch(() => {});
        }
      } catch {
        clearInterval(poll);
      }
    }, 3000);
    return () => clearInterval(poll);
  }, [validTaskId]);

  const isRunning = [
    "RUNNING",
    "PENDING",
    "DEBATING",
    "PREDICTING",
    "VALIDATING",
    "AGENTS_COMPLETE",
    "loading",
  ].includes(pollStatus);

  const tabs: { key: Tab; label: string; icon: string }[] = [
    { key: "overview", label: "Overview", icon: "📋" },
    { key: "agents", label: "Agents", icon: "🤖" },
    { key: "debate", label: "Debate", icon: "💬" },
    { key: "ml", label: "ML Predictions", icon: "📊" },
    { key: "rl", label: "RL Validation", icon: "🎯" },
    { key: "portfolio", label: "Paper Trading", icon: "💰" },
  ];

  return (
    <div>
      {/* ── Header ─────────────────────────────────────────── */}
      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-3xl font-bold">{ticker}</h1>
          <p className="text-[var(--text-secondary)] text-sm">
            Full Analysis Dashboard
            {fullData?.total_execution_time_seconds != null && (
              <span>
                {" "}
                — completed in{" "}
                {fullData.total_execution_time_seconds.toFixed(1)}s
              </span>
            )}
          </p>
        </div>
        {fullData?.recommendation && (
          <div className="text-right">
            <span
              className={`text-2xl font-bold px-5 py-2.5 rounded-lg ${
                fullData.recommendation === "BUY"
                  ? "badge-buy"
                  : fullData.recommendation === "SELL"
                    ? "badge-sell"
                    : "badge-hold"
              }`}
            >
              {fullData.recommendation}
            </span>
            {fullData.confidence != null && (
              <div className="text-sm text-[var(--text-secondary)] mt-1">
                Confidence: {(fullData.confidence * 100).toFixed(0)}%
              </div>
            )}
          </div>
        )}
      </div>

      {/* ── Progress bar (while running) ───────────────────── */}
      {isRunning && !fullData && (
        <div className="mb-6">
          <div className="flex justify-between text-sm mb-1">
            <span className="text-[var(--text-secondary)]">{pollStatus}</span>
            <span>{(STATUS_PROGRESS[pollStatus] ?? 0).toFixed(0)}%</span>
          </div>
          <div className="progress-bar">
            <div
              className="progress-bar-fill"
              style={{ width: `${STATUS_PROGRESS[pollStatus] ?? 0}%` }}
            />
          </div>
        </div>
      )}

      {/* ── Tab navigation ─────────────────────────────────── */}
      {fullData && (
        <div className="flex gap-1 mb-6 border-b border-[var(--border-color)] overflow-x-auto">
          {tabs.map((tab) => (
            <button
              key={tab.key}
              onClick={() => setActiveTab(tab.key)}
              className={`px-4 py-2 text-sm whitespace-nowrap transition-colors ${
                activeTab === tab.key
                  ? "text-[var(--accent-blue)] border-b-2 border-[var(--accent-blue)]"
                  : "text-[var(--text-secondary)] hover:text-white"
              }`}
            >
              {tab.icon} {tab.label}
            </button>
          ))}
        </div>
      )}

      {/* ── Tab content ────────────────────────────────────── */}
      {fullData && activeTab === "overview" && (
        <OverviewTab fullData={fullData} memo={memo} taskId={validTaskId} />
      )}
      {fullData && activeTab === "agents" && (
        <AgentsTab agents={fullData.agent_analyses} />
      )}
      {fullData && activeTab === "debate" && fullData.debate && (
        <DebateTab debate={fullData.debate} />
      )}
      {fullData && activeTab === "ml" && fullData.ml_prediction && (
        <MLExplanation prediction={fullData.ml_prediction} />
      )}
      {fullData && activeTab === "rl" && fullData.rl_validation && (
        <RLTab
          validation={fullData.rl_validation}
          ticker={ticker}
          mlPrediction={fullData.ml_prediction}
        />
      )}
      {fullData && activeTab === "portfolio" && (
        <PortfolioTab
          portfolio={fullData.paper_portfolio}
          rlSummary={fullData.rl_validation?.paper_portfolio_summary}
          ticker={ticker}
        />
      )}

      {/* ── Error state ────────────────────────────────────── */}
      {pollStatus === "FAILED" && (
        <div className="card border-red-800/50">
          <h3 className="text-red-400 font-semibold mb-2">Analysis Failed</h3>
          <p className="text-sm text-[var(--text-secondary)]">
            The analysis encountered an error. Please try again.
          </p>
        </div>
      )}
    </div>
  );
}

/* ━━━━━━━━━━━━━━━ Overview Tab ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */

function OverviewTab({
  fullData,
  memo,
  taskId,
}: {
  fullData: FullAnalysisResponse;
  memo: Record<string, unknown> | null;
  taskId: string | null;
}) {
  return (
    <div className="space-y-6">
      {/* Blending card — how the recommendation was formed */}
      {fullData.blending_details && (
        <BlendingCard blending={fullData.blending_details} />
      )}

      {/* Quick signal summary cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {/* Debate signal */}
        <div className="card">
          <div className="text-xs text-[var(--text-secondary)] mb-1">
            LLM Debate Consensus
          </div>
          <div className="flex items-center justify-between">
            <span
              className={`text-lg font-bold ${
                fullData.blending_details?.debate_recommendation === "BUY"
                  ? "text-green-400"
                  : fullData.blending_details?.debate_recommendation === "SELL"
                    ? "text-red-400"
                    : "text-yellow-400"
              }`}
            >
              {fullData.blending_details?.debate_recommendation || "N/A"}
            </span>
            <span className="text-sm text-[var(--text-secondary)]">
              {fullData.blending_details
                ? `${(fullData.blending_details.debate_confidence * 100).toFixed(0)}%`
                : ""}
            </span>
          </div>
        </div>

        {/* ML signal */}
        <div className="card">
          <div className="text-xs text-[var(--text-secondary)] mb-1">
            ML Ensemble Direction
          </div>
          <div className="flex items-center justify-between">
            <span
              className={`text-lg font-bold ${
                fullData.ml_prediction?.ensemble_direction === "UP"
                  ? "text-green-400"
                  : fullData.ml_prediction?.ensemble_direction === "DOWN"
                    ? "text-red-400"
                    : "text-yellow-400"
              }`}
            >
              {fullData.ml_prediction?.ensemble_direction || "N/A"}{" "}
              {fullData.ml_prediction != null
                ? `${fullData.ml_prediction.ensemble_magnitude > 0 ? "+" : ""}${fullData.ml_prediction.ensemble_magnitude.toFixed(2)}%`
                : ""}
            </span>
            <span className="text-sm text-[var(--text-secondary)]">
              {fullData.ml_prediction != null
                ? `${(fullData.ml_prediction.ensemble_confidence * 100).toFixed(0)}%`
                : ""}
            </span>
          </div>
        </div>

        {/* RL signal */}
        <div className="card">
          <div className="text-xs text-[var(--text-secondary)] mb-1">
            RL Validation
          </div>
          <div className="flex items-center justify-between">
            <span
              className={`text-lg font-bold ${
                fullData.rl_validation?.validation_passed
                  ? "text-green-400"
                  : "text-red-400"
              }`}
            >
              {fullData.rl_validation != null
                ? fullData.rl_validation.validation_passed
                  ? "PASSED"
                  : "FAILED"
                : "N/A"}
            </span>
            <span className="text-sm text-[var(--text-secondary)]">
              {fullData.rl_validation != null
                ? `${(fullData.rl_validation.rl_total_return * 100).toFixed(2)}% return`
                : ""}
            </span>
          </div>
        </div>
      </div>

      {/* Agent stance summary */}
      {fullData.agent_analyses.length > 0 && (
        <div className="card">
          <h3 className="font-semibold mb-3">Agent Stances at a Glance</h3>
          <div className="flex flex-wrap gap-3">
            {fullData.agent_analyses.map((a) => (
              <div
                key={a.agent_name}
                className="flex items-center gap-2 px-3 py-2 bg-[var(--bg-primary)] rounded-lg"
              >
                <span className="text-sm capitalize">
                  {a.agent_name.replace(/_/g, " ")}
                </span>
                <span
                  className={`text-xs px-2 py-0.5 rounded-full ${
                    a.stance.includes("BULLISH")
                      ? "bg-green-900/30 text-green-400"
                      : a.stance.includes("BEARISH")
                        ? "bg-red-900/30 text-red-400"
                        : "bg-yellow-900/30 text-yellow-400"
                  }`}
                >
                  {a.stance.replace("_", " ")}
                </span>
                <span className="text-xs text-[var(--text-secondary)]">
                  {(a.confidence * 100).toFixed(0)}%
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Investment Memo */}
      {memo && taskId && <MemoViewer taskId={taskId} memo={memo} />}
    </div>
  );
}

/* ━━━━━━━━━━━━━━━ Agents Tab ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */

function AgentsTab({
  agents,
}: {
  agents: FullAnalysisResponse["agent_analyses"];
}) {
  return (
    <div>
      <h2 className="text-lg font-semibold mb-4">
        Agent Analyses ({agents.length} agents)
      </h2>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {agents.map((agent) => (
          <div key={agent.agent_name} className="space-y-2">
            <AgentCard
              agent={{
                agent_name: agent.agent_name,
                stance: agent.stance,
                confidence: agent.confidence,
                reasoning: agent.reasoning,
                key_findings: agent.key_findings,
                execution_time: agent.execution_time_seconds,
              }}
            />
            {/* Evidence section */}
            {agent.evidence.length > 0 && (
              <div className="card ml-4 text-sm">
                <div className="text-xs font-semibold text-[var(--accent-blue)] mb-2">
                  Evidence ({agent.evidence.length})
                </div>
                {agent.evidence.slice(0, 5).map((ev, i) => (
                  <div
                    key={i}
                    className="flex items-start gap-2 text-[var(--text-secondary)] mb-1"
                  >
                    <span className="text-[var(--accent-blue)] mt-0.5">
                      &bull;
                    </span>
                    <div>
                      <span>{ev.description}</span>
                      {ev.data_point && (
                        <span className="text-xs text-[var(--text-secondary)] ml-1">
                          [{ev.data_point}]
                        </span>
                      )}
                    </div>
                  </div>
                ))}
                {agent.evidence.length > 5 && (
                  <p className="text-xs text-[var(--text-secondary)] mt-1">
                    + {agent.evidence.length - 5} more
                  </p>
                )}
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

/* ━━━━━━━━━━━━━━━ Debate Tab ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */

function DebateTab({
  debate,
}: {
  debate: NonNullable<FullAnalysisResponse["debate"]>;
}) {
  const rounds = debate.rounds.map((r) => ({
    round: r.round_number,
    type: r.round_type,
    num_entries: r.entries.length,
    highlights: r.entries.slice(0, 3).map((e) => {
      const agent = ((e as Record<string, unknown>).agent_name ||
        (e as Record<string, unknown>).challenger_name ||
        "Unknown") as string;
      const text = ((e as Record<string, unknown>).raw_text ||
        (e as Record<string, unknown>).challenge ||
        (e as Record<string, unknown>).argument ||
        "") as string;
      return `${agent}: ${text.slice(0, 200)}`;
    }),
  }));

  return (
    <DebateTimeline
      rounds={rounds}
      consensus={{
        recommendation: debate.consensus.recommendation,
        confidence: debate.consensus.confidence,
        vote_breakdown: debate.consensus.vote_breakdown,
        key_arguments_for: debate.consensus.key_arguments_for,
        key_arguments_against: debate.consensus.key_arguments_against,
      }}
    />
  );
}

/* ━━━━━━━━━━━━━━━ RL Tab ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */

function RLTab({
  validation,
  ticker,
  mlPrediction,
}: {
  validation: NonNullable<FullAnalysisResponse["rl_validation"]>;
  ticker: string;
  mlPrediction: FullAnalysisResponse["ml_prediction"];
}) {
  const tradeLog = validation.trade_log;
  const currentPrice =
    tradeLog && tradeLog.length > 0
      ? tradeLog[tradeLog.length - 1].price
      : undefined;

  return (
    <div className="space-y-6">
      {/* Price vs prediction chart */}
      <PriceComparisonChart
        ticker={ticker}
        currentPrice={currentPrice}
        predictedMagnitude={mlPrediction?.ensemble_magnitude}
        predictedDirection={mlPrediction?.ensemble_direction}
        predictionHorizon={mlPrediction?.prediction_horizon_days}
        tradeLog={tradeLog}
      />

      {/* RL trade log and metrics */}
      <RLTradeLog
        validation={{
          validation_passed: validation.validation_passed,
          agreement_score: validation.agreement_score,
          rl_avg_position: validation.rl_avg_position,
          rl_total_return: validation.rl_total_return,
          rl_sharpe_ratio: validation.rl_sharpe_ratio,
          rl_max_drawdown: validation.rl_max_drawdown,
          reason: validation.reason,
          trade_log: validation.trade_log,
        }}
      />
    </div>
  );
}

/* ━━━━━━━━━━━━━━━ Position Chart (Plotly) ━━━━━━━━━━━━━━━━━━━ */

function PositionPriceChart({ ticker }: { ticker: string }) {
  const [chart, setChart] = useState<PositionChart | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getPositionChart(ticker)
      .then(setChart)
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load chart"))
      .finally(() => setLoading(false));
  }, [ticker]);

  useEffect(() => {
    if (!chart || typeof window === "undefined") return;

    import("plotly.js-basic-dist-min").then((Plotly) => {
      const { dates, prices, entry_price, unrealized_pnl_pct } = chart;

      // Split prices into above/below entry for coloured fills
      const abovePrices = prices.map((p) => (p >= entry_price ? p : entry_price));
      const belowPrices = prices.map((p) => (p <= entry_price ? p : entry_price));

      const isUp = unrealized_pnl_pct >= 0;

      const traces: Plotly.Data[] = [
        // Green fill (above entry)
        {
          x: dates,
          y: abovePrices,
          fill: "tozeroy",
          fillcolor: "rgba(34,197,94,0.15)",
          line: { width: 0 },
          type: "scatter",
          showlegend: false,
          hoverinfo: "skip",
        },
        // Red fill (below entry)
        {
          x: dates,
          y: belowPrices,
          fill: "tozeroy",
          fillcolor: "rgba(239,68,68,0.15)",
          line: { width: 0 },
          type: "scatter",
          showlegend: false,
          hoverinfo: "skip",
        },
        // Price line
        {
          x: dates,
          y: prices,
          type: "scatter",
          mode: "lines",
          line: { color: "#60a5fa", width: 2 },
          name: ticker,
          hovertemplate: "%{x}<br>$%{y:.2f}<extra></extra>",
        },
        // Entry price line
        {
          x: [dates[0], dates[dates.length - 1]],
          y: [entry_price, entry_price],
          type: "scatter",
          mode: "lines",
          line: { color: "#f97316", width: 1.5, dash: "dash" },
          name: `Entry $${entry_price.toFixed(2)}`,
          hoverinfo: "skip",
        },
      ];

      const layout: Partial<Plotly.Layout> = {
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
        margin: { t: 30, r: 20, b: 40, l: 55 },
        height: 260,
        font: { color: "#9ca3af", size: 11 },
        xaxis: { gridcolor: "#374151", tickfont: { size: 10 } },
        yaxis: { gridcolor: "#374151", tickprefix: "$", tickfont: { size: 10 } },
        showlegend: true,
        legend: { x: 0, y: 1.1, orientation: "h", font: { size: 10 } },
        annotations: [
          {
            x: dates[dates.length - 1],
            y: prices[prices.length - 1],
            text: `Now: $${prices[prices.length - 1].toFixed(2)} (${unrealized_pnl_pct >= 0 ? "+" : ""}${unrealized_pnl_pct.toFixed(2)}%)`,
            showarrow: true,
            arrowhead: 2,
            ax: -60,
            ay: isUp ? -30 : 30,
            font: { color: isUp ? "#4ade80" : "#f87171", size: 11 },
            bgcolor: "rgba(0,0,0,0.5)",
            borderpad: 4,
          },
        ],
      };

      Plotly.newPlot(`pos-chart-${ticker}`, traces, layout, {
        displayModeBar: false,
        responsive: true,
      });
    });
  }, [chart, ticker]);

  if (loading) return <p className="text-xs text-[var(--text-secondary)] py-4">Loading chart...</p>;
  if (error) return <p className="text-xs text-red-400 py-4">{error}</p>;
  if (!chart || chart.dates.length === 0) return <p className="text-xs text-[var(--text-secondary)] py-4">No price data available</p>;

  return <div id={`pos-chart-${ticker}`} className="w-full" />;
}

/* ━━━━━━━━━━━━━━━ Positions Section ━━━━━━━━━━━━━━━━━━━━━━━━━ */

function PositionsSection({ refreshTrigger }: { refreshTrigger: number }) {
  const [detail, setDetail] = useState<PortfolioDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [expandedChart, setExpandedChart] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    getPortfolioDetail()
      .then(setDetail)
      .catch(() => {})
      .finally(() => setLoading(false));
  }, [refreshTrigger]);

  if (loading) return <div className="card text-sm text-[var(--text-secondary)]">Loading positions...</div>;
  if (!detail) return null;

  const { open_positions, closed_positions } = detail;

  return (
    <>
      {/* Open Positions */}
      <div className="card">
        <h3 className="font-semibold mb-3">
          Open Positions ({open_positions.length})
        </h3>
        {open_positions.length === 0 ? (
          <p className="text-sm text-[var(--text-secondary)]">No open positions. Execute a BUY above to open one.</p>
        ) : (
          <div className="space-y-4">
            {open_positions.map((pos) => {
              const isUp = pos.unrealized_pnl_pct >= 0;
              const chartOpen = expandedChart === pos.ticker;
              return (
                <div key={pos.ticker} className="bg-[var(--bg-primary)] rounded-lg p-4">
                  {/* Position header */}
                  <div className="flex items-center justify-between mb-3">
                    <div className="flex items-center gap-3">
                      <span className="font-bold text-base">{pos.ticker}</span>
                      <span className="text-xs px-2 py-0.5 rounded bg-green-900/30 text-green-400">
                        {pos.direction}
                      </span>
                      <span className="text-xs text-[var(--text-secondary)]">
                        {pos.quantity.toFixed(2)} shares
                      </span>
                      <span className="text-xs text-[var(--text-secondary)]">
                        since {new Date(pos.entry_date).toLocaleDateString()}
                      </span>
                    </div>
                    <button
                      onClick={() => setExpandedChart(chartOpen ? null : pos.ticker)}
                      className="text-xs text-[var(--accent-blue)] hover:underline"
                    >
                      {chartOpen ? "Hide Chart" : "Show Chart"}
                    </button>
                  </div>

                  {/* P&L metrics */}
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-sm">
                    <div>
                      <div className="text-xs text-[var(--text-secondary)]">Entry Price</div>
                      <div className="font-medium">${pos.entry_price.toFixed(2)}</div>
                    </div>
                    <div>
                      <div className="text-xs text-[var(--text-secondary)]">Current Price</div>
                      <div className="font-medium">${pos.current_price.toFixed(2)}</div>
                    </div>
                    <div>
                      <div className="text-xs text-[var(--text-secondary)]">Unrealized P&L</div>
                      <div className={`font-bold text-base ${isUp ? "text-green-400" : "text-red-400"}`}>
                        {isUp ? "+" : ""}{pos.unrealized_pnl_pct.toFixed(2)}%
                      </div>
                    </div>
                    <div>
                      <div className="text-xs text-[var(--text-secondary)]">P&L ($)</div>
                      <div className={`font-medium ${isUp ? "text-green-400" : "text-red-400"}`}>
                        {isUp ? "+" : ""}${pos.unrealized_pnl_dollar.toFixed(2)}
                      </div>
                    </div>
                  </div>

                  {/* Inline chart */}
                  {chartOpen && (
                    <div className="mt-4 border-t border-[var(--border-color)] pt-4">
                      <PositionPriceChart ticker={pos.ticker} />
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Closed Positions */}
      {closed_positions.length > 0 && (
        <div className="card">
          <h3 className="font-semibold mb-3">Trade History ({closed_positions.length})</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-xs text-[var(--text-secondary)] border-b border-[var(--border-color)]">
                  <th className="text-left py-2 pr-4">Ticker</th>
                  <th className="text-left py-2 pr-4">Entry</th>
                  <th className="text-left py-2 pr-4">Exit</th>
                  <th className="text-right py-2 pr-4">Qty</th>
                  <th className="text-right py-2 pr-4">P&L %</th>
                  <th className="text-right py-2 pr-4">P&L $</th>
                  <th className="text-left py-2">Reason</th>
                </tr>
              </thead>
              <tbody>
                {closed_positions.map((pos, i) => {
                  const win = (pos.pnl_pct ?? 0) >= 0;
                  return (
                    <tr
                      key={i}
                      className={`border-b border-[var(--border-color)]/50 ${win ? "bg-green-900/5" : "bg-red-900/5"}`}
                    >
                      <td className="py-2 pr-4 font-medium">{pos.ticker}</td>
                      <td className="py-2 pr-4 text-[var(--text-secondary)]">
                        ${pos.entry_price.toFixed(2)}
                        <div className="text-xs">{new Date(pos.entry_date).toLocaleDateString()}</div>
                      </td>
                      <td className="py-2 pr-4 text-[var(--text-secondary)]">
                        {pos.exit_price ? `$${pos.exit_price.toFixed(2)}` : "—"}
                        {pos.exit_date && <div className="text-xs">{new Date(pos.exit_date).toLocaleDateString()}</div>}
                      </td>
                      <td className="py-2 pr-4 text-right">{pos.quantity.toFixed(2)}</td>
                      <td className={`py-2 pr-4 text-right font-medium ${win ? "text-green-400" : "text-red-400"}`}>
                        {pos.pnl_pct != null ? `${win ? "+" : ""}${pos.pnl_pct.toFixed(2)}%` : "—"}
                      </td>
                      <td className={`py-2 pr-4 text-right ${win ? "text-green-400" : "text-red-400"}`}>
                        {pos.pnl_dollar != null ? `${win ? "+" : ""}$${pos.pnl_dollar.toFixed(2)}` : "—"}
                      </td>
                      <td className="py-2 text-xs text-[var(--text-secondary)]">{pos.exit_reason ?? "—"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </>
  );
}

/* ━━━━━━━━━━━━━━━ Portfolio Tab ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */

function PortfolioTab({
  portfolio,
  rlSummary,
  ticker,
}: {
  portfolio: FullAnalysisResponse["paper_portfolio"];
  rlSummary: Record<string, unknown> | null | undefined;
  ticker: string;
}) {
  const [prediction, setPrediction] = useState<RLPrediction | null>(null);
  const [predLoading, setPredLoading] = useState(false);
  const [predError, setPredError] = useState<string | null>(null);

  // Trade form state
  const [direction, setDirection] = useState<"BUY" | "SELL" | "HOLD">("BUY");
  const [quantity, setQuantity] = useState<string>("");

  // Execution state
  const [execLoading, setExecLoading] = useState(false);
  const [execResult, setExecResult] = useState<Record<string, unknown> | null>(null);
  const [execError, setExecError] = useState<string | null>(null);
  const [posRefresh, setPosRefresh] = useState(0);

  async function fetchPrediction() {
    setPredLoading(true);
    setPredError(null);
    try {
      const pred = await getRLPrediction(ticker);
      setPrediction(pred);
      setDirection(pred.direction as "BUY" | "SELL" | "HOLD");
      setQuantity(pred.suggested_shares > 0 ? String(pred.suggested_shares) : "");
    } catch (e) {
      setPredError(e instanceof Error ? e.message : "Failed to load RL prediction");
    } finally {
      setPredLoading(false);
    }
  }

  useEffect(() => {
    fetchPrediction();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ticker]);

  async function handleExecute() {
    const qty = parseFloat(quantity);
    if (!qty || qty <= 0) return;
    setExecLoading(true);
    setExecError(null);
    setExecResult(null);
    try {
      const result = await executePaperTrade({
        ticker,
        direction,
        quantity: qty,
        price: prediction?.current_price,
      });
      setExecResult(result);
      // Refresh RL prediction and positions after trade
      fetchPrediction();
      setPosRefresh((n) => n + 1);
    } catch (e) {
      setExecError(e instanceof Error ? e.message : "Trade execution failed");
    } finally {
      setExecLoading(false);
    }
  }

  const currentPrice = prediction?.current_price ?? 0;
  const qty = parseFloat(quantity) || 0;
  const estimatedCost = qty * currentPrice;

  return (
    <div className="space-y-6">
      {/* ── RL Prediction Card ─────────────────────────────── */}
      <div className="card">
        <div className="flex items-center justify-between mb-4">
          <h3 className="font-semibold">RL Agent Suggestion</h3>
          <button
            onClick={fetchPrediction}
            disabled={predLoading}
            className="text-xs text-[var(--accent-blue)] hover:underline disabled:opacity-50"
          >
            {predLoading ? "Loading..." : "Refresh"}
          </button>
        </div>

        {predError && (
          <p className="text-sm text-red-400 mb-3">{predError}</p>
        )}

        {predLoading && !prediction && (
          <p className="text-sm text-[var(--text-secondary)]">Fetching RL prediction...</p>
        )}

        {prediction && (
          <>
            {prediction.message && (
              <p className="text-sm text-yellow-400 mb-3">{prediction.message}</p>
            )}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
              <div>
                <div className="text-xs text-[var(--text-secondary)] mb-1">Suggested Action</div>
                <span
                  className={`font-bold text-lg px-3 py-1 rounded-lg ${
                    prediction.direction === "BUY"
                      ? "badge-buy"
                      : prediction.direction === "SELL"
                        ? "badge-sell"
                        : "badge-hold"
                  }`}
                >
                  {prediction.direction}
                </span>
              </div>
              <div>
                <div className="text-xs text-[var(--text-secondary)] mb-1">Confidence</div>
                <div className="font-semibold">{(prediction.confidence * 100).toFixed(0)}%</div>
              </div>
              <div>
                <div className="text-xs text-[var(--text-secondary)] mb-1">Current Price</div>
                <div className="font-semibold">${prediction.current_price.toFixed(2)}</div>
              </div>
              <div>
                <div className="text-xs text-[var(--text-secondary)] mb-1">Suggested Shares</div>
                <div className="font-semibold">{prediction.suggested_shares}</div>
              </div>
            </div>

            {/* Action strength bar */}
            <div className="mb-1 flex justify-between text-xs text-[var(--text-secondary)]">
              <span>SELL</span>
              <span>Signal Strength</span>
              <span>BUY</span>
            </div>
            <div className="h-2 bg-[var(--bg-primary)] rounded-full overflow-hidden">
              <div
                className={`h-full rounded-full transition-all ${
                  prediction.action_strength > 0 ? "bg-green-500" : "bg-red-500"
                }`}
                style={{
                  width: `${Math.abs(prediction.action_strength) * 100}%`,
                  marginLeft: prediction.action_strength > 0 ? "50%" : undefined,
                  marginRight: prediction.action_strength < 0 ? "50%" : undefined,
                  float: prediction.action_strength < 0 ? "right" : undefined,
                }}
              />
            </div>
          </>
        )}
      </div>

      {/* ── Trade Form ─────────────────────────────────────── */}
      <div className="card">
        <h3 className="font-semibold mb-4">Execute Paper Trade</h3>
        <p className="text-xs text-[var(--text-secondary)] mb-4">
          RL suggestion is a starting point — choose your own direction and quantity.
        </p>

        {/* Direction toggle */}
        <div className="flex gap-2 mb-4">
          {(["BUY", "HOLD", "SELL"] as const).map((d) => (
            <button
              key={d}
              onClick={() => setDirection(d)}
              className={`flex-1 py-2 rounded-lg text-sm font-semibold transition-colors ${
                direction === d
                  ? d === "BUY"
                    ? "bg-green-600 text-white"
                    : d === "SELL"
                      ? "bg-red-600 text-white"
                      : "bg-yellow-600 text-white"
                  : "bg-[var(--bg-primary)] text-[var(--text-secondary)] hover:text-white"
              }`}
            >
              {d}
            </button>
          ))}
        </div>

        {/* Quantity + cost */}
        <div className="flex items-end gap-4 mb-4">
          <div className="flex-1">
            <label className="text-xs text-[var(--text-secondary)] mb-1 block">
              Shares
            </label>
            <input
              type="number"
              min="1"
              step="1"
              value={quantity}
              onChange={(e) => setQuantity(e.target.value)}
              placeholder="e.g. 10"
              className="w-full px-3 py-2 bg-[var(--bg-primary)] border border-[var(--border-color)] rounded-lg text-sm focus:outline-none focus:border-[var(--accent-blue)]"
            />
          </div>
          {currentPrice > 0 && qty > 0 && (
            <div className="text-sm text-[var(--text-secondary)]">
              ≈ ${estimatedCost.toLocaleString("en-US", { maximumFractionDigits: 2 })}
              {direction === "BUY" && (
                <span className="block text-xs">incl. fees</span>
              )}
            </div>
          )}
        </div>

        <button
          onClick={handleExecute}
          disabled={execLoading || !quantity || parseFloat(quantity) <= 0 || direction === "HOLD"}
          className={`w-full py-2.5 rounded-lg text-sm font-semibold transition-colors ${
            execLoading || !quantity || parseFloat(quantity) <= 0 || direction === "HOLD"
              ? "bg-[var(--bg-primary)] text-[var(--text-secondary)] cursor-not-allowed"
              : direction === "BUY"
                ? "bg-green-600 hover:bg-green-500 text-white"
                : "bg-red-600 hover:bg-red-500 text-white"
          }`}
        >
          {execLoading
            ? "Executing..."
            : direction === "HOLD"
              ? "Select BUY or SELL to trade"
              : `Execute ${direction} — ${quantity || "0"} shares`}
        </button>

        {execError && (
          <div className="mt-3 p-3 bg-red-900/20 border border-red-800/40 rounded-lg text-sm text-red-400">
            {execError}
          </div>
        )}

        {execResult && (
          <div className="mt-3 p-4 bg-[var(--bg-primary)] rounded-lg text-sm">
            <div className="text-green-400 font-semibold mb-2">Trade Recorded</div>
            <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
              <div>
                <div className="text-xs text-[var(--text-secondary)]">Direction</div>
                <div className="font-medium">{String(execResult.direction)}</div>
              </div>
              <div>
                <div className="text-xs text-[var(--text-secondary)]">Shares</div>
                <div className="font-medium">{String(execResult.quantity)}</div>
              </div>
              <div>
                <div className="text-xs text-[var(--text-secondary)]">Price</div>
                <div className="font-medium">${Number(execResult.price).toFixed(2)}</div>
              </div>
              {execResult.portfolio && (
                <>
                  <div>
                    <div className="text-xs text-[var(--text-secondary)]">Portfolio Value</div>
                    <div className="font-medium">
                      ${Number((execResult.portfolio as Record<string, unknown>).portfolio_value).toLocaleString()}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-[var(--text-secondary)]">Cash</div>
                    <div className="font-medium">
                      ${Number((execResult.portfolio as Record<string, unknown>).cash).toLocaleString()}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-[var(--text-secondary)]">Open Positions</div>
                    <div className="font-medium">
                      {String((execResult.portfolio as Record<string, unknown>).open_positions)}
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        )}
      </div>

      {/* ── Position tracker (open/closed positions + charts) ── */}
      <PositionsSection refreshTrigger={posRefresh} />

      {/* ── Aggregate portfolio summary ──────────────────────── */}
      {portfolio ? (
        <PaperPortfolioCard portfolio={portfolio} />
      ) : (
        <div className="card text-center py-8">
          <p className="text-[var(--text-secondary)]">
            No paper portfolio data available yet. Execute a trade above to get started.
          </p>
        </div>
      )}

      {rlSummary && (
        <div className="card">
          <h3 className="font-semibold mb-3">RL Paper Portfolio Snapshot</h3>
          <div className="grid grid-cols-2 md:grid-cols-3 gap-3 text-sm">
            {Object.entries(rlSummary).map(([key, value]) => (
              <div key={key}>
                <div className="text-xs text-[var(--text-secondary)]">
                  {key.replace(/_/g, " ")}
                </div>
                <div className="font-medium">
                  {typeof value === "number" ? value.toFixed(2) : String(value)}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default function AnalysisDashboard() {
  return (
    <Suspense fallback={<div className="card text-center py-12"><p className="text-[var(--text-secondary)]">Loading analysis...</p></div>}>
      <AnalysisDashboardInner />
    </Suspense>
  );
}