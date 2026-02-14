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
  type FullAnalysisResponse,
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

/* ━━━━━━━━━━━━━━━ Portfolio Tab ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */

function PortfolioTab({
  portfolio,
  rlSummary,
}: {
  portfolio: FullAnalysisResponse["paper_portfolio"];
  rlSummary: Record<string, unknown> | null | undefined;
}) {
  return (
    <div className="space-y-6">
      {portfolio ? (
        <PaperPortfolioCard portfolio={portfolio} />
      ) : (
        <div className="card text-center py-8">
          <p className="text-[var(--text-secondary)]">
            No paper portfolio data available yet. Run more analyses to build
            the portfolio.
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
                  {typeof value === "number"
                    ? value.toFixed(2)
                    : String(value)}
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