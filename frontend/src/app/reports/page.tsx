"use client";

import { useState, useCallback } from "react";
import {
  generateFreshReport,
  generateReportFromTask,
  listReports,
  getReport,
  verifyReportIntegrity,
  type DecisionReport,
  type ReportListEntry,
  type ReportChartData,
  type ReportCounterfactual,
} from "@/lib/api";

// ── Shared Components ────────────────────────────────────────────

function AuditMetadata({ report }: { report: DecisionReport }) {
  const [open, setOpen] = useState(false);

  const versions = {
    ...(report.model_versions || {}),
    ...(report.ml_prediction?.model_versions || {}),
  };
  const hasVersions = Object.keys(versions).length > 0;
  const hasChecksum = !!report.checksum;

  if (!hasVersions && !hasChecksum && !report.report_id) return null;

  return (
    <div className="border border-zinc-800 rounded-lg overflow-hidden text-xs">
      <button
        onClick={() => setOpen(!open)}
        className="w-full flex items-center justify-between px-4 py-2 bg-zinc-900/50 hover:bg-zinc-800/60 transition-colors"
      >
        <span className="text-[var(--text-secondary)] font-medium tracking-wide uppercase">
          Audit &amp; Provenance
        </span>
        <span className="text-[var(--text-secondary)]">{open ? "▲" : "▼"}</span>
      </button>
      {open && (
        <div className="px-4 py-3 bg-zinc-900/30 space-y-2">
          <div className="grid grid-cols-2 md:grid-cols-3 gap-x-6 gap-y-2">
            <MetaField label="Report ID" value={report.report_id} mono />
            <MetaField
              label="Generated"
              value={
                report.generated_at
                  ? new Date(report.generated_at).toLocaleString()
                  : "—"
              }
            />
            <MetaField label="Mode" value={report.mode} />
            {hasChecksum && (
              <MetaField
                label="Checksum"
                value={report.checksum!.slice(0, 16) + "…"}
                mono
                title={report.checksum!}
              />
            )}
            {report.task_id && (
              <MetaField label="Task ID" value={report.task_id} mono />
            )}
          </div>

          {hasVersions && (
            <div className="pt-2 border-t border-zinc-800">
              <p className="text-[var(--text-secondary)] mb-1.5">Model Versions</p>
              <div className="flex flex-wrap gap-2">
                {Object.entries(versions).map(([name, ver]) => (
                  <span
                    key={name}
                    className="inline-flex items-center gap-1.5 px-2 py-0.5 bg-zinc-800 rounded border border-zinc-700"
                  >
                    <span className="text-zinc-400">{name}</span>
                    <span className="font-mono text-zinc-300">{String(ver).slice(0, 8)}</span>
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function MetaField({
  label,
  value,
  mono,
  title,
}: {
  label: string;
  value: string;
  mono?: boolean;
  title?: string;
}) {
  return (
    <div>
      <span className="text-[var(--text-secondary)]">{label}: </span>
      <span className={`${mono ? "font-mono" : ""} text-zinc-300`} title={title}>
        {value}
      </span>
    </div>
  );
}

function Badge({
  text,
  color,
}: {
  text: string;
  color: "green" | "yellow" | "orange" | "red" | "blue" | "gray";
}) {
  const colors = {
    green: "bg-emerald-900/40 text-emerald-400 border-emerald-800",
    yellow: "bg-yellow-900/40 text-yellow-400 border-yellow-800",
    orange: "bg-orange-900/40 text-orange-400 border-orange-800",
    red: "bg-red-900/40 text-red-400 border-red-800",
    blue: "bg-blue-900/40 text-blue-400 border-blue-800",
    gray: "bg-zinc-800 text-zinc-400 border-zinc-700",
  };
  return (
    <span
      className={`inline-block px-2 py-0.5 text-xs font-medium rounded border ${colors[color]}`}
    >
      {text}
    </span>
  );
}

function StatBox({
  label,
  value,
  sub,
}: {
  label: string;
  value: string | number;
  sub?: string;
}) {
  return (
    <div className="bg-[var(--card-bg)] border border-[var(--border-color)] rounded-lg p-4">
      <div className="text-xs text-[var(--text-secondary)] mb-1">{label}</div>
      <div className="text-xl font-bold">{value}</div>
      {sub && (
        <div className="text-xs text-[var(--text-secondary)] mt-1">{sub}</div>
      )}
    </div>
  );
}

function Card({
  title,
  children,
  badge,
}: {
  title: string;
  children: React.ReactNode;
  badge?: React.ReactNode;
}) {
  return (
    <div className="bg-[var(--card-bg)] border border-[var(--border-color)] rounded-lg">
      <div className="px-5 py-3 border-b border-[var(--border-color)] flex items-center justify-between">
        <h3 className="font-semibold">{title}</h3>
        {badge}
      </div>
      <div className="p-5">{children}</div>
    </div>
  );
}

function actionColor(action: string): "green" | "red" | "yellow" {
  if (action === "BUY") return "green";
  if (action === "SELL") return "red";
  return "yellow";
}

function strengthColor(strength: string): "green" | "yellow" | "red" | "gray" {
  if (strength === "STRONG") return "green";
  if (strength === "MODERATE") return "yellow";
  if (strength === "WEAK") return "red";
  return "gray";
}

// ── Tabs ─────────────────────────────────────────────────────────

const TABS = [
  { id: "generate", label: "Generate Report" },
  { id: "viewer", label: "Report Viewer" },
  { id: "counterfactuals", label: "Counterfactual Analysis" },
  { id: "history", label: "Report History" },
] as const;

type TabId = (typeof TABS)[number]["id"];

// ── Main Page ────────────────────────────────────────────────────

export default function ReportsPage() {
  const [tab, setTab] = useState<TabId>("generate");
  const [selectedReportId, setSelectedReportId] = useState<string | null>(null);

  const viewReport = useCallback(
    (reportId: string) => {
      setSelectedReportId(reportId);
      setTab("viewer");
    },
    []
  );

  const viewCounterfactuals = useCallback(
    (reportId: string) => {
      setSelectedReportId(reportId);
      setTab("counterfactuals");
    },
    []
  );

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">
          Decision Reports
        </h1>
        <p className="text-sm text-[var(--text-secondary)] mt-1">
          On-demand, point-in-time decision snapshots with charts, counterfactual analysis, and integrity verification.
        </p>
      </div>

      {/* Tab bar */}
      <div className="flex gap-1 border-b border-[var(--border-color)]">
        {TABS.map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`px-4 py-2 text-sm font-medium transition-colors ${
              tab === t.id
                ? "text-white border-b-2 border-blue-500"
                : "text-[var(--text-secondary)] hover:text-white"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* Tab content */}
      {tab === "generate" && <GenerateTab onReportGenerated={viewReport} />}
      {tab === "viewer" && (
        <ViewerTab
          reportId={selectedReportId}
          onViewCounterfactuals={viewCounterfactuals}
        />
      )}
      {tab === "counterfactuals" && (
        <CounterfactualsTab reportId={selectedReportId} />
      )}
      {tab === "history" && (
        <HistoryTab
          onViewReport={viewReport}
          onViewCounterfactuals={viewCounterfactuals}
        />
      )}
    </div>
  );
}

// ── Generate Tab ─────────────────────────────────────────────────

function GenerateTab({
  onReportGenerated,
}: {
  onReportGenerated: (reportId: string) => void;
}) {
  const [ticker, setTicker] = useState("");
  const [taskId, setTaskId] = useState("");
  const [mode, setMode] = useState<"fresh" | "task">("fresh");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastReport, setLastReport] = useState<DecisionReport | null>(null);

  const handleGenerate = useCallback(async () => {
    setLoading(true);
    setError(null);
    setLastReport(null);
    try {
      let report: DecisionReport;
      if (mode === "task" && taskId.trim()) {
        report = await generateReportFromTask(taskId.trim());
      } else if (ticker.trim()) {
        report = await generateFreshReport(ticker.trim().toUpperCase());
      } else {
        throw new Error("Enter a ticker symbol or task ID");
      }
      setLastReport(report);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Report generation failed");
    } finally {
      setLoading(false);
    }
  }, [mode, ticker, taskId]);

  return (
    <div className="space-y-6">
      <Card title="Generate Decision Report">
        <div className="space-y-4">
          {/* Mode toggle */}
          <div className="flex gap-2">
            <button
              onClick={() => setMode("fresh")}
              className={`px-3 py-1.5 text-sm rounded ${
                mode === "fresh"
                  ? "bg-blue-600 text-white"
                  : "bg-zinc-800 text-zinc-400"
              }`}
            >
              Fresh Analysis
            </button>
            <button
              onClick={() => setMode("task")}
              className={`px-3 py-1.5 text-sm rounded ${
                mode === "task"
                  ? "bg-blue-600 text-white"
                  : "bg-zinc-800 text-zinc-400"
              }`}
            >
              From Existing Task
            </button>
          </div>

          {/* Inputs */}
          {mode === "fresh" ? (
            <div className="flex gap-3 items-end">
              <div className="flex-1">
                <label className="block text-xs text-[var(--text-secondary)] mb-1">
                  Ticker Symbol
                </label>
                <input
                  type="text"
                  placeholder="e.g. AAPL, NVDA, TSLA"
                  value={ticker}
                  onChange={(e) => setTicker(e.target.value.toUpperCase())}
                  className="w-full px-3 py-2 bg-zinc-900 border border-zinc-700 rounded text-sm focus:outline-none focus:border-blue-500"
                  onKeyDown={(e) => e.key === "Enter" && handleGenerate()}
                />
              </div>
              <button
                onClick={handleGenerate}
                disabled={loading || !ticker.trim()}
                className="px-6 py-2 bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded text-sm font-medium transition-colors"
              >
                {loading ? "Generating..." : "Generate Report"}
              </button>
            </div>
          ) : (
            <div className="flex gap-3 items-end">
              <div className="flex-1">
                <label className="block text-xs text-[var(--text-secondary)] mb-1">
                  Task ID
                </label>
                <input
                  type="text"
                  placeholder="Paste task UUID from a completed analysis"
                  value={taskId}
                  onChange={(e) => setTaskId(e.target.value)}
                  className="w-full px-3 py-2 bg-zinc-900 border border-zinc-700 rounded text-sm focus:outline-none focus:border-blue-500"
                  onKeyDown={(e) => e.key === "Enter" && handleGenerate()}
                />
              </div>
              <button
                onClick={handleGenerate}
                disabled={loading || !taskId.trim()}
                className="px-6 py-2 bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded text-sm font-medium transition-colors"
              >
                {loading ? "Generating..." : "Generate Report"}
              </button>
            </div>
          )}

          <p className="text-xs text-[var(--text-secondary)]">
            {mode === "fresh"
              ? "Runs ML prediction + risk metrics on the spot. No prior analysis required."
              : "Generates a report from a completed analysis task. All agent outputs, debate, and ML/RL data are frozen at the time of report creation."}
          </p>

          {error && (
            <div className="p-3 bg-red-900/30 border border-red-800 rounded text-sm text-red-400">
              {error}
            </div>
          )}
        </div>
      </Card>

      {/* Quick result */}
      {lastReport && (
        <Card
          title="Report Generated Successfully"
          badge={<Badge text={lastReport.mode} color="blue" />}
        >
          <div className="space-y-4">
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              <StatBox label="Ticker" value={lastReport.ticker} />
              <StatBox
                label="Action"
                value={lastReport.action}
                sub={lastReport.confidence_label}
              />
              <StatBox
                label="Confidence"
                value={`${(lastReport.confidence * 100).toFixed(0)}%`}
                sub={lastReport.strength}
              />
              <StatBox
                label="Charts"
                value={lastReport.charts.length}
                sub="Generated"
              />
            </div>

            <div className="flex gap-2">
              <button
                onClick={() => onReportGenerated(lastReport.report_id)}
                className="px-4 py-2 bg-blue-600 hover:bg-blue-700 rounded text-sm font-medium"
              >
                View Full Report
              </button>
              <Badge text={`ID: ${lastReport.report_id.slice(0, 8)}...`} color="gray" />
            </div>
          </div>
        </Card>
      )}
    </div>
  );
}

// ── Viewer Tab ───────────────────────────────────────────────────

function ViewerTab({
  reportId,
  onViewCounterfactuals,
}: {
  reportId: string | null;
  onViewCounterfactuals: (reportId: string) => void;
}) {
  const [report, setReport] = useState<DecisionReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [manualId, setManualId] = useState("");
  const [integrityStatus, setIntegrityStatus] = useState<string | null>(null);

  const loadReport = useCallback(async (id: string) => {
    setLoading(true);
    setError(null);
    setIntegrityStatus(null);
    try {
      const r = await getReport(id);
      setReport(r);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load report");
    } finally {
      setLoading(false);
    }
  }, []);

  // Auto-load when reportId changes
  const [lastLoadedId, setLastLoadedId] = useState<string | null>(null);
  if (reportId && reportId !== lastLoadedId) {
    setLastLoadedId(reportId);
    loadReport(reportId);
  }

  const handleVerify = useCallback(async () => {
    if (!report) return;
    try {
      const result = await verifyReportIntegrity(report.report_id);
      setIntegrityStatus(
        result.integrity_valid
          ? "VALID — SHA-256 checksum matches"
          : "INVALID — Possible tampering detected!"
      );
    } catch {
      setIntegrityStatus("Verification failed");
    }
  }, [report]);

  if (!report && !loading && !error) {
    return (
      <Card title="Report Viewer">
        <div className="space-y-3">
          <p className="text-sm text-[var(--text-secondary)]">
            Enter a report ID or generate a new report to view it here.
          </p>
          <div className="flex gap-2">
            <input
              type="text"
              placeholder="Report ID"
              value={manualId}
              onChange={(e) => setManualId(e.target.value)}
              className="flex-1 px-3 py-2 bg-zinc-900 border border-zinc-700 rounded text-sm focus:outline-none focus:border-blue-500"
            />
            <button
              onClick={() => manualId.trim() && loadReport(manualId.trim())}
              className="px-4 py-2 bg-blue-600 hover:bg-blue-700 rounded text-sm"
            >
              Load
            </button>
          </div>
        </div>
      </Card>
    );
  }

  if (loading) {
    return (
      <div className="text-center py-12 text-[var(--text-secondary)]">
        Loading report...
      </div>
    );
  }

  if (error) {
    return (
      <div className="p-4 bg-red-900/30 border border-red-800 rounded text-red-400">
        {error}
      </div>
    );
  }

  if (!report) return null;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-xl font-bold flex items-center gap-3">
            {report.ticker}
            <Badge text={report.action} color={actionColor(report.action)} />
            <Badge text={report.strength} color={strengthColor(report.strength)} />
            <Badge text={report.mode} color="blue" />
          </h2>
          <p className="text-sm text-[var(--text-secondary)] mt-1">
            {report.generated_at
              ? new Date(report.generated_at).toLocaleString()
              : "—"}
            {report.data_window_start && report.data_window_end && (
              <span className="ml-3">
                Data: {report.data_window_start} → {report.data_window_end}
              </span>
            )}
          </p>
        </div>
        <div className="flex gap-2">
          <button
            onClick={handleVerify}
            className="px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 rounded text-xs"
          >
            Verify Integrity
          </button>
          <button
            onClick={() => onViewCounterfactuals(report.report_id)}
            className="px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 rounded text-xs"
          >
            Counterfactuals
          </button>
        </div>
      </div>

      {/* Audit metadata — collapsible */}
      <AuditMetadata report={report} />

      {integrityStatus && (
        <div
          className={`p-3 rounded text-sm ${
            integrityStatus.startsWith("VALID")
              ? "bg-emerald-900/30 border border-emerald-800 text-emerald-400"
              : "bg-red-900/30 border border-red-800 text-red-400"
          }`}
        >
          {integrityStatus}
        </div>
      )}

      {/* Decision summary */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        <StatBox
          label="Confidence"
          value={`${(report.confidence * 100).toFixed(0)}%`}
          sub={report.confidence_label}
        />
        <StatBox
          label="Paper P&L"
          value={`${report.paper_pnl_pct > 0 ? "+" : ""}${report.paper_pnl_pct}%`}
        />
        <StatBox
          label="Max Drawdown"
          value={`${report.paper_max_drawdown_pct}%`}
        />
        <StatBox
          label="Sharpe"
          value={report.paper_sharpe_proxy?.toFixed(2) ?? "N/A"}
        />
        <StatBox
          label="Turnover"
          value={report.paper_turnover}
          sub={`Costs: ${report.transaction_costs_pct}%`}
        />
      </div>

      {/* Rationale */}
      <Card title="Rationale">
        <p className="text-sm">{report.rationale}</p>
        {report.regime_context && (
          <p className="text-xs text-[var(--text-secondary)] mt-2">
            Regime: {report.regime_context}
          </p>
        )}
        {report.top_signals && report.top_signals.length > 0 && (
          <div className="mt-3">
            <p className="text-xs text-[var(--text-secondary)] mb-1">Top Signals:</p>
            <ul className="list-disc list-inside text-sm space-y-1">
              {report.top_signals.map((s, i) => (
                <li key={i}>{s}</li>
              ))}
            </ul>
          </div>
        )}
      </Card>

      {/* Agent outputs */}
      {report.agent_outputs && report.agent_outputs.length > 0 && (
        <Card title="Agent Outputs">
          <div className="space-y-3">
            {report.agent_outputs.map((a) => (
              <div
                key={a.agent_name}
                className="p-3 bg-zinc-900 rounded border border-zinc-800"
              >
                <div className="flex items-center justify-between mb-2">
                  <span className="font-medium text-sm">{a.display_name}</span>
                  <div className="flex items-center gap-2">
                    <Badge
                      text={a.stance}
                      color={
                        a.stance.includes("BULLISH")
                          ? "green"
                          : a.stance.includes("BEARISH")
                          ? "red"
                          : "yellow"
                      }
                    />
                    <span className="text-xs text-[var(--text-secondary)]">
                      {(a.confidence * 100).toFixed(0)}%
                    </span>
                  </div>
                </div>
                <p className="text-xs text-[var(--text-secondary)]">
                  {a.reasoning.slice(0, 200)}
                  {a.reasoning.length > 200 ? "..." : ""}
                </p>
                {a.key_findings && a.key_findings.length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-1">
                    {a.key_findings.slice(0, 3).map((f, i) => (
                      <Badge key={i} text={f.slice(0, 40)} color="gray" />
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        </Card>
      )}

      {/* ML Prediction */}
      {report.ml_prediction && (
        <Card title="ML Prediction">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-4">
            <StatBox
              label="Direction"
              value={report.ml_prediction.ensemble_direction}
            />
            <StatBox
              label="Magnitude"
              value={`${report.ml_prediction.ensemble_magnitude > 0 ? "+" : ""}${report.ml_prediction.ensemble_magnitude.toFixed(2)}%`}
            />
            <StatBox
              label="Confidence"
              value={`${(report.ml_prediction.ensemble_confidence * 100).toFixed(0)}%`}
            />
            <StatBox
              label="Horizon"
              value={`${report.ml_prediction.prediction_horizon_days}d`}
            />
          </div>
          {report.ml_prediction.model_predictions.length > 0 && (
            <div className="space-y-2">
              <p className="text-xs text-[var(--text-secondary)]">Individual Models:</p>
              {report.ml_prediction.model_predictions.map((m) => (
                <div
                  key={m.name}
                  className="flex items-center justify-between text-sm p-2 bg-zinc-900 rounded"
                >
                  <span className="font-mono text-xs">{m.name}</span>
                  <div className="flex items-center gap-3">
                    <Badge
                      text={m.direction}
                      color={m.direction === "UP" ? "green" : m.direction === "DOWN" ? "red" : "yellow"}
                    />
                    <span className="text-xs">
                      {m.magnitude > 0 ? "+" : ""}
                      {m.magnitude.toFixed(2)}%
                    </span>
                    <span className="text-xs text-[var(--text-secondary)]">
                      {(m.confidence * 100).toFixed(0)}%
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>
      )}

      {/* Risk metrics */}
      {report.risk_metrics && (
        <Card
          title="Risk Metrics"
          badge={
            <Badge
              text={report.risk_metrics.overall_risk_level}
              color={
                report.risk_metrics.risk_score < 30
                  ? "green"
                  : report.risk_metrics.risk_score < 60
                  ? "yellow"
                  : report.risk_metrics.risk_score < 80
                  ? "orange"
                  : "red"
              }
            />
          }
        >
          <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
            <StatBox
              label="VaR (95%)"
              value={`${report.risk_metrics.var_95_pct.toFixed(2)}%`}
            />
            <StatBox
              label="VaR (99%)"
              value={`${report.risk_metrics.var_99_pct.toFixed(2)}%`}
            />
            <StatBox
              label="Ann. Volatility"
              value={`${report.risk_metrics.annualized_volatility_pct.toFixed(1)}%`}
              sub={report.risk_metrics.volatility_regime}
            />
            <StatBox
              label="Beta"
              value={report.risk_metrics.beta.toFixed(2)}
            />
            <StatBox
              label="Max Drawdown"
              value={`${report.risk_metrics.max_drawdown_pct.toFixed(1)}%`}
            />
          </div>
        </Card>
      )}

      {/* Blending */}
      {report.blending && (
        <Card title="Signal Blending">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-4">
            <StatBox
              label="Blended Score"
              value={report.blending.blended_score.toFixed(3)}
            />
            <StatBox
              label="Debate Signal"
              value={report.blending.debate_signal.toFixed(3)}
            />
            <StatBox
              label="ML Signal"
              value={report.blending.ml_signal.toFixed(3)}
            />
            <StatBox
              label="RL Signal"
              value={report.blending.rl_signal.toFixed(3)}
            />
          </div>
          {report.blending.guards_applied && (
            <div className="flex gap-2 flex-wrap">
              {Object.entries(report.blending.guards_applied).map(([k, v]) => (
                <Badge
                  key={k}
                  text={`${k}: ${v ? "YES" : "NO"}`}
                  color={v ? "red" : "green"}
                />
              ))}
            </div>
          )}
        </Card>
      )}

      {/* Charts */}
      {report.charts && report.charts.length > 0 && (
        <Card title={`Charts (${report.charts.length})`}>
          <div className="space-y-6">
            {report.charts.map((chart) => (
              <ChartDisplay key={chart.chart_type} chart={chart} />
            ))}
          </div>
        </Card>
      )}

      {/* Footer */}
      <div className="text-xs text-[var(--text-secondary)] border-t border-[var(--border-color)] pt-3 flex justify-between">
        <span>Report ID: {report.report_id}</span>
        <span>Checksum: {report.checksum?.slice(0, 16)}...</span>
      </div>
    </div>
  );
}

// ── Chart Display ────────────────────────────────────────────────

function ChartDisplay({ chart }: { chart: ReportChartData }) {
  return (
    <div>
      <div className="flex items-center justify-between mb-2">
        <h4 className="text-sm font-medium">{chart.title}</h4>
        <span className="text-xs text-[var(--text-secondary)]">
          {chart.chart_type}
        </span>
      </div>
      <p className="text-xs text-[var(--text-secondary)] mb-2">
        {chart.description}
      </p>
      {chart.image_base64 ? (
        <img
          src={`data:image/${chart.format || "png"};base64,${chart.image_base64}`}
          alt={chart.title}
          className="w-full rounded border border-zinc-800"
          style={{ maxWidth: chart.width || 900 }}
        />
      ) : (
        <div className="h-48 bg-zinc-900 rounded flex items-center justify-center text-sm text-zinc-500">
          Chart data unavailable
        </div>
      )}
    </div>
  );
}

// ── Counterfactuals Tab ──────────────────────────────────────────

function CounterfactualsTab({
  reportId,
}: {
  reportId: string | null;
}) {
  const [report, setReport] = useState<DecisionReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [manualId, setManualId] = useState("");

  const loadReport = useCallback(async (id: string) => {
    setLoading(true);
    setError(null);
    try {
      const r = await getReport(id);
      setReport(r);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load report");
    } finally {
      setLoading(false);
    }
  }, []);

  const [lastLoadedId, setLastLoadedId] = useState<string | null>(null);
  if (reportId && reportId !== lastLoadedId) {
    setLastLoadedId(reportId);
    loadReport(reportId);
  }

  if (!report && !loading && !error) {
    return (
      <Card title="Counterfactual Analysis">
        <div className="space-y-3">
          <p className="text-sm text-[var(--text-secondary)]">
            Explore &ldquo;what-if&rdquo; scenarios — how would the decision change under different conditions?
          </p>
          <div className="flex gap-2">
            <input
              type="text"
              placeholder="Report ID"
              value={manualId}
              onChange={(e) => setManualId(e.target.value)}
              className="flex-1 px-3 py-2 bg-zinc-900 border border-zinc-700 rounded text-sm focus:outline-none focus:border-blue-500"
            />
            <button
              onClick={() => manualId.trim() && loadReport(manualId.trim())}
              className="px-4 py-2 bg-blue-600 hover:bg-blue-700 rounded text-sm"
            >
              Load
            </button>
          </div>
        </div>
      </Card>
    );
  }

  if (loading) {
    return (
      <div className="text-center py-12 text-[var(--text-secondary)]">
        Loading counterfactual analysis...
      </div>
    );
  }

  if (error) {
    return (
      <div className="p-4 bg-red-900/30 border border-red-800 rounded text-red-400">
        {error}
      </div>
    );
  }

  if (!report) return null;

  const counterfactuals = report.counterfactuals || [];
  const changed = counterfactuals.filter((c) => c.action_changed);
  const stable = counterfactuals.filter((c) => !c.action_changed);

  return (
    <div className="space-y-6">
      {/* Summary */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatBox label="Ticker" value={report.ticker} />
        <StatBox label="Current Action" value={report.action} />
        <StatBox label="Scenarios Tested" value={counterfactuals.length} />
        <StatBox
          label="Action Changed"
          value={`${changed.length} / ${counterfactuals.length}`}
          sub={
            changed.length === 0
              ? "Highly stable"
              : changed.length <= 2
              ? "Moderately stable"
              : "Sensitive"
          }
        />
      </div>

      {/* Decision stability indicator */}
      <Card title="Decision Stability">
        <div className="space-y-2">
          <div className="flex items-center gap-3">
            <div className="flex-1 bg-zinc-800 rounded-full h-3 overflow-hidden">
              <div
                className={`h-full rounded-full ${
                  changed.length === 0
                    ? "bg-emerald-500"
                    : changed.length <= 2
                    ? "bg-yellow-500"
                    : "bg-red-500"
                }`}
                style={{
                  width: `${((counterfactuals.length - changed.length) / Math.max(1, counterfactuals.length)) * 100}%`,
                }}
              />
            </div>
            <span className="text-sm font-mono">
              {(
                ((counterfactuals.length - changed.length) /
                  Math.max(1, counterfactuals.length)) *
                100
              ).toFixed(0)}
              % stable
            </span>
          </div>
        </div>
      </Card>

      {/* Scenarios that changed */}
      {changed.length > 0 && (
        <Card title="Scenarios That Changed the Decision" badge={<Badge text={`${changed.length}`} color="red" />}>
          <div className="space-y-3">
            {changed.map((cf) => (
              <CounterfactualCard key={cf.scenario_name} cf={cf} />
            ))}
          </div>
        </Card>
      )}

      {/* Stable scenarios */}
      {stable.length > 0 && (
        <Card title="Decision Remained Stable" badge={<Badge text={`${stable.length}`} color="green" />}>
          <div className="space-y-3">
            {stable.map((cf) => (
              <CounterfactualCard key={cf.scenario_name} cf={cf} />
            ))}
          </div>
        </Card>
      )}

      {/* Sensitivity chart if present */}
      {report.charts && (() => {
        const sensitivityChart = report.charts.find(
          (c) => c.chart_type === "counterfactual_sensitivity"
        );
        return sensitivityChart ? (
          <Card title="Sensitivity Visualization">
            <ChartDisplay chart={sensitivityChart} />
          </Card>
        ) : null;
      })()}
    </div>
  );
}

function CounterfactualCard({ cf }: { cf: ReportCounterfactual }) {
  return (
    <div className="p-4 bg-zinc-900 rounded border border-zinc-800">
      <div className="flex items-center justify-between mb-2">
        <span className="font-medium text-sm">{cf.scenario_name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase())}</span>
        <div className="flex items-center gap-2">
          {cf.action_changed ? (
            <>
              <Badge text={cf.original_action} color="gray" />
              <span className="text-xs">→</span>
              <Badge text={cf.changed_action} color={actionColor(cf.changed_action)} />
            </>
          ) : (
            <Badge text="STABLE" color="green" />
          )}
        </div>
      </div>
      <p className="text-sm text-[var(--text-secondary)] mb-2">
        <strong>If:</strong> {cf.condition}
      </p>
      <p className="text-xs text-[var(--text-secondary)]">{cf.explanation}</p>
      <div className="mt-2 flex items-center gap-3">
        <Badge
          text={`Confidence Δ: ${cf.confidence_delta > 0 ? "+" : ""}${(cf.confidence_delta * 100).toFixed(0)}%`}
          color={Math.abs(cf.confidence_delta) > 0.1 ? "orange" : "gray"}
        />
        <Badge
          text={`Risk: ${cf.risk_impact}`}
          color={
            cf.risk_impact === "critical"
              ? "red"
              : cf.risk_impact === "high"
              ? "orange"
              : cf.risk_impact === "medium"
              ? "yellow"
              : "green"
          }
        />
      </div>
    </div>
  );
}

// ── History Tab ──────────────────────────────────────────────────

function HistoryTab({
  onViewReport,
  onViewCounterfactuals,
}: {
  onViewReport: (reportId: string) => void;
  onViewCounterfactuals: (reportId: string) => void;
}) {
  const [reports, setReports] = useState<ReportListEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [filterTicker, setFilterTicker] = useState("");
  const [verifyResults, setVerifyResults] = useState<Record<string, boolean | null>>({});

  const loadList = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const result = await listReports(
        filterTicker.trim() || undefined,
        100
      );
      setReports(result.reports);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load reports");
    } finally {
      setLoading(false);
    }
  }, [filterTicker]);

  // Load on mount       
  const [mounted, setMounted] = useState(false);
  if (!mounted) {
    setMounted(true);
    loadList();
  }

  const handleVerify = useCallback(async (reportId: string) => {
    try {
      const result = await verifyReportIntegrity(reportId);
      setVerifyResults((prev) => ({ ...prev, [reportId]: result.integrity_valid }));
    } catch {
      setVerifyResults((prev) => ({ ...prev, [reportId]: false }));
    }
  }, []);

  return (
    <div className="space-y-4">
      {/* Filter */}
      <div className="flex gap-3 items-end">
        <div className="flex-1">
          <label className="block text-xs text-[var(--text-secondary)] mb-1">
            Filter by Ticker
          </label>
          <input
            type="text"
            placeholder="e.g. AAPL (leave empty for all)"
            value={filterTicker}
            onChange={(e) => setFilterTicker(e.target.value.toUpperCase())}
            className="w-full px-3 py-2 bg-zinc-900 border border-zinc-700 rounded text-sm focus:outline-none focus:border-blue-500"
          />
        </div>
        <button
          onClick={loadList}
          disabled={loading}
          className="px-4 py-2 bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded text-sm"
        >
          {loading ? "Loading..." : "Search"}
        </button>
      </div>

      {error && (
        <div className="p-3 bg-red-900/30 border border-red-800 rounded text-sm text-red-400">
          {error}
        </div>
      )}

      {/* Reports table */}
      {reports.length > 0 ? (
        <div className="bg-[var(--card-bg)] border border-[var(--border-color)] rounded-lg overflow-hidden">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-[var(--border-color)] text-left text-xs text-[var(--text-secondary)]">
                <th className="px-4 py-3">Ticker</th>
                <th className="px-4 py-3">Action</th>
                <th className="px-4 py-3">Confidence</th>
                <th className="px-4 py-3">Mode</th>
                <th className="px-4 py-3">Generated</th>
                <th className="px-4 py-3">Integrity</th>
                <th className="px-4 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody>
              {reports.map((r) => (
                <tr
                  key={r.report_id}
                  className="border-b border-zinc-800/50 hover:bg-zinc-800/30"
                >
                  <td className="px-4 py-3 font-mono font-medium">
                    {r.ticker}
                  </td>
                  <td className="px-4 py-3">
                    <Badge text={r.action} color={actionColor(r.action)} />
                  </td>
                  <td className="px-4 py-3">
                    {(r.confidence * 100).toFixed(0)}%
                  </td>
                  <td className="px-4 py-3">
                    <Badge text={r.mode} color="blue" />
                  </td>
                  <td className="px-4 py-3 text-xs text-[var(--text-secondary)]">
                    {new Date(r.generated_at).toLocaleString()}
                  </td>
                  <td className="px-4 py-3">
                    {verifyResults[r.report_id] === true && (
                      <Badge text="VALID" color="green" />
                    )}
                    {verifyResults[r.report_id] === false && (
                      <Badge text="INVALID" color="red" />
                    )}
                    {verifyResults[r.report_id] === undefined && (
                      <button
                        onClick={() => handleVerify(r.report_id)}
                        className="text-xs text-[var(--text-secondary)] hover:text-white"
                      >
                        Verify
                      </button>
                    )}
                  </td>
                  <td className="px-4 py-3 text-right">
                    <div className="flex gap-2 justify-end">
                      <button
                        onClick={() => onViewReport(r.report_id)}
                        className="px-2 py-1 bg-zinc-800 hover:bg-zinc-700 rounded text-xs"
                      >
                        View
                      </button>
                      <button
                        onClick={() => onViewCounterfactuals(r.report_id)}
                        className="px-2 py-1 bg-zinc-800 hover:bg-zinc-700 rounded text-xs"
                      >
                        What-If
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        !loading && (
          <div className="text-center py-12 text-[var(--text-secondary)]">
            No reports found. Generate one in the &ldquo;Generate Report&rdquo; tab.
          </div>
        )
      )}
    </div>
  );
}
