"use client";

import { useState, useEffect, useCallback } from "react";
import {
  getRiskProfile,
  getPortfolioRisk,
  getRiskAlerts,
  getRiskLimits,
  listStressScenarios,
  runStressTest,
  runAllStressTests,
  getAuditEntries,
  getAuditStats,
  verifyAuditEntry,
  explainPrediction,
  type RiskProfile,
  type PortfolioRisk,
  type RiskAlert,
  type RiskLimit,
  type StressScenario,
  type StressTestResult,
  type AuditEntry,
  type AuditStats,
  type PredictionExplanation,
} from "@/lib/api";

// ── Shared Components ────────────────────────────────────────────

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

function ratingColor(rating: string): "green" | "yellow" | "orange" | "red" {
  switch (rating) {
    case "LOW":
      return "green";
    case "MODERATE":
      return "yellow";
    case "HIGH":
      return "orange";
    case "EXTREME":
      return "red";
    default:
      return "gray" as "yellow";
  }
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
  className,
}: {
  title?: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`bg-[var(--card-bg)] border border-[var(--border-color)] rounded-lg p-5 ${className || ""}`}
    >
      {title && <h3 className="text-sm font-semibold mb-3">{title}</h3>}
      {children}
    </div>
  );
}

// ── Mini SVG Price Chart ─────────────────────────────────────────

function PricePath({ data, width = 400, height = 120 }: { data: number[]; width?: number; height?: number }) {
  if (!data || data.length < 2) return null;
  const min = Math.min(...data);
  const max = Math.max(...data);
  const range = max - min || 1;
  const points = data
    .map((v, i) => {
      const x = (i / (data.length - 1)) * width;
      const y = height - ((v - min) / range) * (height - 10) - 5;
      return `${x},${y}`;
    })
    .join(" ");

  const startPrice = data[0];
  const endPrice = data[data.length - 1];
  const isDown = endPrice < startPrice;

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full"
      style={{ maxHeight: height }}
    >
      <polyline
        points={points}
        fill="none"
        stroke={isDown ? "#ef4444" : "#22c55e"}
        strokeWidth="2"
      />
      {/* start/end labels */}
      <text x="4" y="12" fill="#888" fontSize="10">
        ${startPrice.toFixed(0)}
      </text>
      <text
        x={width - 4}
        y={height - 4}
        fill="#888"
        fontSize="10"
        textAnchor="end"
      >
        ${endPrice.toFixed(0)}
      </text>
    </svg>
  );
}

// ── Risk Score Gauge ─────────────────────────────────────────────

function RiskGauge({ score, rating }: { score: number; rating: string }) {
  const pct = Math.min(100, Math.max(0, score));
  const color =
    pct >= 75
      ? "#ef4444"
      : pct >= 50
        ? "#f97316"
        : pct >= 25
          ? "#eab308"
          : "#22c55e";
  return (
    <div className="flex items-center gap-3">
      <div className="flex-1 h-3 bg-zinc-800 rounded-full overflow-hidden">
        <div
          className="h-full rounded-full transition-all duration-500"
          style={{ width: `${pct}%`, backgroundColor: color }}
        />
      </div>
      <span className="text-sm font-bold" style={{ color }}>
        {score.toFixed(0)}
      </span>
      <Badge text={rating} color={ratingColor(rating)} />
    </div>
  );
}

// ── Tab 1: Risk Overview ─────────────────────────────────────────

function RiskOverviewTab() {
  const [ticker, setTicker] = useState("");
  const [profile, setProfile] = useState<RiskProfile | null>(null);
  const [alerts, setAlerts] = useState<RiskAlert[]>([]);
  const [limits, setLimits] = useState<RiskLimit[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const loadProfile = useCallback(async () => {
    if (!ticker.trim()) return;
    setLoading(true);
    setError("");
    try {
      const [p, a, l] = await Promise.all([
        getRiskProfile(ticker),
        getRiskAlerts(ticker),
        getRiskLimits(),
      ]);
      setProfile(p);
      setAlerts(a.alerts);
      setLimits(l.limits);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Failed to load risk profile");
    } finally {
      setLoading(false);
    }
  }, [ticker]);

  return (
    <div className="space-y-6">
      {/* Search */}
      <div className="flex gap-3">
        <input
          className="flex-1 bg-zinc-900 border border-zinc-700 rounded px-3 py-2 text-sm"
          placeholder="Enter ticker (e.g. AAPL)"
          value={ticker}
          onChange={(e) => setTicker(e.target.value.toUpperCase())}
          onKeyDown={(e) => e.key === "Enter" && loadProfile()}
        />
        <button
          onClick={loadProfile}
          disabled={loading || !ticker.trim()}
          className="bg-blue-600 hover:bg-blue-700 disabled:opacity-50 px-4 py-2 rounded text-sm font-medium"
        >
          {loading ? "Analyzing..." : "Analyze Risk"}
        </button>
      </div>

      {error && (
        <div className="text-red-400 text-sm bg-red-900/20 border border-red-800 rounded p-3">
          {error}
        </div>
      )}

      {profile && (
        <>
          {/* Risk Score */}
          <Card title={`${profile.ticker} — Risk Score`}>
            <RiskGauge score={profile.risk_score} rating={profile.risk_rating} />
            <div className="text-xs text-[var(--text-secondary)] mt-2">
              Computed {new Date(profile.computed_at).toLocaleString()}
            </div>
          </Card>

          {/* Metric Grid */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <StatBox
              label="VaR (95%)"
              value={`${profile.var_95.toFixed(2)}%`}
              sub="Daily potential loss"
            />
            <StatBox
              label="VaR (99%)"
              value={`${profile.var_99.toFixed(2)}%`}
              sub="Extreme daily loss"
            />
            <StatBox
              label="CVaR"
              value={`${profile.cvar.toFixed(2)}%`}
              sub="Expected shortfall"
            />
            <StatBox
              label="Volatility"
              value={`${profile.annualized_volatility.toFixed(1)}%`}
              sub={`${profile.volatility_regime} / ${profile.volatility_trend}`}
            />
            <StatBox
              label="Current Drawdown"
              value={`${profile.current_drawdown.toFixed(1)}%`}
              sub="From recent peak"
            />
            <StatBox
              label="Max Drawdown"
              value={`${profile.max_drawdown.toFixed(1)}%`}
              sub="Worst 2yr drawdown"
            />
            <StatBox
              label="Beta"
              value={profile.beta.toFixed(2)}
              sub="vs. SPY"
            />
            <StatBox
              label="Alpha"
              value={`${profile.alpha.toFixed(2)}%`}
              sub="Annualized excess return"
            />
          </div>

          {/* Alerts */}
          {alerts.length > 0 && (
            <Card title="Risk Alerts">
              <div className="space-y-2">
                {alerts.map((a, i) => (
                  <div
                    key={i}
                    className={`flex items-center justify-between p-2 rounded text-sm ${
                      a.severity === "critical"
                        ? "bg-red-900/30 border border-red-800"
                        : "bg-yellow-900/30 border border-yellow-800"
                    }`}
                  >
                    <span>
                      <Badge
                        text={a.severity.toUpperCase()}
                        color={a.severity === "critical" ? "red" : "yellow"}
                      />{" "}
                      {a.message}
                    </span>
                    <span className="text-xs text-[var(--text-secondary)]">
                      {a.metric}: {a.value.toFixed(2)}
                    </span>
                  </div>
                ))}
              </div>
            </Card>
          )}

          {/* Limits */}
          <Card title="Active Risk Limits">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-[var(--text-secondary)] text-xs">
                  <th className="text-left py-1">Metric</th>
                  <th className="text-left py-1">Threshold</th>
                  <th className="text-left py-1">Direction</th>
                  <th className="text-left py-1">Severity</th>
                </tr>
              </thead>
              <tbody>
                {limits.map((l, i) => (
                  <tr key={i} className="border-t border-zinc-800">
                    <td className="py-1">{l.metric}</td>
                    <td className="py-1">{l.threshold}</td>
                    <td className="py-1">{l.direction}</td>
                    <td className="py-1">
                      <Badge
                        text={l.severity}
                        color={l.severity === "critical" ? "red" : "yellow"}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>

          {profile.errors.length > 0 && (
            <div className="text-xs text-orange-400">
              Warnings: {profile.errors.join("; ")}
            </div>
          )}
        </>
      )}
    </div>
  );
}

// ── Tab 2: Stress Testing ────────────────────────────────────────

function StressTestingTab() {
  const [ticker, setTicker] = useState("");
  const [scenarios, setScenarios] = useState<StressScenario[]>([]);
  const [selectedScenario, setSelectedScenario] = useState("market_crash");
  const [results, setResults] = useState<StressTestResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    listStressScenarios().then((r) => setScenarios(r.scenarios)).catch(() => {});
  }, []);

  const runSingle = async () => {
    if (!ticker.trim()) return;
    setLoading(true);
    setError("");
    try {
      const r = await runStressTest(ticker, selectedScenario);
      setResults([r]);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Stress test failed");
    } finally {
      setLoading(false);
    }
  };

  const runAll = async () => {
    if (!ticker.trim()) return;
    setLoading(true);
    setError("");
    try {
      const r = await runAllStressTests(ticker);
      setResults(r.results);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Stress tests failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex gap-3 flex-wrap">
        <input
          className="bg-zinc-900 border border-zinc-700 rounded px-3 py-2 text-sm w-32"
          placeholder="Ticker"
          value={ticker}
          onChange={(e) => setTicker(e.target.value.toUpperCase())}
        />
        <select
          className="bg-zinc-900 border border-zinc-700 rounded px-3 py-2 text-sm"
          value={selectedScenario}
          onChange={(e) => setSelectedScenario(e.target.value)}
        >
          {scenarios.map((s) => (
            <option key={s.id} value={s.id}>
              {s.name}
            </option>
          ))}
        </select>
        <button
          onClick={runSingle}
          disabled={loading || !ticker.trim()}
          className="bg-orange-600 hover:bg-orange-700 disabled:opacity-50 px-4 py-2 rounded text-sm font-medium"
        >
          {loading ? "Running..." : "Run Scenario"}
        </button>
        <button
          onClick={runAll}
          disabled={loading || !ticker.trim()}
          className="bg-red-600 hover:bg-red-700 disabled:opacity-50 px-4 py-2 rounded text-sm font-medium"
        >
          Run All Scenarios
        </button>
      </div>

      {error && (
        <div className="text-red-400 text-sm bg-red-900/20 border border-red-800 rounded p-3">
          {error}
        </div>
      )}

      {results.map((r, i) => (
        <Card key={i} title={r.scenario_name} className="space-y-4">
          <div className="flex items-center gap-3 mb-2">
            <RiskGauge score={r.risk_score} rating={r.risk_rating} />
          </div>

          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <StatBox
              label="Max Drawdown"
              value={`${(r.max_drawdown_pct * 100).toFixed(1)}%`}
            />
            <StatBox
              label="Final Return"
              value={`${(r.final_return_pct * 100).toFixed(1)}%`}
            />
            <StatBox
              label="Stressed VaR"
              value={`${(r.stressed_var_95 * 100).toFixed(2)}%`}
            />
            <StatBox
              label="Stressed Vol"
              value={`${(r.stressed_volatility * 100).toFixed(1)}%`}
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <div className="text-xs text-[var(--text-secondary)] mb-1">
                Recommendation Change
              </div>
              <div className="flex gap-2 items-center text-sm">
                <Badge
                  text={r.recommendation_before}
                  color={
                    r.recommendation_before === "BUY"
                      ? "green"
                      : r.recommendation_before === "SELL"
                        ? "red"
                        : "gray"
                  }
                />
                <span>→</span>
                <Badge
                  text={r.recommendation_after}
                  color={
                    r.recommendation_after === "BUY"
                      ? "green"
                      : r.recommendation_after === "SELL"
                        ? "red"
                        : "gray"
                  }
                />
              </div>
            </div>
            <div>
              <div className="text-xs text-[var(--text-secondary)] mb-1">
                Recovery
              </div>
              <div className="text-sm">
                {r.days_to_recover} days, {(r.recovery_pct * 100).toFixed(0)}%
                recovered
              </div>
            </div>
          </div>

          {r.price_path.length > 0 && (
            <div>
              <div className="text-xs text-[var(--text-secondary)] mb-1">
                Simulated Price Path
              </div>
              <PricePath data={r.price_path} />
            </div>
          )}

          {r.errors.length > 0 && (
            <div className="text-xs text-orange-400">
              Errors: {r.errors.join("; ")}
            </div>
          )}
        </Card>
      ))}
    </div>
  );
}

// ── Tab 3: Model Explainability ──────────────────────────────────

function ExplainabilityTab() {
  const [ticker, setTicker] = useState("");
  const [explanation, setExplanation] = useState<PredictionExplanation | null>(
    null
  );
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const loadExplanation = async () => {
    if (!ticker.trim()) return;
    setLoading(true);
    setError("");
    try {
      const e = await explainPrediction(ticker);
      setExplanation(e);
    } catch (e: unknown) {
      setError(
        e instanceof Error ? e.message : "Failed to generate explanation"
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex gap-3">
        <input
          className="flex-1 bg-zinc-900 border border-zinc-700 rounded px-3 py-2 text-sm"
          placeholder="Enter ticker (e.g. AAPL)"
          value={ticker}
          onChange={(e) => setTicker(e.target.value.toUpperCase())}
          onKeyDown={(e) => e.key === "Enter" && loadExplanation()}
        />
        <button
          onClick={loadExplanation}
          disabled={loading || !ticker.trim()}
          className="bg-purple-600 hover:bg-purple-700 disabled:opacity-50 px-4 py-2 rounded text-sm font-medium"
        >
          {loading ? "Explaining..." : "Explain Prediction"}
        </button>
      </div>

      {error && (
        <div className="text-red-400 text-sm bg-red-900/20 border border-red-800 rounded p-3">
          {error}
        </div>
      )}

      {explanation && (
        <>
          {/* Direction + Confidence */}
          <Card title={`${explanation.ticker} — ML Prediction Explanation`}>
            <div className="flex gap-4 items-center mb-4">
              <Badge
                text={explanation.direction}
                color={
                  explanation.direction === "UP"
                    ? "green"
                    : explanation.direction === "DOWN"
                      ? "red"
                      : "gray"
                }
              />
              <span className="text-lg font-bold">
                {(explanation.confidence * 100).toFixed(0)}% confidence
              </span>
            </div>
            <p className="text-sm text-[var(--text-secondary)] leading-relaxed">
              {explanation.narrative}
            </p>
          </Card>

          {/* Feature Contributions */}
          <Card title="Top Feature Contributions">
            <div className="space-y-2">
              {Object.entries(explanation.top_features).map(([feat, imp]) => (
                <div key={feat} className="flex items-center gap-3">
                  <span className="text-sm w-48 truncate" title={feat}>
                    {feat.replace(/_/g, " ")}
                  </span>
                  <div className="flex-1 h-2 bg-zinc-800 rounded-full overflow-hidden">
                    <div
                      className="h-full rounded-full bg-blue-500"
                      style={{ width: `${Math.min(100, Math.abs(imp) * 500)}%` }}
                    />
                  </div>
                  <span className="text-xs text-[var(--text-secondary)] w-16 text-right">
                    {(imp * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>
          </Card>

          {/* Model Agreement */}
          <Card title="Model Contributions">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {Object.entries(explanation.model_contributions).map(
                ([name, contrib]) => (
                  <div
                    key={name}
                    className="flex items-center justify-between p-2 bg-zinc-900 rounded"
                  >
                    <span className="text-sm font-medium">{name}</span>
                    <div className="flex items-center gap-2">
                      <Badge
                        text={contrib.direction}
                        color={
                          contrib.direction === "UP"
                            ? "green"
                            : contrib.direction === "DOWN"
                              ? "red"
                              : "gray"
                        }
                      />
                      <span className="text-xs text-[var(--text-secondary)]">
                        {(contrib.confidence * 100).toFixed(0)}%
                      </span>
                    </div>
                  </div>
                )
              )}
            </div>
          </Card>

          {/* Factors */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <Card title="Supporting Factors">
              <ul className="space-y-1 text-sm">
                {explanation.factors_for.length > 0 ? (
                  explanation.factors_for.map((f, i) => (
                    <li key={i} className="text-emerald-400">
                      + {f}
                    </li>
                  ))
                ) : (
                  <li className="text-[var(--text-secondary)]">None identified</li>
                )}
              </ul>
            </Card>
            <Card title="Counterbalancing Factors">
              <ul className="space-y-1 text-sm">
                {explanation.factors_against.length > 0 ? (
                  explanation.factors_against.map((f, i) => (
                    <li key={i} className="text-red-400">
                      − {f}
                    </li>
                  ))
                ) : (
                  <li className="text-[var(--text-secondary)]">None identified</li>
                )}
              </ul>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}

// ── Tab 4: Audit Trail ───────────────────────────────────────────

function AuditTrailTab() {
  const [entries, setEntries] = useState<AuditEntry[]>([]);
  const [stats, setStats] = useState<AuditStats | null>(null);
  const [filter, setFilter] = useState({ ticker: "", event_type: "" });
  const [verifyResult, setVerifyResult] = useState<{
    id: string;
    valid: boolean;
  } | null>(null);
  const [loading, setLoading] = useState(false);
  const [expanded, setExpanded] = useState<string | null>(null);

  const loadAudit = useCallback(async () => {
    setLoading(true);
    try {
      const [e, s] = await Promise.all([
        getAuditEntries({
          ticker: filter.ticker || undefined,
          event_type: filter.event_type || undefined,
          limit: 200,
        }),
        getAuditStats(),
      ]);
      setEntries(e.entries);
      setStats(s);
    } catch {
      /* ignore */
    } finally {
      setLoading(false);
    }
  }, [filter]);

  useEffect(() => {
    loadAudit();
  }, [loadAudit]);

  const doVerify = async (id: string) => {
    try {
      const r = await verifyAuditEntry(id);
      setVerifyResult({ id, valid: r.integrity_valid });
    } catch {
      setVerifyResult({ id, valid: false });
    }
  };

  return (
    <div className="space-y-6">
      {/* Stats */}
      {stats && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <StatBox label="Total Entries" value={stats.total_entries} />
          <StatBox
            label="Event Types"
            value={Object.keys(stats.by_event_type).length}
          />
          <StatBox
            label="Components"
            value={Object.keys(stats.by_component).length}
          />
          <StatBox
            label="Tickers Tracked"
            value={Object.keys(stats.by_ticker).length}
          />
        </div>
      )}

      {/* Filters */}
      <div className="flex gap-3 flex-wrap">
        <input
          className="bg-zinc-900 border border-zinc-700 rounded px-3 py-2 text-sm w-32"
          placeholder="Ticker"
          value={filter.ticker}
          onChange={(e) =>
            setFilter((f) => ({ ...f, ticker: e.target.value.toUpperCase() }))
          }
        />
        <input
          className="bg-zinc-900 border border-zinc-700 rounded px-3 py-2 text-sm w-48"
          placeholder="Event type"
          value={filter.event_type}
          onChange={(e) =>
            setFilter((f) => ({ ...f, event_type: e.target.value }))
          }
        />
        <button
          onClick={loadAudit}
          disabled={loading}
          className="bg-zinc-700 hover:bg-zinc-600 px-4 py-2 rounded text-sm"
        >
          {loading ? "Loading..." : "Filter"}
        </button>
      </div>

      {/* Verify result */}
      {verifyResult && (
        <div
          className={`text-sm p-2 rounded ${
            verifyResult.valid
              ? "bg-emerald-900/30 text-emerald-400 border border-emerald-800"
              : "bg-red-900/30 text-red-400 border border-red-800"
          }`}
        >
          Entry {verifyResult.id.slice(0, 8)}...:{" "}
          {verifyResult.valid ? "Integrity VALID" : "Integrity FAILED"}
        </div>
      )}

      {/* Entries */}
      <div className="space-y-1">
        {entries.length === 0 && !loading && (
          <p className="text-[var(--text-secondary)] text-sm">
            No audit entries found. Run an analysis to generate audit trail
            data.
          </p>
        )}
        {entries.map((e) => (
          <div
            key={e.audit_id}
            className="bg-zinc-900 border border-zinc-800 rounded text-sm"
          >
            <div
              className="flex items-center justify-between px-3 py-2 cursor-pointer hover:bg-zinc-800"
              onClick={() =>
                setExpanded(expanded === e.audit_id ? null : e.audit_id)
              }
            >
              <div className="flex items-center gap-2">
                <Badge text={e.event_type} color="blue" />
                <span className="font-medium">{e.action}</span>
                {e.ticker && <Badge text={e.ticker} color="gray" />}
              </div>
              <div className="flex items-center gap-2">
                <span className="text-xs text-[var(--text-secondary)]">
                  {e.component}
                </span>
                <span className="text-xs text-[var(--text-secondary)]">
                  {new Date(e.timestamp).toLocaleString()}
                </span>
                <button
                  onClick={(ev) => {
                    ev.stopPropagation();
                    doVerify(e.audit_id);
                  }}
                  className="text-xs text-blue-400 hover:text-blue-300"
                >
                  verify
                </button>
              </div>
            </div>
            {expanded === e.audit_id && (
              <div className="px-3 pb-3 space-y-2 border-t border-zinc-800 pt-2">
                <div className="text-xs">
                  <span className="text-[var(--text-secondary)]">ID: </span>
                  {e.audit_id}
                </div>
                {e.task_id && (
                  <div className="text-xs">
                    <span className="text-[var(--text-secondary)]">
                      Task:{" "}
                    </span>
                    {e.task_id}
                  </div>
                )}
                {e.checksum && (
                  <div className="text-xs">
                    <span className="text-[var(--text-secondary)]">
                      Checksum:{" "}
                    </span>
                    <code className="text-emerald-400">
                      {e.checksum.slice(0, 16)}...
                    </code>
                  </div>
                )}
                {e.parent_audit_id && (
                  <div className="text-xs">
                    <span className="text-[var(--text-secondary)]">
                      Parent:{" "}
                    </span>
                    {e.parent_audit_id.slice(0, 8)}...
                  </div>
                )}
                {e.input_summary && (
                  <details className="text-xs">
                    <summary className="text-[var(--text-secondary)] cursor-pointer">
                      Input Summary
                    </summary>
                    <pre className="mt-1 p-2 bg-zinc-950 rounded overflow-x-auto">
                      {JSON.stringify(e.input_summary, null, 2)}
                    </pre>
                  </details>
                )}
                {e.output_summary && (
                  <details className="text-xs">
                    <summary className="text-[var(--text-secondary)] cursor-pointer">
                      Output Summary
                    </summary>
                    <pre className="mt-1 p-2 bg-zinc-950 rounded overflow-x-auto">
                      {JSON.stringify(e.output_summary, null, 2)}
                    </pre>
                  </details>
                )}
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

// ── Main Page ────────────────────────────────────────────────────

const TABS = [
  { id: "risk", label: "Risk Overview" },
  { id: "stress", label: "Stress Testing" },
  { id: "explain", label: "Explainability" },
  { id: "audit", label: "Audit Trail" },
] as const;

type TabId = (typeof TABS)[number]["id"];

export default function RiskGovernancePage() {
  const [tab, setTab] = useState<TabId>("risk");

  return (
    <div>
      <h1 className="text-2xl font-bold mb-1">Risk Governance</h1>
      <p className="text-[var(--text-secondary)] text-sm mb-6">
        Monitor risk metrics, run stress tests, explain model decisions, and
        audit the decision trail.
      </p>

      {/* Tab Bar */}
      <div className="flex gap-1 border-b border-[var(--border-color)] mb-6">
        {TABS.map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`px-4 py-2 text-sm font-medium border-b-2 transition-colors ${
              tab === t.id
                ? "border-blue-500 text-white"
                : "border-transparent text-[var(--text-secondary)] hover:text-white"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* Tab Content */}
      {tab === "risk" && <RiskOverviewTab />}
      {tab === "stress" && <StressTestingTab />}
      {tab === "explain" && <ExplainabilityTab />}
      {tab === "audit" && <AuditTrailTab />}
    </div>
  );
}
