"use client";

import { useState } from "react";
import TickerInput from "@/components/TickerInput";
import { runPaperTrade } from "@/lib/api";

interface SimResult {
  recommendation: string;
  validation_passed: boolean;
  agreement_score: number;
  performance: {
    total_return: number;
    sharpe_ratio: number | null;
    max_drawdown: number;
    avg_position: number;
  };
  num_trades: number;
}

export default function ComparePage() {
  const [ticker, setTicker] = useState("");
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState<Record<string, SimResult>>({});
  const [error, setError] = useState<string | null>(null);

  const handleCompare = async (t: string) => {
    setTicker(t);
    setLoading(true);
    setError(null);

    try {
      const [buyRaw, holdRaw, sellRaw] = await Promise.all([
        runPaperTrade({ ticker: t, recommendation: "BUY", confidence: 0.7 }),
        runPaperTrade({ ticker: t, recommendation: "HOLD", confidence: 0.5 }),
        runPaperTrade({ ticker: t, recommendation: "SELL", confidence: 0.7 }),
      ]);

      // Validate response shape before casting
      const validate = (raw: unknown): SimResult | null => {
        const r = raw as Record<string, unknown>;
        if (
          r &&
          typeof r.validation_passed === "boolean" &&
          typeof r.agreement_score === "number" &&
          r.performance &&
          typeof (r.performance as Record<string, unknown>).total_return === "number"
        ) {
          return r as unknown as SimResult;
        }
        return null;
      };

      const buy = validate(buyRaw);
      const hold = validate(holdRaw);
      const sell = validate(sellRaw);

      const validated: Record<string, SimResult> = {};
      if (buy) validated.BUY = buy;
      if (hold) validated.HOLD = hold;
      if (sell) validated.SELL = sell;

      if (Object.keys(validated).length === 0) {
        setError("Invalid response format from server");
      } else {
        setResults(validated);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Comparison failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <div className="flex items-center gap-4 mb-6">
        <a
          href="/paper-trading"
          className="text-[var(--text-secondary)] hover:text-white transition-colors"
        >
          ← Back
        </a>
        <h1 className="text-2xl font-bold">Paper Trading Comparison</h1>
      </div>

      <p className="text-[var(--text-secondary)] text-sm mb-6">
        Compare BUY, HOLD, and SELL strategies side-by-side using RL paper trading simulation.
      </p>

      <div className="mb-6">
        <TickerInput onSubmit={handleCompare} loading={loading} />
      </div>

      {error && (
        <div className="card border-red-800/50 mb-6">
          <p className="text-red-400">{error}</p>
        </div>
      )}

      {Object.keys(results).length > 0 && (
        <div>
          <h2 className="text-lg font-semibold mb-4">
            Results for {ticker}
          </h2>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
            {(["BUY", "HOLD", "SELL"] as const).map((rec) => {
              const r = results[rec];
              if (!r) return null;
              const perf = r.performance;

              return (
                <div
                  key={rec}
                  className={`card ${
                    r.validation_passed
                      ? "border-green-800/50"
                      : "border-red-800/50"
                  }`}
                >
                  <div className="flex items-center justify-between mb-3">
                    <span
                      className={`text-xl font-bold ${
                        rec === "BUY"
                          ? "text-green-400"
                          : rec === "SELL"
                            ? "text-red-400"
                            : "text-yellow-400"
                      }`}
                    >
                      {rec}
                    </span>
                    <span
                      className={`text-xs px-2 py-1 rounded ${
                        r.validation_passed
                          ? "bg-green-900/30 text-green-400"
                          : "bg-red-900/30 text-red-400"
                      }`}
                    >
                      {r.validation_passed ? "PASSED" : "FAILED"}
                    </span>
                  </div>

                  <div className="space-y-2 text-sm">
                    <Row
                      label="Total Return"
                      value={`${(perf.total_return * 100).toFixed(2)}%`}
                      color={perf.total_return >= 0 ? "text-green-400" : "text-red-400"}
                    />
                    <Row
                      label="Sharpe"
                      value={perf.sharpe_ratio?.toFixed(3) || "N/A"}
                    />
                    <Row
                      label="Max Drawdown"
                      value={`${(perf.max_drawdown * 100).toFixed(2)}%`}
                      color="text-red-400"
                    />
                    <Row
                      label="Avg Position"
                      value={perf.avg_position.toFixed(3)}
                    />
                    <Row
                      label="Agreement"
                      value={`${(r.agreement_score * 100).toFixed(0)}%`}
                    />
                    <Row label="Trades" value={String(r.num_trades)} />
                  </div>
                </div>
              );
            })}
          </div>

          {/* Summary */}
          <div className="card">
            <h3 className="font-semibold mb-2">Best Strategy</h3>
            {(() => {
              const entries = Object.entries(results);
              const best = entries.reduce((a, b) =>
                (a[1].performance.total_return > b[1].performance.total_return ? a : b)
              );
              return (
                <p className="text-sm text-[var(--text-secondary)]">
                  Based on simulated returns, <strong className="text-white">{best[0]}</strong> performed
                  best with a return of{" "}
                  <strong className={best[1].performance.total_return >= 0 ? "text-green-400" : "text-red-400"}>
                    {(best[1].performance.total_return * 100).toFixed(2)}%
                  </strong>
                  . The RL agent{" "}
                  {best[1].validation_passed ? "validated" : "did not validate"} this
                  strategy.
                </p>
              );
            })()}
          </div>
        </div>
      )}
    </div>
  );
}

function Row({
  label,
  value,
  color,
}: {
  label: string;
  value: string;
  color?: string;
}) {
  return (
    <div className="flex justify-between">
      <span className="text-[var(--text-secondary)]">{label}</span>
      <span className={`font-medium ${color || ""}`}>{value}</span>
    </div>
  );
}
