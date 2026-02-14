"use client";

import { useState } from "react";
import TickerInput from "@/components/TickerInput";
import RLTradeLog from "@/components/RLTradeLog";
import PaperPortfolioCard from "@/components/PaperPortfolioCard";
import PriceComparisonChart from "@/components/PriceComparisonChart";
import { runPaperTrade } from "@/lib/api";

export default function PaperTradingPage() {
  const [ticker, setTicker] = useState("");
  const [recommendation, setRecommendation] = useState("BUY");
  const [confidence, setConfidence] = useState(0.7);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleSimulate = async (t: string) => {
    setTicker(t);
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const data = await runPaperTrade({
        ticker: t,
        recommendation,
        confidence,
      });
      setResult(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Simulation failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <h1 className="text-2xl font-bold mb-2">Paper Trading Simulator</h1>
      <p className="text-[var(--text-secondary)] text-sm mb-6">
        Test investment hypotheses with RL-powered paper trading. The PPO agent
        trains on historical data and simulates forward trades.
      </p>

      {/* Config */}
      <div className="card mb-6">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-4">
          <div>
            <label className="text-sm text-[var(--text-secondary)] block mb-1">
              Recommendation
            </label>
            <select
              value={recommendation}
              onChange={(e) => setRecommendation(e.target.value)}
              className="w-full px-3 py-2 bg-[var(--bg-primary)] border border-[var(--border-color)] rounded-lg text-white"
            >
              <option value="BUY">BUY</option>
              <option value="HOLD">HOLD</option>
              <option value="SELL">SELL</option>
            </select>
          </div>
          <div>
            <label className="text-sm text-[var(--text-secondary)] block mb-1">
              Confidence ({(confidence * 100).toFixed(0)}%)
            </label>
            <input
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={confidence}
              onChange={(e) => setConfidence(parseFloat(e.target.value))}
              className="w-full"
            />
          </div>
          <div className="flex items-end">
            <a
              href="/paper-trading/compare"
              className="text-sm text-[var(--accent-blue)] hover:underline"
            >
              Compare Results →
            </a>
          </div>
        </div>
        <TickerInput onSubmit={handleSimulate} loading={loading} />
      </div>

      {/* Error */}
      {error && (
        <div className="card border-red-800/50 mb-6">
          <p className="text-red-400">{error}</p>
        </div>
      )}

      {/* Results */}
      {result && (
        <div>
          <div className="flex items-center gap-4 mb-4">
            <h2 className="text-lg font-semibold">
              Simulation: {(result.ticker as string) || ticker} - {result.recommendation as string}
            </h2>
            <span
              className={`px-2 py-1 rounded text-sm ${
                Boolean(result.validation_passed)
                  ? "bg-green-900/30 text-green-400"
                  : "bg-red-900/30 text-red-400"
              }`}
            >
              {Boolean(result.validation_passed) ? "VALIDATED" : "NOT VALIDATED"}
            </span>
          </div>

          {/* Price chart with RL trade signals */}
          <div className="mb-6">
            <PriceComparisonChart
              ticker={(result.ticker as string) || ticker}
              tradeLog={(result.trade_log as any[]) || []}
            />
          </div>

          {/* Portfolio summary if available */}
          {!!result.portfolio_summary && (
            <div className="mb-6">
              <PaperPortfolioCard
                portfolio={result.portfolio_summary as any}
              />
            </div>
          )}

          <RLTradeLog
            validation={{
              validation_passed: result.validation_passed as boolean,
              agreement_score: result.agreement_score as number,
              rl_avg_position: (result.performance as Record<string, unknown>)?.avg_position as number || 0,
              rl_total_return: (result.performance as Record<string, unknown>)?.total_return as number || 0,
              rl_sharpe_ratio: (result.performance as Record<string, unknown>)?.sharpe_ratio as number || null,
              rl_max_drawdown: (result.performance as Record<string, unknown>)?.max_drawdown as number || 0,
              reason: result.reason as string || "",
              trade_log: (result.trade_log as any[]) || [],
            }}
          />
        </div>
      )}
    </div>
  );
}
