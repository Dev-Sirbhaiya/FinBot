"use client";

import Link from "next/link";
import { Suspense } from "react";
import { useParams, useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";
import MLExplanation from "@/components/MLExplanation";
import PriceComparisonChart from "@/components/PriceComparisonChart";
import RLTradeLog from "@/components/RLTradeLog";
import { getFullAnalysis, type FullAnalysisResponse } from "@/lib/api";

function PredictionsPageInner() {
  const params = useParams();
  const searchParams = useSearchParams();
  const ticker = (params.ticker as string)?.toUpperCase();
  const taskId = searchParams.get("task_id");
  const [fullData, setFullData] = useState<FullAnalysisResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (taskId) {
      getFullAnalysis(taskId)
        .then(setFullData)
        .catch((e) => setError(e.message));
    }
  }, [taskId]);

  const ml = fullData?.ml_prediction;
  const rl = fullData?.rl_validation;

  // Derive current price from trade log if available
  const tradeLog = rl?.trade_log;
  const currentPrice =
    tradeLog && tradeLog.length > 0
      ? tradeLog[tradeLog.length - 1].price
      : undefined;

  return (
    <div>
      <div className="flex items-center gap-4 mb-6">
        <Link
          href={`/analysis/${ticker}?task_id=${taskId}`}
          className="text-[var(--text-secondary)] hover:text-white transition-colors"
        >
          &larr; Back to Dashboard
        </Link>
        <h1 className="text-2xl font-bold">
          {ticker} — Predictions &amp; Validation
        </h1>
      </div>

      {error && (
        <div className="card border-red-800/50 mb-4">
          <p className="text-red-400">{error}</p>
        </div>
      )}

      {/* Price comparison chart — real vs predicted */}
      <div className="mb-8">
        <h2 className="text-lg font-semibold mb-3">
          Price vs Prediction Chart
        </h2>
        <PriceComparisonChart
          ticker={ticker}
          currentPrice={currentPrice}
          predictedMagnitude={ml?.ensemble_magnitude}
          predictedDirection={ml?.ensemble_direction}
          predictionHorizon={ml?.prediction_horizon_days}
          tradeLog={tradeLog}
        />
      </div>

      {/* ML Predictions with full explanation */}
      {ml ? (
        <div className="mb-8">
          <MLExplanation prediction={ml} />
        </div>
      ) : (
        <div className="card text-center py-8 mb-8">
          <p className="text-[var(--text-secondary)]">
            {fullData ? "ML predictions not available" : "Loading..."}
          </p>
        </div>
      )}

      {/* RL Validation */}
      {rl ? (
        <RLTradeLog
          validation={{
            validation_passed: rl.validation_passed,
            agreement_score: rl.agreement_score,
            rl_avg_position: rl.rl_avg_position,
            rl_total_return: rl.rl_total_return,
            rl_sharpe_ratio: rl.rl_sharpe_ratio,
            rl_max_drawdown: rl.rl_max_drawdown,
            reason: rl.reason,
            trade_log: rl.trade_log,
          }}
        />
      ) : (
        <div className="card text-center py-8">
          <p className="text-[var(--text-secondary)]">
            {fullData ? "RL validation not available" : "Loading..."}
          </p>
        </div>
      )}
    </div>
  );
}

export default function PredictionsPage() {
  return (
    <Suspense fallback={<div className="card text-center py-12"><p className="text-[var(--text-secondary)]">Loading...</p></div>}>
      <PredictionsPageInner />
    </Suspense>
  );
}
