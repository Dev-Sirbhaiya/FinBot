"use client";

import type { PaperPortfolioSummary } from "@/lib/api";

interface PaperPortfolioCardProps {
  portfolio: PaperPortfolioSummary;
}

export default function PaperPortfolioCard({ portfolio }: PaperPortfolioCardProps) {
  return (
    <div className="card">
      <h3 className="text-lg font-semibold mb-4">Paper Trading Portfolio</h3>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
        <MetricBox
          label="Portfolio Value"
          value={`$${portfolio.portfolio_value.toLocaleString()}`}
        />
        <MetricBox
          label="Total Return"
          value={`${portfolio.total_return_pct >= 0 ? "+" : ""}${portfolio.total_return_pct.toFixed(2)}%`}
          color={portfolio.total_return_pct >= 0 ? "text-green-400" : "text-red-400"}
        />
        <MetricBox
          label="Win Rate"
          value={`${(portfolio.win_rate * 100).toFixed(1)}%`}
          color={portfolio.win_rate >= 0.5 ? "text-green-400" : "text-red-400"}
        />
        <MetricBox
          label="Max Drawdown"
          value={`${portfolio.max_drawdown_pct.toFixed(2)}%`}
          color="text-red-400"
        />
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
        <MetricBox
          label="Cash"
          value={`$${portfolio.cash.toLocaleString()}`}
        />
        <MetricBox
          label="Total Trades"
          value={String(portfolio.total_trades)}
        />
        <MetricBox
          label="Winning Trades"
          value={`${portfolio.winning_trades}/${portfolio.total_trades}`}
        />
        <MetricBox
          label="Avg P&L"
          value={`${portfolio.avg_pnl_pct >= 0 ? "+" : ""}${portfolio.avg_pnl_pct.toFixed(2)}%`}
          color={portfolio.avg_pnl_pct >= 0 ? "text-green-400" : "text-red-400"}
        />
      </div>

      {/* Transaction costs */}
      <div className="border-t border-[var(--border-color)] pt-3">
        <div className="flex items-center gap-4 text-sm text-[var(--text-secondary)]">
          <span>
            Fees Paid: <strong className="text-white">${portfolio.total_fees_paid.toFixed(2)}</strong>
          </span>
          <span>
            Commission: {(portfolio.commission_rate * 100).toFixed(2)}%
          </span>
          <span>
            Slippage: {(portfolio.slippage_rate * 100).toFixed(2)}%
          </span>
        </div>
      </div>
    </div>
  );
}

function MetricBox({
  label,
  value,
  color,
}: {
  label: string;
  value: string;
  color?: string;
}) {
  return (
    <div className="text-center">
      <div className="text-xs text-[var(--text-secondary)]">{label}</div>
      <div className={`text-lg font-semibold ${color || ""}`}>{value}</div>
    </div>
  );
}
