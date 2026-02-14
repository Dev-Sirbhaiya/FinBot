"use client";

interface TradeEntry {
  step: number;
  action: number;
  confidence: number;
  price: number;
  position: number;
  portfolio_value: number;
  daily_return: number;
}

interface RLTradeLogProps {
  validation: {
    validation_passed: boolean;
    agreement_score: number;
    rl_avg_position: number;
    rl_total_return: number;
    rl_sharpe_ratio: number | null;
    rl_max_drawdown: number;
    reason: string;
    trade_log: TradeEntry[];
  };
}

export default function RLTradeLog({ validation }: RLTradeLogProps) {
  return (
    <div className="space-y-6">
      {/* Summary */}
      <div
        className={`card ${validation.validation_passed ? "border-green-800/50" : "border-red-800/50"}`}
      >
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-lg font-semibold">RL Paper Trading Validation</h3>
          <span
            className={`px-3 py-1 rounded-full text-sm font-semibold ${
              validation.validation_passed
                ? "bg-green-900/30 text-green-400 border border-green-800"
                : "bg-red-900/30 text-red-400 border border-red-800"
            }`}
          >
            {validation.validation_passed ? "PASSED" : "FAILED"}
          </span>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <MetricBox
            label="Agreement"
            value={`${(validation.agreement_score * 100).toFixed(0)}%`}
          />
          <MetricBox
            label="Total Return"
            value={`${(validation.rl_total_return * 100).toFixed(2)}%`}
            color={validation.rl_total_return >= 0 ? "text-green-400" : "text-red-400"}
          />
          <MetricBox
            label="Sharpe Ratio"
            value={validation.rl_sharpe_ratio?.toFixed(3) || "N/A"}
          />
          <MetricBox
            label="Max Drawdown"
            value={`${(validation.rl_max_drawdown * 100).toFixed(2)}%`}
            color="text-red-400"
          />
        </div>

        {validation.reason && (
          <p className="text-sm text-[var(--text-secondary)] mt-3">
            {validation.reason}
          </p>
        )}
      </div>

      {/* Trade log table */}
      {validation.trade_log.length > 0 && (
        <div className="card overflow-x-auto">
          <h4 className="font-semibold mb-3">
            Trade Log ({validation.trade_log.length} entries)
          </h4>
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-[var(--text-secondary)] border-b border-[var(--border-color)]">
                <th className="pb-2 pr-4">Step</th>
                <th className="pb-2 pr-4">Action</th>
                <th className="pb-2 pr-4">Price</th>
                <th className="pb-2 pr-4">Position</th>
                <th className="pb-2 pr-4">Portfolio</th>
                <th className="pb-2">Return</th>
              </tr>
            </thead>
            <tbody>
              {validation.trade_log.slice(0, 30).map((trade, i) => (
                <tr
                  key={i}
                  className="border-b border-[var(--border-color)]/30 hover:bg-[var(--bg-primary)]/50"
                >
                  <td className="py-1.5 pr-4">{trade.step}</td>
                  <td className="py-1.5 pr-4">
                    <span
                      className={
                        trade.action > 0.1
                          ? "text-green-400"
                          : trade.action < -0.1
                            ? "text-red-400"
                            : "text-[var(--text-secondary)]"
                      }
                    >
                      {trade.action.toFixed(3)}
                    </span>
                  </td>
                  <td className="py-1.5 pr-4">${trade.price.toFixed(2)}</td>
                  <td className="py-1.5 pr-4">{trade.position.toFixed(3)}</td>
                  <td className="py-1.5 pr-4">
                    ${trade.portfolio_value.toLocaleString()}
                  </td>
                  <td
                    className={`py-1.5 ${
                      trade.daily_return >= 0 ? "text-green-400" : "text-red-400"
                    }`}
                  >
                    {(trade.daily_return * 100).toFixed(4)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {validation.trade_log.length > 30 && (
            <p className="text-xs text-[var(--text-secondary)] mt-2">
              Showing 30 of {validation.trade_log.length} trades
            </p>
          )}
        </div>
      )}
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
