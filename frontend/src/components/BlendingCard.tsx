"use client";

import type { BlendingDetails } from "@/lib/api";

interface BlendingCardProps {
  blending: BlendingDetails;
}

export default function BlendingCard({ blending }: BlendingCardProps) {
  const signals = [
    {
      name: "LLM Debate",
      signal: blending.debate_signal,
      weight: blending.weights.debate,
      detail: `${blending.debate_recommendation} (${(blending.debate_confidence * 100).toFixed(0)}%)`,
      color: signalColor(blending.debate_signal),
    },
    {
      name: "ML Ensemble",
      signal: blending.ml_signal,
      weight: blending.weights.ml,
      detail: blending.ml_direction
        ? `${blending.ml_direction} (${(blending.ml_confidence * 100).toFixed(0)}%)`
        : "N/A",
      color: signalColor(blending.ml_signal),
    },
    {
      name: "RL Validation",
      signal: blending.rl_signal,
      weight: blending.weights.rl,
      detail:
        blending.rl_validation_passed !== null
          ? `${blending.rl_validation_passed ? "Passed" : "Failed"} (${((blending.rl_total_return || 0) * 100).toFixed(2)}%)`
          : "N/A",
      color: signalColor(blending.rl_signal),
    },
  ];

  const guards = blending.guards_applied;
  const activeGuards = [
    guards.margin_too_low && "Low debate margin → HOLD",
    guards.rl_vetoed && "RL veto → confidence downgrade",
    guards.risk_vetoed && "Risk agent veto → BUY→HOLD",
  ].filter(Boolean);

  return (
    <div className="card border-[var(--accent-blue)]/30">
      <h3 className="text-lg font-semibold mb-4">
        Recommendation Blending
      </h3>

      {/* Blended score bar */}
      <div className="mb-4">
        <div className="flex items-center justify-between text-sm mb-1">
          <span className="text-[var(--text-secondary)]">Blended Score</span>
          <span
            className={`font-bold ${
              blending.blended_score > 0.15
                ? "text-green-400"
                : blending.blended_score < -0.15
                  ? "text-red-400"
                  : "text-yellow-400"
            }`}
          >
            {blending.blended_score > 0 ? "+" : ""}
            {blending.blended_score.toFixed(4)}
          </span>
        </div>
        <div className="h-3 bg-[var(--bg-primary)] rounded-full overflow-hidden relative">
          <div className="absolute inset-0 flex">
            <div className="w-1/2" />
            <div className="w-px bg-[var(--border-color)]" />
            <div className="w-1/2" />
          </div>
          {blending.blended_score >= 0 ? (
            <div
              className="absolute top-0 h-full bg-green-500/70 rounded-r-full transition-all"
              style={{
                left: "50%",
                width: `${Math.min(50, Math.abs(blending.blended_score) * 100)}%`,
              }}
            />
          ) : (
            <div
              className="absolute top-0 h-full bg-red-500/70 rounded-l-full transition-all"
              style={{
                right: "50%",
                width: `${Math.min(50, Math.abs(blending.blended_score) * 100)}%`,
              }}
            />
          )}
        </div>
        <div className="flex justify-between text-xs text-[var(--text-secondary)] mt-1">
          <span>SELL</span>
          <span>HOLD</span>
          <span>BUY</span>
        </div>
      </div>

      {/* Signal breakdown */}
      <div className="space-y-3 mb-4">
        {signals.map((s) => (
          <div key={s.name} className="flex items-center gap-3">
            <div className="w-24 text-sm text-[var(--text-secondary)]">
              {s.name}
            </div>
            <div className="flex-1">
              <div className="flex items-center justify-between text-xs mb-0.5">
                <span>{s.detail}</span>
                <span className="text-[var(--text-secondary)]">
                  w={s.weight}
                </span>
              </div>
              <div className="h-2 bg-[var(--bg-primary)] rounded-full overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all ${s.color}`}
                  style={{
                    width: `${Math.min(100, (Math.abs(s.signal) + 0.5) * 100)}%`,
                  }}
                />
              </div>
            </div>
            <div
              className={`w-14 text-right text-sm font-mono ${
                s.signal > 0
                  ? "text-green-400"
                  : s.signal < 0
                    ? "text-red-400"
                    : "text-[var(--text-secondary)]"
              }`}
            >
              {s.signal > 0 ? "+" : ""}
              {s.signal.toFixed(3)}
            </div>
          </div>
        ))}
      </div>

      {/* Guards */}
      {activeGuards.length > 0 && (
        <div className="border-t border-[var(--border-color)] pt-3">
          <div className="text-xs font-semibold text-yellow-400 mb-1">
            Safety Guards Applied:
          </div>
          {activeGuards.map((g, i) => (
            <div
              key={i}
              className="text-xs text-[var(--text-secondary)] flex items-center gap-1"
            >
              <span className="text-yellow-400">⚠</span> {g}
            </div>
          ))}
        </div>
      )}

      {/* Margin info */}
      <div className="mt-3 text-xs text-[var(--text-secondary)]">
        Debate margin: {(blending.debate_margin * 100).toFixed(1)}%
      </div>
    </div>
  );
}

function signalColor(signal: number): string {
  if (signal > 0.3) return "bg-green-500";
  if (signal > 0) return "bg-green-500/50";
  if (signal < -0.3) return "bg-red-500";
  if (signal < 0) return "bg-red-500/50";
  return "bg-yellow-500/50";
}
