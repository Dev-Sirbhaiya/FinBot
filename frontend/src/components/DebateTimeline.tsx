"use client";

interface DebateRound {
  round: number;
  type: string;
  num_entries: number;
  highlights: string[];
}

interface DebateTimelineProps {
  rounds: DebateRound[];
  consensus: {
    recommendation: string;
    confidence: number;
    vote_breakdown: Record<string, number>;
    key_arguments_for: string[];
    key_arguments_against: string[];
  };
}

const roundLabels: Record<string, string> = {
  POSITION: "Position Statements",
  COUNTER: "Counter-Arguments",
  EVIDENCE: "Evidence Synthesis",
  CONSENSUS: "Final Consensus",
};

export default function DebateTimeline({ rounds, consensus }: DebateTimelineProps) {
  return (
    <div className="space-y-6">
      {/* Timeline */}
      <div className="relative">
        {rounds.map((round, i) => (
          <div key={i} className="flex gap-4 mb-6">
            {/* Timeline line */}
            <div className="flex flex-col items-center">
              <div className="w-8 h-8 rounded-full bg-[var(--accent-blue)] flex items-center justify-center text-sm font-bold">
                {round.round}
              </div>
              {i < rounds.length - 1 && (
                <div className="w-0.5 flex-1 bg-[var(--border-color)] mt-1" />
              )}
            </div>

            {/* Content */}
            <div className="card flex-1 pb-4">
              <div className="flex items-center justify-between mb-2">
                <h4 className="font-semibold">
                  {roundLabels[round.type] || round.type}
                </h4>
                <span className="text-xs text-[var(--text-secondary)]">
                  {round.num_entries} entries
                </span>
              </div>
              {round.highlights.map((h, j) => (
                <p key={j} className="text-sm text-[var(--text-secondary)] mb-1">
                  {h}
                </p>
              ))}
            </div>
          </div>
        ))}
      </div>

      {/* Consensus */}
      <div className="card border-[var(--accent-blue)]/50">
        <h3 className="text-lg font-semibold mb-3">Debate Consensus</h3>
        <div className="flex items-center gap-4 mb-4">
          <span
            className={`text-2xl font-bold px-4 py-2 rounded-lg ${
              consensus.recommendation === "BUY"
                ? "badge-buy"
                : consensus.recommendation === "SELL"
                  ? "badge-sell"
                  : "badge-hold"
            }`}
          >
            {consensus.recommendation}
          </span>
          <div>
            <div className="text-sm text-[var(--text-secondary)]">Confidence</div>
            <div className="font-semibold">
              {(consensus.confidence * 100).toFixed(0)}%
            </div>
          </div>
        </div>

        {/* Vote breakdown bar */}
        <div className="mb-4">
          <div className="text-xs text-[var(--text-secondary)] mb-1">
            Vote Breakdown
          </div>
          <div className="flex h-4 rounded-full overflow-hidden">
            {(consensus.vote_breakdown?.BUY ?? 0) > 0 && (
              <div
                className="bg-green-500 flex items-center justify-center text-[10px] font-bold"
                style={{ width: `${(consensus.vote_breakdown?.BUY ?? 0) * 100}%` }}
              >
                {((consensus.vote_breakdown?.BUY ?? 0) * 100).toFixed(0)}%
              </div>
            )}
            {(consensus.vote_breakdown?.HOLD ?? 0) > 0 && (
              <div
                className="bg-yellow-500 flex items-center justify-center text-[10px] font-bold"
                style={{ width: `${(consensus.vote_breakdown?.HOLD ?? 0) * 100}%` }}
              >
                {((consensus.vote_breakdown?.HOLD ?? 0) * 100).toFixed(0)}%
              </div>
            )}
            {(consensus.vote_breakdown?.SELL ?? 0) > 0 && (
              <div
                className="bg-red-500 flex items-center justify-center text-[10px] font-bold"
                style={{ width: `${(consensus.vote_breakdown?.SELL ?? 0) * 100}%` }}
              >
                {((consensus.vote_breakdown?.SELL ?? 0) * 100).toFixed(0)}%
              </div>
            )}
          </div>
          <div className="flex justify-between text-xs text-[var(--text-secondary)] mt-1">
            <span>BUY</span>
            <span>HOLD</span>
            <span>SELL</span>
          </div>
        </div>

        {/* Arguments */}
        {consensus.key_arguments_for.length > 0 && (
          <div className="mb-3">
            <div className="text-xs font-semibold text-green-400 mb-1">For:</div>
            {consensus.key_arguments_for.map((arg, i) => (
              <p key={i} className="text-sm text-[var(--text-secondary)] ml-3">
                • {arg}
              </p>
            ))}
          </div>
        )}
        {consensus.key_arguments_against.length > 0 && (
          <div>
            <div className="text-xs font-semibold text-red-400 mb-1">
              Against:
            </div>
            {consensus.key_arguments_against.map((arg, i) => (
              <p key={i} className="text-sm text-[var(--text-secondary)] ml-3">
                • {arg}
              </p>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
