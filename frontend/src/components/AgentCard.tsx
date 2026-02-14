"use client";

interface AgentCardProps {
  agent: {
    agent_name: string;
    display_name?: string;
    stance: string;
    confidence: number;
    reasoning: string;
    key_findings: string[];
    execution_time?: number;
  };
}

const stanceColors: Record<string, string> = {
  STRONG_BULLISH: "text-green-400 bg-green-900/30 border-green-800",
  BULLISH: "text-green-300 bg-green-900/20 border-green-800/50",
  NEUTRAL: "text-yellow-300 bg-yellow-900/20 border-yellow-800/50",
  BEARISH: "text-red-300 bg-red-900/20 border-red-800/50",
  STRONG_BEARISH: "text-red-400 bg-red-900/30 border-red-800",
};

const agentIcons: Record<string, string> = {
  trend_agent: "📈",
  sentiment_agent: "💬",
  risk_agent: "🛡️",
  fundamentals_agent: "📊",
  technical_agent: "📉",
};

export default function AgentCard({ agent }: AgentCardProps) {
  const stanceClass = stanceColors[agent.stance] || stanceColors.NEUTRAL;
  const icon = agentIcons[agent.agent_name] || "🤖";
  const displayName =
    agent.display_name || agent.agent_name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

  return (
    <div className="card hover:border-[var(--accent-blue)]/50 transition-colors">
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-2">
          <span className="text-xl">{icon}</span>
          <h3 className="font-semibold">{displayName}</h3>
        </div>
        <span className={`text-xs px-2 py-1 rounded-full border ${stanceClass}`}>
          {agent.stance.replace(/_/g, " ")}
        </span>
      </div>

      <div className="flex items-center gap-4 mb-3 text-sm">
        <div>
          <span className="text-[var(--text-secondary)]">Confidence: </span>
          <span className="font-medium">{(agent.confidence * 100).toFixed(0)}%</span>
        </div>
        <div className="flex-1 h-2 bg-[var(--bg-primary)] rounded-full overflow-hidden">
          <div
            className="h-full rounded-full bg-gradient-to-r from-blue-500 to-green-500"
            style={{ width: `${agent.confidence * 100}%` }}
          />
        </div>
        {agent.execution_time && (
          <span className="text-xs text-[var(--text-secondary)]">
            {agent.execution_time.toFixed(1)}s
          </span>
        )}
      </div>

      <p className="text-sm text-[var(--text-secondary)] mb-3 line-clamp-3">
        {agent.reasoning}
      </p>

      {agent.key_findings.length > 0 && (
        <div className="space-y-1">
          {agent.key_findings.slice(0, 3).map((finding, i) => (
            <div key={i} className="flex items-start gap-2 text-xs">
              <span className="text-[var(--accent-blue)] mt-0.5">•</span>
              <span className="text-[var(--text-secondary)]">{finding}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
