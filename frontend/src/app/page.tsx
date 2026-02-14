"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import TickerInput from "@/components/TickerInput";
import { startAnalysis } from "@/lib/api";

export default function HomePage() {
  const router = useRouter();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleAnalyze = async (ticker: string) => {
    setLoading(true);
    setError(null);
    try {
      const task = await startAnalysis({ ticker });
      router.push(`/analysis/${ticker}?task_id=${task.task_id}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to start analysis");
      setLoading(false);
    }
  };

  return (
    <div className="max-w-3xl mx-auto mt-12">
      {/* Hero */}
      <div className="text-center mb-12">
        <h1 className="text-5xl font-bold mb-4">
          <span className="text-[var(--accent-blue)]">MAIS</span>
        </h1>
        <p className="text-xl text-[var(--text-secondary)] mb-2">
          Multimodal Agentic Investment System
        </p>
        <p className="text-sm text-[var(--text-secondary)] max-w-lg mx-auto">
          5 AI agents autonomously analyze stocks, debate investment decisions,
          and validate recommendations through ML predictions and RL paper trading.
        </p>
      </div>

      {/* Input */}
      <div className="mb-8">
        <TickerInput onSubmit={handleAnalyze} loading={loading} />
        {error && (
          <p className="text-red-400 text-sm mt-2">{error}</p>
        )}
      </div>

      {/* Feature cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-12">
        <FeatureCard
          icon="🤖"
          title="5 AI Agents"
          description="Trend, Sentiment, Risk, Fundamentals, and Technical agents analyze independently"
        />
        <FeatureCard
          icon="💬"
          title="4-Round Debate"
          description="Agents debate, counter-argue, present evidence, and reach consensus"
        />
        <FeatureCard
          icon="📊"
          title="ML + RL Validation"
          description="5 ML models predict outcomes; PPO agent validates via paper trading"
        />
      </div>

      {/* Quick links */}
      <div className="flex justify-center gap-4 text-sm">
        <Link
          href="/paper-trading"
          className="text-[var(--accent-blue)] hover:underline"
        >
          Paper Trading Simulator →
        </Link>
        <Link
          href="/settings"
          className="text-[var(--text-secondary)] hover:underline"
        >
          Configure Data Sources →
        </Link>
      </div>
    </div>
  );
}

function FeatureCard({
  icon,
  title,
  description,
}: {
  icon: string;
  title: string;
  description: string;
}) {
  return (
    <div className="card text-center">
      <div className="text-3xl mb-2">{icon}</div>
      <h3 className="font-semibold mb-1">{title}</h3>
      <p className="text-xs text-[var(--text-secondary)]">{description}</p>
    </div>
  );
}
