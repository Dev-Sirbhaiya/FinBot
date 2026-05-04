"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState, useEffect } from "react";
import TickerInput from "@/components/TickerInput";
import { startAnalysis, getMarketTickers, LiveTicker } from "@/lib/api";

// ── Fallback data shown instantly while live prices load ──────────
const FALLBACK_TICKERS: LiveTicker[] = [
  { symbol: "SPY", price: 571.24, change: "+1.2%", up: true },
  { symbol: "QQQ", price: 485.63, change: "+1.8%", up: true },
  { symbol: "AAPL", price: 213.49, change: "+0.6%", up: true },
  { symbol: "MSFT", price: 418.71, change: "+0.3%", up: true },
  { symbol: "NVDA", price: 135.08, change: "+2.4%", up: true },
  { symbol: "TSLA", price: 248.15, change: "-1.1%", up: false },
  { symbol: "BTC", price: 72340, change: "+3.2%", up: true },
  { symbol: "GLD", price: 231.56, change: "-0.2%", up: false },
  { symbol: "^VIX", price: 13.45, change: "-4.1%", up: false },
];

export default function HomePage() {
  const router = useRouter();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tickers, setTickers] = useState<LiveTicker[]>(FALLBACK_TICKERS);

  useEffect(() => {
    getMarketTickers()
      .then((data) => { if (data.length > 0) setTickers(data); })
      .catch(() => { /* keep fallback silently */ });
  }, []);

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
    <div className="flex flex-col gap-12">

      {/* ── Market ticker strip ───────────────────────────── */}
      <div
        className="overflow-hidden rounded-xl py-3 px-4"
        style={{
          background: "rgba(13, 27, 46, 0.6)",
          border: "1px solid #152844",
        }}
      >
        <div className="ticker-strip">
          {[...tickers, ...tickers].map((t, i) => (
            <span key={i} className="ticker-item">
              <span className="text-slate-500">{t.symbol}</span>
              <span className="text-slate-200">{Number(t.price).toLocaleString()}</span>
              <span className={t.up ? "text-emerald-400" : "text-red-400"}>
                {t.change}
              </span>
              <span className="text-slate-800">·</span>
            </span>
          ))}
        </div>
      </div>

      {/* ── Hero ─────────────────────────────────────────── */}
      <div className="text-center max-w-3xl mx-auto">
        {/* Badge */}
        <div className="inline-flex items-center gap-2 mb-6 px-4 py-1.5 rounded-full text-xs font-medium"
          style={{
            background: "rgba(59,130,246,0.08)",
            border: "1px solid rgba(59,130,246,0.2)",
            color: "#60a5fa",
          }}
        >
          <span style={{ width: 6, height: 6, borderRadius: '50%', background: '#22c55e', boxShadow: '0 0 8px #22c55e', display: 'inline-block' }} />
          Multi-Agent AI · Live Market Data · 5 ML Models
        </div>

        {/* Title */}
        <h1
          className="text-6xl font-bold mb-4 tracking-tight"
          style={{ letterSpacing: "-0.03em", lineHeight: 1.1 }}
        >
          <span className="gradient-text">MAIS</span>
        </h1>
        <p className="text-xl text-slate-400 mb-3 font-medium">
          Multimodal Agentic Investment System
        </p>
        <p className="text-sm text-slate-600 max-w-xl mx-auto leading-relaxed">
          5 autonomous AI agents analyze stocks, debate investment decisions,
          and validate recommendations through ML ensemble predictions and
          reinforcement learning paper trading.
        </p>
      </div>

      {/* ── Search ───────────────────────────────────────── */}
      <div className="max-w-xl mx-auto w-full">
        <TickerInput onSubmit={handleAnalyze} loading={loading} />
        {error && (
          <p className="text-red-400 text-sm mt-2 text-center">{error}</p>
        )}
        <p className="text-center text-xs text-slate-700 mt-3">
          Try: AAPL · MSFT · GOOGL · AMZN · NVDA · TSLA · SPY
        </p>
      </div>

      {/* ── Feature cards ────────────────────────────────── */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5 max-w-4xl mx-auto w-full">
        <FeatureCard
          icon="🤖"
          iconBg="rgba(59,130,246,0.1)"
          title="5 AI Agents"
          description="Trend, Sentiment, Risk, Fundamentals, and Technical agents analyze independently in parallel — no single point of failure."
          tag="Multi-Agent"
          tagColor="#3b82f6"
        />
        <FeatureCard
          icon="💬"
          iconBg="rgba(139,92,246,0.1)"
          title="4-Round Debate"
          description="Agents argue, counter, present evidence, then reach consensus — mimicking a real investment committee."
          tag="Debate Engine"
          tagColor="#8b5cf6"
        />
        <FeatureCard
          icon="📊"
          iconBg="rgba(34,197,94,0.1)"
          title="ML + RL Validation"
          description="LSTM, Transformer, XGBoost, RF & Prophet predict outcomes. PPO/GRPO agent validates via paper trading."
          tag="Quantitative"
          tagColor="#22c55e"
        />
      </div>

      {/* ── Pipeline feature highlight ────────────────────── */}
      <div
        className="max-w-4xl mx-auto w-full rounded-2xl p-6"
        style={{
          background: "linear-gradient(135deg, rgba(15,31,53,0.8), rgba(13,27,46,0.9))",
          border: "1px solid #1e3a5f",
        }}
      >
        <div className="grid grid-cols-2 md:grid-cols-4 gap-6">
          {[
            { icon: "🔗", title: "Data Pipeline", desc: "OHLCV + macro extraction, cleaning, normalization" },
            { icon: "🔬", title: "EDA Engine", desc: "Return distributions, regime detection, autocorrelation" },
            { icon: "📐", title: "Feature Engineering", desc: "100+ technical + sentiment + fundamental features" },
            { icon: "🗺️", title: "Investment Analytics", desc: "Sector, geographic, and factor attribution" },
          ].map(({ icon, title, desc }) => (
            <div key={title} className="text-center">
              <div className="text-2xl mb-2">{icon}</div>
              <div className="text-sm font-semibold text-slate-300 mb-1">{title}</div>
              <div className="text-xs text-slate-600 leading-relaxed">{desc}</div>
            </div>
          ))}
        </div>
      </div>

      {/* ── CTAs ─────────────────────────────────────────── */}
      <div className="flex flex-wrap justify-center gap-3 pb-4">
        <Link href="/dashboard" className="btn-primary">
          View Investment Dashboard →
        </Link>
        <Link href="/paper-trading" className="btn-ghost">
          Paper Trading Simulator
        </Link>
        <Link href="/training" className="btn-ghost">
          Train ML/RL Models
        </Link>
        <Link href="/settings" className="btn-ghost">
          Configure Data Sources
        </Link>
      </div>

    </div>
  );
}

function FeatureCard({
  icon,
  iconBg,
  title,
  description,
  tag,
  tagColor,
}: {
  icon: string;
  iconBg: string;
  title: string;
  description: string;
  tag: string;
  tagColor: string;
}) {
  return (
    <div className="feature-card">
      <div
        className="w-10 h-10 rounded-xl flex items-center justify-center text-xl mb-4"
        style={{ background: iconBg }}
      >
        {icon}
      </div>
      <div className="flex items-center gap-2 mb-2">
        <h3 className="font-semibold text-slate-200">{title}</h3>
        <span
          className="text-[10px] font-medium px-2 py-0.5 rounded-full"
          style={{
            background: `${tagColor}18`,
            color: tagColor,
            border: `1px solid ${tagColor}30`,
          }}
        >
          {tag}
        </span>
      </div>
      <p className="text-xs text-slate-600 leading-relaxed">{description}</p>
    </div>
  );
}
