"use client";

import { useState } from "react";

interface TickerInputProps {
  onSubmit: (ticker: string) => void;
  loading?: boolean;
}

export default function TickerInput({ onSubmit, loading }: TickerInputProps) {
  const [ticker, setTicker] = useState("");
  // Only allow 1-5 uppercase ASCII letters (standard US tickers)
  const isValidTicker = /^[A-Z]{1,5}$/.test(ticker.trim());

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const t = ticker.trim().toUpperCase();
    if (t && isValidTicker) onSubmit(t);
  };

  return (
    <form onSubmit={handleSubmit} className="flex gap-3">
      <input
        type="text"
        value={ticker}
        onChange={(e) => setTicker(e.target.value.toUpperCase())}
        placeholder="Enter ticker (e.g., NVDA)"
        aria-label="Stock ticker symbol"
        className="flex-1 px-4 py-3 bg-[var(--bg-secondary)] border border-[var(--border-color)] rounded-lg text-white placeholder:text-[var(--text-secondary)] focus:outline-none focus:border-[var(--accent-blue)] text-lg"
        maxLength={10}
        disabled={loading}
      />
      <button
        type="submit"
        disabled={loading || !isValidTicker}
        className="px-8 py-3 bg-[var(--accent-blue)] hover:bg-blue-600 disabled:opacity-50 disabled:cursor-not-allowed rounded-lg font-semibold transition-colors"
      >
        {loading ? (
          <span className="flex items-center gap-2">
            <svg className="animate-spin h-5 w-5" viewBox="0 0 24 24">
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
            </svg>
            Analyzing...
          </span>
        ) : (
          "Analyze"
        )}
      </button>
    </form>
  );
}
