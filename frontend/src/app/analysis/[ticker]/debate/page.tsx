"use client";

import Link from "next/link";
import { Suspense } from "react";
import { useParams, useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";
import DebateTimeline from "@/components/DebateTimeline";
import { getDebateLog } from "@/lib/api";

function DebatePageInner() {
  const params = useParams();
  const searchParams = useSearchParams();
  const ticker = (params.ticker as string)?.toUpperCase();
  const taskId = searchParams.get("task_id");
  const [debate, setDebate] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (taskId) {
      getDebateLog(taskId)
        .then((data) => setDebate(data))
        .catch((e) => setError(e.message));
    }
  }, [taskId]);

  const rounds = (debate?.rounds as Record<string, unknown>[])?.map((r) => ({
    round: r.round_number as number,
    type: r.round_type as string,
    num_entries: (r.entries as unknown[])?.length || 0,
    highlights: ((r.entries as Record<string, unknown>[]) || [])
      .slice(0, 3)
      .map((e) => {
        const agent = (e.agent_name || e.challenger_name || "Unknown") as string;
        const text = (e.raw_text || e.challenge || "") as string;
        return `${agent}: ${text.slice(0, 150)}`;
      }),
  }));

  const consensus = debate?.consensus as Record<string, unknown> | undefined;

  return (
    <div>
      <div className="flex items-center gap-4 mb-6">
        <Link
          href={`/analysis/${ticker}?task_id=${taskId}`}
          className="text-[var(--text-secondary)] hover:text-white transition-colors"
        >
          ← Back
        </Link>
        <h1 className="text-2xl font-bold">{ticker} - Debate</h1>
      </div>

      {error && (
        <div className="card border-red-800/50 mb-4">
          <p className="text-red-400">{error}</p>
        </div>
      )}

      {rounds && consensus ? (
        <DebateTimeline
          rounds={rounds}
          consensus={{
            recommendation: consensus.recommendation as string,
            confidence: consensus.confidence as number,
            vote_breakdown: consensus.vote_breakdown as Record<string, number>,
            key_arguments_for: (consensus.key_arguments_for as string[]) || [],
            key_arguments_against: (consensus.key_arguments_against as string[]) || [],
          }}
        />
      ) : !error ? (
        <div className="card text-center py-12">
          <p className="text-[var(--text-secondary)]">Loading debate data...</p>
        </div>
      ) : null}
    </div>
  );
}

export default function DebatePage() {
  return (
    <Suspense fallback={<div className="card text-center py-12"><p className="text-[var(--text-secondary)]">Loading...</p></div>}>
      <DebatePageInner />
    </Suspense>
  );
}
