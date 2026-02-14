"use client";

import { useEffect, useState } from "react";
import {
  getDataSources,
  getLLMStatus,
  toggleDataSource,
  type DataSourceInfo,
} from "@/lib/api";

export default function SettingsPage() {
  const [sources, setSources] = useState<DataSourceInfo[]>([]);
  const [llmStatus, setLLMStatus] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([
      getDataSources().catch(() => ({ sources: [] })),
      getLLMStatus().catch(() => null),
    ]).then(([ds, llm]) => {
      setSources(ds.sources);
      setLLMStatus(llm);
      setLoading(false);
    });
  }, []);

  const handleToggle = async (name: string, enabled: boolean) => {
    try {
      await toggleDataSource(name, enabled);
      setSources((prev) =>
        prev.map((s) => (s.name === name ? { ...s, enabled } : s))
      );
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Toggle failed");
    }
  };

  // Group sources by category
  const categories = sources.reduce(
    (acc, s) => {
      if (!acc[s.category]) acc[s.category] = [];
      acc[s.category].push(s);
      return acc;
    },
    {} as Record<string, DataSourceInfo[]>
  );

  return (
    <div>
      <h1 className="text-2xl font-bold mb-2">Settings</h1>
      <p className="text-[var(--text-secondary)] text-sm mb-6">
        Manage data sources and API configuration
      </p>

      {error && (
        <div className="card border-red-800/50 mb-4">
          <p className="text-red-400 text-sm">{error}</p>
        </div>
      )}

      {/* LLM Status */}
      {llmStatus && (
        <div className="card mb-6">
          <h2 className="font-semibold mb-3">LLM Providers</h2>
          <div className="flex gap-4">
            {((llmStatus.providers as string[]) || []).map((name) => {
              const health = (llmStatus.health as Record<string, boolean>) || {};
              const isHealthy = health[name];
              return (
                <div
                  key={name}
                  className="flex items-center gap-2 px-3 py-2 bg-[var(--bg-primary)] rounded-lg"
                >
                  <div
                    className={`w-2 h-2 rounded-full ${
                      isHealthy ? "bg-green-400" : "bg-red-400"
                    }`}
                  />
                  <span className="text-sm capitalize">{name}</span>
                  <span className="text-xs text-[var(--text-secondary)]">
                    {isHealthy ? "healthy" : "down"}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Data Sources */}
      {loading ? (
        <div className="card text-center py-8">
          <p className="text-[var(--text-secondary)]">Loading data sources...</p>
        </div>
      ) : (
        Object.entries(categories).map(([category, catSources]) => (
          <div key={category} className="card mb-4">
            <h2 className="font-semibold mb-3 capitalize">
              {category.replace(/_/g, " ")}
            </h2>
            <div className="space-y-2">
              {catSources.map((source) => (
                <div
                  key={source.name}
                  className="flex items-center justify-between py-2 border-b border-[var(--border-color)]/30 last:border-0"
                >
                  <div className="flex items-center gap-3">
                    <span className="text-sm font-medium capitalize">
                      {source.name.replace(/_/g, " ")}
                    </span>
                    <span className="text-xs text-[var(--text-secondary)]">
                      Priority: {source.priority}
                    </span>
                    {source.requires_key && (
                      <span
                        className={`text-xs px-1.5 py-0.5 rounded ${
                          source.has_key
                            ? "bg-green-900/30 text-green-400"
                            : "bg-yellow-900/30 text-yellow-400"
                        }`}
                      >
                        {source.has_key ? "Key configured" : "Key required"}
                      </span>
                    )}
                  </div>
                  <label className="relative inline-flex items-center cursor-pointer">
                    <input
                      type="checkbox"
                      checked={source.enabled}
                      onChange={(e) =>
                        handleToggle(source.name, e.target.checked)
                      }
                      className="sr-only peer"
                      disabled={source.requires_key && !source.has_key}
                    />
                    <div className="w-9 h-5 bg-[var(--border-color)] peer-checked:bg-[var(--accent-blue)] rounded-full peer-disabled:opacity-50 transition-colors after:content-[''] after:absolute after:top-0.5 after:left-0.5 after:bg-white after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:after:translate-x-4" />
                  </label>
                </div>
              ))}
            </div>
          </div>
        ))
      )}
    </div>
  );
}
