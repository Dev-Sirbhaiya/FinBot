"use client";

import { useState, useEffect, useCallback } from "react";
import {
  trainMLModels,
  trainRLModel,
  runSimulation,
  getTrainingStatus,
  listTrainingJobs,
  listModels,
  getWeights,
  getAccuracyStats,
  getLatestSimulation,
  type TrainingJobResponse,
  type ModelInfo,
  type WeightState,
  type AccuracyStats,
  type SimulationResult,
} from "@/lib/api";

export default function TrainingPage() {
  const [ticker, setTicker] = useState("AAPL");
  const [jobs, setJobs] = useState<TrainingJobResponse[]>([]);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [weights, setWeights] = useState<WeightState[]>([]);
  const [accuracy, setAccuracy] = useState<AccuracyStats | null>(null);
  const [simulation, setSimulation] = useState<SimulationResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [activeTab, setActiveTab] = useState<"train" | "models" | "simulate" | "accuracy">("train");
  const [pollingJobId, setPollingJobId] = useState<string | null>(null);

  // Poll for job status
  useEffect(() => {
    if (!pollingJobId) return;
    const interval = setInterval(async () => {
      try {
        const job = await getTrainingStatus(pollingJobId);
        setJobs((prev) =>
          prev.map((j) => (j.job_id === pollingJobId ? job : j))
        );
        if (job.status === "completed" || job.status === "failed") {
          setPollingJobId(null);
          refreshData();
        }
      } catch {
        setPollingJobId(null);
      }
    }, 3000);
    return () => clearInterval(interval);
  }, [pollingJobId]);

  const refreshData = useCallback(async () => {
    try {
      const [jobsRes, modelsRes, weightsRes, accRes] = await Promise.all([
        listTrainingJobs().catch(() => ({ jobs: [], total: 0 })),
        listModels().catch(() => ({ models: [], total: 0 })),
        getWeights().catch(() => ({ weights: [] })),
        getAccuracyStats().catch(() => null),
      ]);
      setJobs(jobsRes.jobs);
      setModels(modelsRes.models);
      setWeights("weights" in weightsRes ? (weightsRes as { weights: WeightState[] }).weights : []);
      setAccuracy(accRes as AccuracyStats | null);
    } catch (e) {
      console.error("Failed to refresh data:", e);
    }
  }, []);

  useEffect(() => {
    refreshData();
  }, [refreshData]);

  const handleTrainML = async () => {
    setLoading(true);
    try {
      const res = await trainMLModels(ticker);
      setJobs((prev) => [...prev, res]);
      setPollingJobId(res.job_id);
    } catch (e) {
      alert(`ML Training failed: ${e}`);
    } finally {
      setLoading(false);
    }
  };

  const handleTrainRL = async () => {
    setLoading(true);
    try {
      const res = await trainRLModel(ticker);
      setJobs((prev) => [...prev, res]);
      setPollingJobId(res.job_id);
    } catch (e) {
      alert(`RL Training failed: ${e}`);
    } finally {
      setLoading(false);
    }
  };

  const handleSimulate = async () => {
    setLoading(true);
    try {
      const res = await runSimulation(ticker, 90, 5);
      setJobs((prev) => [...prev, res]);
      setPollingJobId(res.job_id);
    } catch (e) {
      alert(`Simulation failed: ${e}`);
    } finally {
      setLoading(false);
    }
  };

  const handleLoadSimulation = async () => {
    try {
      const sim = await getLatestSimulation(ticker);
      setSimulation(sim);
    } catch {
      setSimulation(null);
    }
  };

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100 p-6">
      <div className="max-w-7xl mx-auto">
        <h1 className="text-3xl font-bold mb-2">Training & Simulation</h1>
        <p className="text-gray-400 mb-6">
          Train ML/RL models, run backtests, and monitor prediction accuracy
        </p>

        {/* Ticker input */}
        <div className="flex items-center gap-4 mb-6">
          <label className="text-sm text-gray-400">Ticker:</label>
          <input
            type="text"
            value={ticker}
            onChange={(e) => setTicker(e.target.value.toUpperCase())}
            className="bg-gray-800 border border-gray-700 rounded px-3 py-2 w-32 text-white"
            placeholder="AAPL"
          />
          <button
            onClick={refreshData}
            className="px-3 py-2 text-sm bg-gray-800 rounded border border-gray-700 hover:bg-gray-700"
          >
            Refresh
          </button>
        </div>

        {/* Tabs */}
        <div className="flex gap-1 mb-6 border-b border-gray-800">
          {(["train", "models", "simulate", "accuracy"] as const).map((tab) => (
            <button
              key={tab}
              onClick={() => setActiveTab(tab)}
              className={`px-4 py-2 text-sm font-medium capitalize rounded-t ${
                activeTab === tab
                  ? "bg-gray-800 text-white border-b-2 border-blue-500"
                  : "text-gray-400 hover:text-gray-200"
              }`}
            >
              {tab === "train"
                ? "Train Models"
                : tab === "models"
                  ? "Model Registry"
                  : tab === "simulate"
                    ? "Simulation"
                    : "Accuracy"}
            </button>
          ))}
        </div>

        {/* Training Tab */}
        {activeTab === "train" && (
          <div className="space-y-6">
            {/* Training Actions */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <TrainCard
                title="ML Models"
                description="Train LSTM, Transformer, XGBoost, RandomForest & Prophet on historical data"
                buttonText="Train ML"
                onClick={handleTrainML}
                loading={loading}
                color="blue"
              />
              <TrainCard
                title="RL Agent"
                description="Train PPO paper trading agent via reinforcement learning simulation"
                buttonText="Train RL"
                onClick={handleTrainRL}
                loading={loading}
                color="purple"
              />
              <TrainCard
                title="Backtest Simulation"
                description="Run walk-forward backtest over 90 days to measure prediction accuracy"
                buttonText="Simulate"
                onClick={handleSimulate}
                loading={loading}
                color="emerald"
              />
            </div>

            {/* Jobs List */}
            <div className="bg-gray-900 rounded-lg border border-gray-800 p-4">
              <h3 className="text-lg font-semibold mb-3">Training Jobs</h3>
              {jobs.length === 0 ? (
                <p className="text-gray-500 text-sm">No training jobs yet</p>
              ) : (
                <div className="space-y-2">
                  {[...jobs].reverse().map((job) => (
                    <JobRow key={job.job_id} job={job} />
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {/* Models Tab */}
        {activeTab === "models" && (
          <div className="space-y-6">
            {/* Per-Model Comparison from latest completed ML job */}
            {(() => {
              const latestMLJob = [...jobs]
                .reverse()
                .find((j) => j.type === "ml" && j.status === "completed" && j.ticker === ticker);
              const modelResults = latestMLJob?.results?.model_results as
                | Record<string, { cv_mse?: number; test_mse?: number; error?: string }>
                | undefined;
              if (!modelResults) return null;
              const modelOrder = ["xgboost", "random_forest", "lstm", "transformer", "prophet"];
              const allMSEs = Object.values(modelResults)
                .flatMap((r) => [r.cv_mse, r.test_mse].filter((v) => v !== undefined) as number[]);
              const maxMSE = Math.max(...allMSEs, 0.001);
              return (
                <div className="bg-gray-900 rounded-lg border border-gray-800 p-4">
                  <h3 className="text-lg font-semibold mb-1">Model Comparison</h3>
                  <p className="text-gray-500 text-xs mb-4">
                    Per-model training metrics from latest {ticker} run — lower MSE is better
                  </p>
                  <div className="space-y-4">
                    {modelOrder.map((name) => {
                      const r = modelResults[name];
                      if (!r) return null;
                      const failed = !!r.error;
                      return (
                        <div key={name}>
                          <div className="flex items-center justify-between text-sm mb-1">
                            <span className="font-medium capitalize w-32">
                              {name.replace("_", " ")}
                            </span>
                            {failed ? (
                              <span className="text-red-400 text-xs">{r.error}</span>
                            ) : (
                              <div className="flex gap-4 text-xs text-gray-400">
                                {r.cv_mse !== undefined && (
                                  <span>CV MSE: <span className="text-white">{r.cv_mse.toFixed(6)}</span></span>
                                )}
                                {r.test_mse !== undefined && (
                                  <span>Test MSE: <span className="text-white">{r.test_mse.toFixed(6)}</span></span>
                                )}
                              </div>
                            )}
                          </div>
                          {!failed && (
                            <div className="flex gap-1 h-2">
                              {r.cv_mse !== undefined && (
                                <div className="relative flex-1 bg-gray-800 rounded-full overflow-hidden h-2">
                                  <div
                                    className="absolute top-0 left-0 h-full bg-blue-500/70 rounded-full"
                                    style={{ width: `${Math.min((r.cv_mse / maxMSE) * 100, 100)}%` }}
                                  />
                                </div>
                              )}
                              {r.test_mse !== undefined && (
                                <div className="relative flex-1 bg-gray-800 rounded-full overflow-hidden h-2">
                                  <div
                                    className="absolute top-0 left-0 h-full bg-emerald-500/70 rounded-full"
                                    style={{ width: `${Math.min((r.test_mse / maxMSE) * 100, 100)}%` }}
                                  />
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                  <div className="flex gap-4 mt-3 text-xs text-gray-500">
                    <span className="flex items-center gap-1"><span className="w-3 h-2 bg-blue-500/70 rounded inline-block" /> CV MSE (walk-forward)</span>
                    <span className="flex items-center gap-1"><span className="w-3 h-2 bg-emerald-500/70 rounded inline-block" /> Test MSE (held-out)</span>
                  </div>
                </div>
              );
            })()}

            {/* Registered Models Table */}
            <div className="bg-gray-900 rounded-lg border border-gray-800 p-4">
              <h3 className="text-lg font-semibold mb-3">
                Registered Models ({models.length})
              </h3>
              {models.length === 0 ? (
                <p className="text-gray-500 text-sm">
                  No models registered. Train ML models first.
                </p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="text-gray-400 border-b border-gray-800">
                        <th className="text-left py-2 px-2">Model</th>
                        <th className="text-left py-2 px-2">Type</th>
                        <th className="text-left py-2 px-2">Ticker</th>
                        <th className="text-left py-2 px-2">Version</th>
                        <th className="text-left py-2 px-2">Samples</th>
                        <th className="text-left py-2 px-2">Trained At</th>
                        <th className="text-left py-2 px-2">Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {models.map((m) => (
                        <tr
                          key={m.model_id}
                          className="border-b border-gray-800/50 hover:bg-gray-800/50"
                        >
                          <td className="py-2 px-2 font-mono text-xs">
                            {m.model_id}
                          </td>
                          <td className="py-2 px-2">{m.model_type}</td>
                          <td className="py-2 px-2">{m.ticker || "—"}</td>
                          <td className="py-2 px-2">{m.version}</td>
                          <td className="py-2 px-2">
                            {m.training_samples.toLocaleString()}
                          </td>
                          <td className="py-2 px-2 text-xs text-gray-400">
                            {new Date(m.trained_at).toLocaleDateString()}
                          </td>
                          <td className="py-2 px-2">
                            <span
                              className={`px-2 py-0.5 rounded text-xs ${
                                m.is_active
                                  ? "bg-green-900 text-green-300"
                                  : "bg-red-900 text-red-300"
                              }`}
                            >
                              {m.is_active ? "Active" : "Inactive"}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Simulation Tab */}
        {activeTab === "simulate" && (
          <div className="space-y-6">
            <div className="flex gap-3 items-center">
              <button
                onClick={handleLoadSimulation}
                className="px-4 py-2 text-sm bg-emerald-700 rounded hover:bg-emerald-600"
              >
                Load Latest for {ticker}
              </button>
            </div>

            {simulation ? (
              <SimulationView simulation={simulation} />
            ) : (
              <p className="text-gray-500">
                Run a simulation or load a previous result
              </p>
            )}
          </div>
        )}

        {/* Accuracy Tab */}
        {activeTab === "accuracy" && (
          <div className="space-y-6">
            {/* Accuracy Stats */}
            {accuracy && (
              <div className="bg-gray-900 rounded-lg border border-gray-800 p-4">
                <h3 className="text-lg font-semibold mb-3">
                  Prediction Accuracy
                </h3>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  <StatBox
                    label="Overall Accuracy"
                    value={`${(accuracy.accuracy * 100).toFixed(1)}%`}
                    color={accuracy.accuracy > 0.55 ? "green" : accuracy.accuracy > 0.45 ? "yellow" : "red"}
                  />
                  <StatBox
                    label="Total Predictions"
                    value={String(accuracy.total)}
                  />
                  <StatBox
                    label="Avg Confidence"
                    value={
                      accuracy.avg_confidence
                        ? `${(accuracy.avg_confidence * 100).toFixed(1)}%`
                        : "—"
                    }
                  />
                  <StatBox
                    label="Avg Return"
                    value={
                      accuracy.avg_return_pct !== undefined
                        ? `${accuracy.avg_return_pct.toFixed(2)}%`
                        : "—"
                    }
                    color={
                      (accuracy.avg_return_pct ?? 0) > 0
                        ? "green"
                        : (accuracy.avg_return_pct ?? 0) < 0
                          ? "red"
                          : "gray"
                    }
                  />
                </div>

                {accuracy.by_recommendation && (
                  <div className="mt-4">
                    <h4 className="text-sm text-gray-400 mb-2">
                      By Recommendation
                    </h4>
                    <div className="grid grid-cols-3 gap-3">
                      {Object.entries(accuracy.by_recommendation).map(
                        ([rec, stats]) => (
                          <div
                            key={rec}
                            className="bg-gray-800 rounded p-3 text-center"
                          >
                            <div className="text-sm text-gray-400">{rec}</div>
                            <div className="text-xl font-bold">
                              {(stats.accuracy * 100).toFixed(1)}%
                            </div>
                            <div className="text-xs text-gray-500">
                              {stats.correct}/{stats.total}
                            </div>
                          </div>
                        )
                      )}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Learned Weights */}
            <div className="bg-gray-900 rounded-lg border border-gray-800 p-4">
              <h3 className="text-lg font-semibold mb-3">
                RL Learned Signal Weights
              </h3>
              {weights.length === 0 ? (
                <p className="text-gray-500 text-sm">
                  No learned weights yet. Weights adjust as predictions are
                  evaluated.
                </p>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                  {weights.map((w) => (
                    <WeightCard key={w.ticker} state={w} />
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

// ── Subcomponents ────────────────────────────────────────────────

function TrainCard({
  title,
  description,
  buttonText,
  onClick,
  loading,
  color,
}: {
  title: string;
  description: string;
  buttonText: string;
  onClick: () => void;
  loading: boolean;
  color: string;
}) {
  const colorMap: Record<string, string> = {
    blue: "bg-blue-700 hover:bg-blue-600",
    purple: "bg-purple-700 hover:bg-purple-600",
    emerald: "bg-emerald-700 hover:bg-emerald-600",
  };
  return (
    <div className="bg-gray-900 rounded-lg border border-gray-800 p-4">
      <h3 className="font-semibold mb-1">{title}</h3>
      <p className="text-gray-400 text-sm mb-4">{description}</p>
      <button
        onClick={onClick}
        disabled={loading}
        className={`w-full py-2 rounded text-sm font-medium ${
          loading
            ? "bg-gray-700 cursor-not-allowed"
            : colorMap[color] || colorMap.blue
        }`}
      >
        {loading ? "Starting..." : buttonText}
      </button>
    </div>
  );
}

function JobRow({ job }: { job: TrainingJobResponse }) {
  const statusColors: Record<string, string> = {
    queued: "text-yellow-400",
    running: "text-blue-400",
    completed: "text-green-400",
    failed: "text-red-400",
  };
  return (
    <div className="flex items-center justify-between bg-gray-800/50 rounded px-3 py-2 text-sm">
      <div className="flex items-center gap-3">
        <span className="font-mono text-xs text-gray-500">{job.job_id}</span>
        <span className="text-gray-300">{job.ticker}</span>
        <span className="text-gray-500 text-xs uppercase">{job.type}</span>
      </div>
      <div className="flex items-center gap-3">
        {job.progress !== undefined && job.status === "running" && (
          <div className="w-24 bg-gray-700 rounded-full h-1.5">
            <div
              className="bg-blue-500 h-1.5 rounded-full transition-all"
              style={{ width: `${job.progress}%` }}
            />
          </div>
        )}
        <span className={`text-xs font-medium ${statusColors[job.status] || "text-gray-400"}`}>
          {job.status}
        </span>
      </div>
    </div>
  );
}

function StatBox({
  label,
  value,
  color = "gray",
}: {
  label: string;
  value: string;
  color?: string;
}) {
  const colorMap: Record<string, string> = {
    green: "text-green-400",
    red: "text-red-400",
    yellow: "text-yellow-400",
    gray: "text-gray-100",
  };
  return (
    <div className="bg-gray-800 rounded p-3">
      <div className="text-xs text-gray-400 mb-1">{label}</div>
      <div className={`text-xl font-bold ${colorMap[color] || colorMap.gray}`}>
        {value}
      </div>
    </div>
  );
}

function WeightCard({ state }: { state: WeightState }) {
  const signals = ["debate", "ml", "rl"] as const;
  return (
    <div className="bg-gray-800 rounded p-4">
      <div className="flex justify-between items-center mb-3">
        <span className="font-semibold">{state.ticker}</span>
        <span className="text-xs text-gray-500">
          {state.total_observations} obs
        </span>
      </div>
      <div className="space-y-2">
        {signals.map((signal) => (
          <div key={signal} className="flex items-center gap-2">
            <span className="text-xs text-gray-400 w-14 capitalize">
              {signal}
            </span>
            <div className="flex-1 bg-gray-700 rounded-full h-2">
              <div
                className={`h-2 rounded-full ${
                  signal === "debate"
                    ? "bg-blue-500"
                    : signal === "ml"
                      ? "bg-purple-500"
                      : "bg-emerald-500"
                }`}
                style={{ width: `${(state.weights[signal] || 0) * 100}%` }}
              />
            </div>
            <span className="text-xs font-mono w-12 text-right">
              {((state.weights[signal] || 0) * 100).toFixed(1)}%
            </span>
          </div>
        ))}
      </div>
      {state.signal_accuracy && (
        <div className="mt-3 pt-3 border-t border-gray-700">
          <div className="text-xs text-gray-500 mb-1">Signal Accuracy</div>
          <div className="flex gap-3 text-xs">
            {signals.map((s) => (
              <span key={s} className="text-gray-400">
                {s}: {((state.signal_accuracy[s] || 0) * 100).toFixed(0)}%
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function SimulationView({ simulation }: { simulation: SimulationResult }) {
  return (
    <div className="space-y-4">
      {/* Metrics */}
      <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-3">
        <StatBox
          label="Accuracy"
          value={`${(simulation.accuracy * 100).toFixed(1)}%`}
          color={simulation.accuracy > 0.55 ? "green" : simulation.accuracy > 0.45 ? "yellow" : "red"}
        />
        <StatBox
          label="Total Return"
          value={`${simulation.total_return_pct.toFixed(2)}%`}
          color={simulation.total_return_pct > 0 ? "green" : "red"}
        />
        <StatBox
          label="Sharpe Ratio"
          value={simulation.sharpe_ratio.toFixed(2)}
          color={simulation.sharpe_ratio > 1 ? "green" : simulation.sharpe_ratio > 0 ? "yellow" : "red"}
        />
        <StatBox
          label="Max Drawdown"
          value={`${simulation.max_drawdown_pct.toFixed(2)}%`}
          color="red"
        />
        <StatBox
          label="Win Rate"
          value={`${(simulation.win_rate * 100).toFixed(1)}%`}
          color={simulation.win_rate > 0.55 ? "green" : "yellow"}
        />
        <StatBox
          label="Profit Factor"
          value={simulation.profit_factor.toFixed(2)}
          color={simulation.profit_factor > 1.5 ? "green" : simulation.profit_factor > 1 ? "yellow" : "red"}
        />
      </div>

      {/* Equity Curve */}
      <div className="bg-gray-900 rounded-lg border border-gray-800 p-4">
        <h3 className="text-sm font-semibold mb-3 text-gray-400">
          Equity Curve ({simulation.ticker}: {simulation.start_date} to{" "}
          {simulation.end_date})
        </h3>
        <div className="h-48">
          <EquityCurve steps={simulation.steps} />
        </div>
      </div>

      {/* Prediction Log */}
      <div className="bg-gray-900 rounded-lg border border-gray-800 p-4">
        <h3 className="text-sm font-semibold mb-3 text-gray-400">
          Step-by-step Predictions ({simulation.total_steps} steps)
        </h3>
        <div className="max-h-64 overflow-y-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-gray-500 border-b border-gray-800 sticky top-0 bg-gray-900">
                <th className="text-left py-1 px-2">Date</th>
                <th className="text-left py-1 px-2">Price</th>
                <th className="text-left py-1 px-2">Predicted</th>
                <th className="text-left py-1 px-2">Actual</th>
                <th className="text-left py-1 px-2">Position</th>
                <th className="text-right py-1 px-2">Return</th>
                <th className="text-right py-1 px-2">Cumulative</th>
              </tr>
            </thead>
            <tbody>
              {simulation.steps.slice(0, 100).map((s, i) => (
                <tr
                  key={i}
                  className={`border-b border-gray-800/30 ${
                    s.was_correct ? "" : "bg-red-950/20"
                  }`}
                >
                  <td className="py-1 px-2 text-gray-400">{s.date}</td>
                  <td className="py-1 px-2">${s.price.toFixed(2)}</td>
                  <td
                    className={`py-1 px-2 ${
                      s.predicted_direction === "UP"
                        ? "text-green-400"
                        : s.predicted_direction === "DOWN"
                          ? "text-red-400"
                          : "text-gray-400"
                    }`}
                  >
                    {s.predicted_direction}
                  </td>
                  <td
                    className={`py-1 px-2 ${
                      s.actual_direction === "UP"
                        ? "text-green-400"
                        : s.actual_direction === "DOWN"
                          ? "text-red-400"
                          : "text-gray-400"
                    }`}
                  >
                    {s.actual_direction}
                  </td>
                  <td className="py-1 px-2 text-gray-300">{s.position}</td>
                  <td
                    className={`py-1 px-2 text-right ${
                      s.position_return_pct > 0
                        ? "text-green-400"
                        : s.position_return_pct < 0
                          ? "text-red-400"
                          : "text-gray-500"
                    }`}
                  >
                    {s.position_return_pct.toFixed(2)}%
                  </td>
                  <td
                    className={`py-1 px-2 text-right ${
                      s.cumulative_return_pct > 0
                        ? "text-green-400"
                        : "text-red-400"
                    }`}
                  >
                    {s.cumulative_return_pct.toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

function EquityCurve({ steps }: { steps: SimulationResult["steps"] }) {
  if (steps.length === 0) return <div className="text-gray-500">No data</div>;

  const values = steps.map((s) => s.cumulative_return_pct);
  const min = Math.min(...values, 0);
  const max = Math.max(...values, 1);
  const range = max - min || 1;

  const width = 800;
  const height = 180;
  const padding = 20;
  const plotWidth = width - 2 * padding;
  const plotHeight = height - 2 * padding;

  const points = values
    .map((v, i) => {
      const x = padding + (i / Math.max(values.length - 1, 1)) * plotWidth;
      const y = height - padding - ((v - min) / range) * plotHeight;
      return `${x},${y}`;
    })
    .join(" ");

  const zeroY = height - padding - ((0 - min) / range) * plotHeight;

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-full">
      {/* Zero line */}
      <line
        x1={padding}
        y1={zeroY}
        x2={width - padding}
        y2={zeroY}
        stroke="#374151"
        strokeDasharray="4"
      />
      {/* Curve */}
      <polyline
        points={points}
        fill="none"
        stroke={values[values.length - 1] >= 0 ? "#10b981" : "#ef4444"}
        strokeWidth="2"
      />
      {/* Labels */}
      <text x={padding} y={15} className="fill-gray-500 text-[10px]">
        {max.toFixed(1)}%
      </text>
      <text x={padding} y={height - 5} className="fill-gray-500 text-[10px]">
        {min.toFixed(1)}%
      </text>
    </svg>
  );
}
