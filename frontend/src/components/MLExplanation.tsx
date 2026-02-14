"use client";

import type { MLPredictionDetail } from "@/lib/api";

interface MLExplanationProps {
  prediction: MLPredictionDetail;
}

const directionColors: Record<string, string> = {
  UP: "text-green-400",
  DOWN: "text-red-400",
  FLAT: "text-yellow-400",
};

export default function MLExplanation({ prediction }: MLExplanationProps) {
  const explanation = prediction.explanation as Record<string, unknown> | null;
  const maxMag = Math.max(
    ...prediction.model_predictions.map((m) => Math.abs(m.magnitude)),
    0.1,
  );

  // Feature importance from explanation
  const topFeatures: Array<{ name: string; importance: number }> =
    Array.isArray(explanation?.top_features)
      ? (explanation.top_features as Array<{ name: string; importance: number }>)
      : [];
  const featureDrift = explanation?.feature_drift as {
    drift_detected: boolean;
    drifted_count: number;
    total_features: number;
    drift_score: number;
    top_drifted: string[];
  } | null;

  return (
    <div className="space-y-6">
      {/* Ensemble Summary */}
      <div className="card border-[var(--accent-blue)]/30">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-lg font-semibold">ML Ensemble Prediction</h3>
          <span
            className={`text-xl font-bold ${directionColors[prediction.ensemble_direction] || "text-white"}`}
          >
            {prediction.ensemble_direction}{" "}
            {prediction.ensemble_magnitude > 0 ? "+" : ""}
            {prediction.ensemble_magnitude.toFixed(2)}%
          </span>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-center">
          <div>
            <div className="text-xs text-[var(--text-secondary)]">Confidence</div>
            <div className="text-lg font-semibold">
              {(prediction.ensemble_confidence * 100).toFixed(0)}%
            </div>
          </div>
          <div>
            <div className="text-xs text-[var(--text-secondary)]">Std Dev</div>
            <div className="text-lg font-semibold">
              {prediction.prediction_std.toFixed(4)}%
            </div>
          </div>
          <div>
            <div className="text-xs text-[var(--text-secondary)]">Horizon</div>
            <div className="text-lg font-semibold">
              {prediction.prediction_horizon_days}d
            </div>
          </div>
          <div>
            <div className="text-xs text-[var(--text-secondary)]">Models</div>
            <div className="text-lg font-semibold">
              {prediction.model_predictions.length}
            </div>
          </div>
        </div>
      </div>

      {/* Per-model predictions */}
      <div className="card">
        <h4 className="font-semibold mb-4">Individual Model Predictions</h4>
        <div className="space-y-3">
          {prediction.model_predictions.map((model) => (
            <div key={model.model_name}>
              <div className="flex items-center justify-between text-sm mb-1">
                <div className="flex items-center gap-2">
                  <span className="capitalize font-medium">
                    {model.model_name.replace(/_/g, " ")}
                  </span>
                  {prediction.model_weights[model.model_name] && (
                    <span className="text-xs text-[var(--text-secondary)]">
                      w={prediction.model_weights[model.model_name].toFixed(2)}
                    </span>
                  )}
                </div>
                <span
                  className={`font-medium ${directionColors[model.direction] || ""}`}
                >
                  {model.direction} {model.magnitude > 0 ? "+" : ""}
                  {model.magnitude.toFixed(2)}%
                </span>
              </div>
              <div className="flex items-center gap-2">
                <div className="flex-1 h-3 bg-[var(--bg-primary)] rounded-full overflow-hidden relative">
                  <div className="absolute inset-0 flex">
                    <div className="w-1/2" />
                    <div className="w-0.5 bg-[var(--border-color)]" />
                    <div className="w-1/2" />
                  </div>
                  {model.magnitude >= 0 ? (
                    <div
                      className="absolute top-0 h-full bg-green-500/70 rounded-r-full"
                      style={{
                        left: "50%",
                        width: `${(model.magnitude / maxMag) * 50}%`,
                      }}
                    />
                  ) : (
                    <div
                      className="absolute top-0 h-full bg-red-500/70 rounded-l-full"
                      style={{
                        right: "50%",
                        width: `${(Math.abs(model.magnitude) / maxMag) * 50}%`,
                      }}
                    />
                  )}
                </div>
                <span className="text-xs text-[var(--text-secondary)] w-12 text-right">
                  {(model.confidence * 100).toFixed(0)}%
                </span>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Feature importance */}
      {topFeatures.length > 0 ? (
        <div className="card">
          <h4 className="font-semibold mb-3">Top Feature Drivers</h4>
          <div className="space-y-2">
            {topFeatures.slice(0, 8).map((feature, i) => (
              <div key={i} className="flex items-center gap-2 text-sm">
                <span className="w-32 text-[var(--text-secondary)] truncate">
                  {feature.name.replace(/_/g, " ")}
                </span>
                <div className="flex-1 h-2 bg-[var(--bg-primary)] rounded-full overflow-hidden">
                  <div
                    className="h-full bg-[var(--accent-blue)] rounded-full"
                    style={{
                      width: `${Math.min(100, feature.importance * 100)}%`,
                    }}
                  />
                </div>
                <span className="text-xs text-[var(--text-secondary)] w-10 text-right">
                  {(feature.importance * 100).toFixed(1)}%
                </span>
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {/* Feature drift warning */}
      {featureDrift && featureDrift.drift_detected ? (
        <div className="card border-yellow-800/50">
          <div className="flex items-center gap-2 mb-2">
            <span className="text-yellow-400">⚠</span>
            <h4 className="font-semibold text-yellow-400">Feature Drift Detected</h4>
          </div>
          <p className="text-sm text-[var(--text-secondary)] mb-2">
            {featureDrift.drifted_count} of {featureDrift.total_features} features
            have drifted from training distribution (score: {featureDrift.drift_score.toFixed(3)}).
            Prediction confidence has been downgraded.
          </p>
          {featureDrift.top_drifted.length > 0 && (
            <div className="flex flex-wrap gap-1">
              {featureDrift.top_drifted.map((f, i) => (
                <span
                  key={i}
                  className="text-xs px-2 py-0.5 bg-yellow-900/30 text-yellow-400 rounded"
                >
                  {f}
                </span>
              ))}
            </div>
          )}
        </div>
      ) : null}

      {/* Narrative explanation */}
      {explanation?.narrative ? (
        <div className="card">
          <h4 className="font-semibold mb-2">ML Analysis Summary</h4>
          <p className="text-sm text-[var(--text-secondary)] whitespace-pre-line">
            {String(explanation.narrative)}
          </p>
        </div>
      ) : null}
    </div>
  );
}
