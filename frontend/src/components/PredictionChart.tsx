"use client";

interface ModelPrediction {
  model_name: string;
  direction: string;
  magnitude: number;
  confidence: number;
}

interface PredictionChartProps {
  prediction: {
    ensemble_direction: string;
    ensemble_magnitude: number;
    ensemble_confidence: number;
    prediction_std: number;
    model_predictions: ModelPrediction[];
    model_weights: Record<string, number>;
  };
}

const directionColors: Record<string, string> = {
  UP: "text-green-400",
  DOWN: "text-red-400",
  FLAT: "text-yellow-400",
};

export default function PredictionChart({ prediction }: PredictionChartProps) {
  const maxMag = Math.max(
    ...prediction.model_predictions.map((m) => Math.abs(m.magnitude)),
    0.1
  );

  return (
    <div className="space-y-6">
      {/* Ensemble summary */}
      <div className="card border-[var(--accent-blue)]/50">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-lg font-semibold">ML Ensemble Prediction</h3>
          <span
            className={`text-xl font-bold ${directionColors[prediction.ensemble_direction] || "text-white"}`}
          >
            {prediction.ensemble_direction} {prediction.ensemble_magnitude > 0 ? "+" : ""}
            {prediction.ensemble_magnitude.toFixed(2)}%
          </span>
        </div>

        <div className="grid grid-cols-3 gap-4 text-center">
          <div>
            <div className="text-xs text-[var(--text-secondary)]">Confidence</div>
            <div className="text-lg font-semibold">
              {(prediction.ensemble_confidence * 100).toFixed(0)}%
            </div>
          </div>
          <div>
            <div className="text-xs text-[var(--text-secondary)]">
              Prediction Std
            </div>
            <div className="text-lg font-semibold">
              {prediction.prediction_std.toFixed(4)}%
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

      {/* Per-model bars */}
      <div className="card">
        <h4 className="font-semibold mb-4">Model Predictions</h4>
        <div className="space-y-3">
          {prediction.model_predictions.map((model) => (
            <div key={model.model_name}>
              <div className="flex items-center justify-between text-sm mb-1">
                <span className="capitalize">
                  {model.model_name.replace(/_/g, " ")}
                </span>
                <span
                  className={`font-medium ${directionColors[model.direction] || ""}`}
                >
                  {model.magnitude > 0 ? "+" : ""}
                  {model.magnitude.toFixed(2)}%
                </span>
              </div>
              <div className="flex items-center gap-2">
                {/* Magnitude bar */}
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
                {/* Confidence */}
                <span className="text-xs text-[var(--text-secondary)] w-12 text-right">
                  {(model.confidence * 100).toFixed(0)}%
                </span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
