"""
Confidence Calibration - Ensures predicted probabilities match observed frequencies.

Uses isotonic regression on historical prediction outcomes to map
raw model confidence → calibrated probability.  Also builds
calibration curves for monitoring.

Key principle: LLM/ensemble confidence != statistical confidence.
  - Raw confidence is the model's self-assessed certainty.
  - Calibrated confidence is the historically observed success rate
    at that confidence level.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ConfidenceCalibrator:
    """
    Maps raw prediction confidence to calibrated probability using
    isotonic regression fitted on historical prediction outcomes.

    Isotonic regression is preferred over Platt scaling because:
    - It makes no parametric assumptions (sigmoid may not fit)
    - It preserves ordering (monotonic guarantee)
    - It works well with small calibration datasets (50+ samples)
    """

    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins
        self._fitted = False

        # Isotonic regression state: raw_conf → calibrated pairs
        self._calibration_x: Optional[np.ndarray] = None  # sorted raw confs
        self._calibration_y: Optional[np.ndarray] = None  # isotonic values

        # Calibration curve (for monitoring)
        self._curve: Optional[Dict[str, Any]] = None

    def fit(
        self,
        raw_confidences: List[float],
        outcomes: List[bool],
    ):
        """
        Fit the calibrator on historical predictions.

        Args:
            raw_confidences: List of raw confidence values [0, 1]
            outcomes: List of boolean outcomes (True = correct prediction)
        """
        if len(raw_confidences) < 20:
            logger.warning(
                f"Only {len(raw_confidences)} samples — need ≥20 for calibration. "
                f"Passing through raw confidence."
            )
            return

        x = np.array(raw_confidences, dtype=np.float64)
        y = np.array(outcomes, dtype=np.float64)

        # Sort by confidence
        order = np.argsort(x)
        x_sorted = x[order]
        y_sorted = y[order]

        # Isotonic regression (pool adjacent violators algorithm)
        self._calibration_y = self._isotonic_regression(y_sorted)
        self._calibration_x = x_sorted
        self._fitted = True

        # Build calibration curve for monitoring
        self._curve = self._build_curve(x, y)

        logger.info(
            f"Calibrator fitted on {len(x)} samples. "
            f"ECE = {self._curve['expected_calibration_error']:.4f}"
        )

    def calibrate(self, raw_confidence: float) -> float:
        """
        Map a raw confidence to calibrated probability.

        If not fitted, returns the raw confidence unchanged.
        """
        if not self._fitted or self._calibration_x is None:
            return raw_confidence

        # Interpolate: find where raw_confidence falls in the sorted x
        idx = np.searchsorted(self._calibration_x, raw_confidence)
        n = len(self._calibration_x)

        if idx == 0:
            return float(self._calibration_y[0])
        if idx >= n:
            return float(self._calibration_y[-1])

        # Linear interpolation between neighbors
        x_lo = self._calibration_x[idx - 1]
        x_hi = self._calibration_x[idx]
        y_lo = self._calibration_y[idx - 1]
        y_hi = self._calibration_y[idx]

        if x_hi == x_lo:
            return float(y_lo)

        t = (raw_confidence - x_lo) / (x_hi - x_lo)
        calibrated = y_lo + t * (y_hi - y_lo)

        return float(np.clip(calibrated, 0.0, 1.0))

    def get_calibration_curve(self) -> Optional[Dict[str, Any]]:
        """Return the calibration curve data (for plotting / monitoring)."""
        return self._curve

    # ── Isotonic regression (PAVA) ────────────────────────────────

    @staticmethod
    def _isotonic_regression(y: np.ndarray) -> np.ndarray:
        """
        Pool Adjacent Violators Algorithm (PAVA).

        Produces a non-decreasing sequence that minimizes sum of squared
        errors against the input.  This is the core of isotonic regression.
        """
        n = len(y)
        result = y.copy().astype(np.float64)
        weights = np.ones(n, dtype=np.float64)

        # Use a list of blocks: each block is (start, end, value, total_weight)
        blocks: List[List] = []
        for i in range(n):
            blocks.append([i, i, result[i], 1.0])

            # Merge backwards while monotonicity is violated
            while len(blocks) >= 2 and blocks[-2][2] > blocks[-1][2]:
                prev = blocks[-2]
                curr = blocks[-1]
                # Weighted average
                total_w = prev[3] + curr[3]
                merged_val = (prev[2] * prev[3] + curr[2] * curr[3]) / total_w
                blocks[-2] = [prev[0], curr[1], merged_val, total_w]
                blocks.pop()

        # Write back
        for start, end, val, _ in blocks:
            result[start: end + 1] = val

        return result

    # ── Calibration curve ─────────────────────────────────────────

    def _build_curve(
        self, raw_confs: np.ndarray, outcomes: np.ndarray,
    ) -> Dict[str, Any]:
        """Build binned calibration curve + compute ECE."""
        bin_edges = np.linspace(0, 1, self.n_bins + 1)
        bin_centers = []
        bin_accuracies = []
        bin_counts = []

        for i in range(self.n_bins):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            mask = (raw_confs >= lo) & (raw_confs < hi)
            if i == self.n_bins - 1:  # include right edge in last bin
                mask = (raw_confs >= lo) & (raw_confs <= hi)

            count = int(mask.sum())
            if count == 0:
                continue

            avg_conf = float(raw_confs[mask].mean())
            avg_acc = float(outcomes[mask].mean())
            bin_centers.append(avg_conf)
            bin_accuracies.append(avg_acc)
            bin_counts.append(count)

        # Expected Calibration Error (weighted by bin count)
        total = sum(bin_counts)
        ece = 0.0
        if total > 0:
            for center, acc, cnt in zip(bin_centers, bin_accuracies, bin_counts):
                ece += (cnt / total) * abs(acc - center)

        return {
            "bin_centers": bin_centers,
            "bin_accuracies": bin_accuracies,
            "bin_counts": bin_counts,
            "expected_calibration_error": round(ece, 4),
            "n_samples": int(total),
        }


class CalibratorStore:
    """Thread-safe persistence for per-ticker calibrators."""

    _instance: Optional["CalibratorStore"] = None
    _instance_lock = threading.Lock()

    def __init__(self, data_dir: Optional[Path] = None):
        self._dir = data_dir or Path("data/calibration")
        self._dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, ConfidenceCalibrator] = {}
        self._lock = threading.Lock()

    @classmethod
    def get_instance(cls, data_dir: Optional[Path] = None) -> "CalibratorStore":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = CalibratorStore(data_dir)
            return cls._instance

    def get(self, key: str = "global") -> ConfidenceCalibrator:
        """Get or create a calibrator."""
        with self._lock:
            if key not in self._cache:
                self._cache[key] = self._load_or_create(key)
            return self._cache[key]

    def save(self, calibrator: ConfidenceCalibrator, key: str = "global"):
        """Persist calibrator state."""
        with self._lock:
            self._cache[key] = calibrator

        path = self._dir / f"{key}.json"
        try:
            data = {
                "fitted": calibrator._fitted,
                "n_bins": calibrator.n_bins,
                "curve": calibrator._curve,
            }
            if calibrator._calibration_x is not None:
                data["calibration_x"] = calibrator._calibration_x.tolist()
                data["calibration_y"] = calibrator._calibration_y.tolist()
            path.write_text(json.dumps(data, indent=2))
        except Exception as e:
            logger.error(f"Failed to save calibrator {key}: {e}")

    def _load_or_create(self, key: str) -> ConfidenceCalibrator:
        """Load from disk or create new."""
        path = self._dir / f"{key}.json"
        if path.exists():
            try:
                data = json.loads(path.read_text())
                cal = ConfidenceCalibrator(n_bins=data.get("n_bins", 10))
                if data.get("fitted"):
                    cal._fitted = True
                    cal._calibration_x = np.array(data["calibration_x"])
                    cal._calibration_y = np.array(data["calibration_y"])
                    cal._curve = data.get("curve")
                return cal
            except Exception as e:
                logger.warning(f"Failed to load calibrator {key}: {e}")
        return ConfidenceCalibrator()


def fit_calibrator_from_predictions(
    tracker_data_dir: Optional[Path] = None,
    ticker: Optional[str] = None,
) -> ConfidenceCalibrator:
    """
    Convenience: fit a calibrator from the PredictionTracker's evaluated history.

    This bridges the PredictionTracker (which records outcomes) with the
    calibrator (which learns the confidence→accuracy mapping).
    """
    from src.core.prediction_tracker import PredictionTracker

    pt = PredictionTracker.get_instance(tracker_data_dir)
    records = pt._load_evaluated(ticker=ticker, last_n=500)

    if not records:
        logger.info("No evaluated predictions — returning uncalibrated")
        return ConfidenceCalibrator()

    raw_confs = [r.confidence for r in records if r.was_correct is not None]
    outcomes = [r.was_correct for r in records if r.was_correct is not None]

    cal = ConfidenceCalibrator()
    cal.fit(raw_confs, outcomes)

    # Persist
    key = ticker or "global"
    store = CalibratorStore.get_instance()
    store.save(cal, key)

    return cal


# ── Convenience ──────────────────────────────────────────────────

def get_calibrator(key: str = "global") -> ConfidenceCalibrator:
    """Get the stored calibrator (may be unfitted)."""
    return CalibratorStore.get_instance().get(key)
