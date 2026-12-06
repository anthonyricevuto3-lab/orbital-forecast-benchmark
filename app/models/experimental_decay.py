"""Experimental decay demonstration. Disabled by default.

The previous synthetic drag formula was dimensionally inconsistent and, after
the 0.001 km/day floor, produced a constant training target. This module
keeps that generator only so the failure can be diagnosed. It is not used
by ordinary analysis. There is no independently evaluated decay dataset in
this repository, so no decay model is treated as authoritative.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class UnusableTargetError(ValueError):
    """Training targets have no usable variation."""


def diagnose_targets(targets) -> Dict:
    """Summarize a target vector and reject constant labels."""
    values = np.asarray(targets, dtype=float)
    if values.size == 0:
        raise UnusableTargetError("target vector is empty")
    if not np.all(np.isfinite(values)):
        raise UnusableTargetError("target vector contains non-finite values")
    std = float(np.std(values))
    unique = int(np.unique(np.round(values, 12)).size)
    report = {
        "count": int(values.size),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": std,
        "unique_rounded_values": unique,
        "usable": bool(std > 1e-8 and unique > 1),
        "label_source": "caller-supplied",
    }
    if not report["usable"]:
        raise UnusableTargetError(
            "targets are constant or otherwise unusable: " + str(report)
        )
    return report


FLOOR_KM_PER_DAY = 0.001
LEGACY_SAMPLE_COUNT = 5000
LEGACY_SEED = 42
LEGACY_EARTH_RADIUS_KM = 6371.0


def legacy_decay_targets(
    n_samples: int = LEGACY_SAMPLE_COUNT,
    seed: int = LEGACY_SEED,
    earth_radius_km: float = LEGACY_EARTH_RADIUS_KM,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Reproduce ``HybridOrbitDecayPredictor._generate_training_data``.

    The committed generator (``n_samples=5000``, ``np.random.seed(42)``,
    Earth radius 6371 km) draws altitude, inclination, eccentricity, mass,
    area, and F10.7, then applies ``max(0.001, rate)``. The expression mixes
    density in kg/m^3 with a kilometer-per-day label and has no consistent
    orbital-energy derivation. This copy uses that same ``np.random.seed``
    sequence, restores the previous NumPy random state, and does not lower
    the floor or add noise.
    """
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        features = []
        raw_rates = []
        for _ in range(n_samples):
            altitude = float(np.random.uniform(200, 2000))
            inclination = float(np.random.uniform(0, 180))
            eccentricity = float(np.random.uniform(0, 0.7))
            mass = float(np.random.uniform(100, 10000))
            area = float(np.random.uniform(1, 100))
            solar_flux = float(np.random.uniform(80, 250))
            if altitude < 300:
                density = 1e-11 * np.exp(-(altitude - 200) / 50)
            elif altitude < 600:
                density = 1e-12 * np.exp(-(altitude - 300) / 100)
            else:
                density = 1e-15 * np.exp(-(altitude - 600) / 200)
            density *= (solar_flux / 150) ** 0.5
            drag_coefficient = 2.2
            ballistic = mass / (drag_coefficient * area)
            rate = (density * area * drag_coefficient * 86400) / (2 * ballistic)
            rate *= (altitude / earth_radius_km) ** 2
            rate *= 1 + eccentricity
            rate *= 1 + 0.1 * np.sin(np.radians(inclination))
            features.append([altitude, inclination, eccentricity, mass, area, solar_flux])
            raw_rates.append(float(rate))
    finally:
        np.random.set_state(state)
    raw = np.asarray(raw_rates, dtype=float)
    targets = np.maximum(raw, FLOOR_KM_PER_DAY)
    unique = int(np.unique(np.round(targets, 12)).size)
    diagnosis = {
        "count": int(targets.size),
        "unique_rounded_values": unique,
        "floor_km_per_day": FLOOR_KM_PER_DAY,
        "fraction_at_floor": float(np.mean(np.isclose(targets, FLOOR_KM_PER_DAY))),
        "minimum": float(np.min(targets)),
        "maximum": float(np.max(targets)),
        "std": float(np.std(targets)),
        "raw_rate_minimum_km_per_day": float(np.min(raw)),
        "raw_rate_maximum_km_per_day": float(np.max(raw)),
        "label_source": "legacy_synthetic_floor",
        "generator": "HybridOrbitDecayPredictor._generate_training_data",
        "seed": seed,
        "earth_radius_km": earth_radius_km,
        "usable": bool(np.std(targets) > 1e-8 and unique > 1),
    }
    if not diagnosis["usable"]:
        diagnosis["reason"] = (
            "targets are constant after the 0.001 km/day floor: " + str(diagnosis["count"])
            + " samples, "
            + str(unique)
            + " unique values, fraction at floor "
            + str(diagnosis["fraction_at_floor"])
        )
    return np.asarray(features, dtype=float), targets, diagnosis


def collapsed_synthetic_targets(n_samples: int = LEGACY_SAMPLE_COUNT, seed: int = LEGACY_SEED):
    """Return the legacy generator's features, floored targets, and diagnosis."""
    return legacy_decay_targets(n_samples=n_samples, seed=seed)


class ExperimentalDecayDemo:
    """Optional regressor. Ordinary analysis must not call ``train``."""

    def __init__(self):
        self.pipeline = None
        self.metrics = {}
        self.is_trained = False
        self.baseline_rmse = None

    def train(self, features, targets) -> Dict:
        """Fit a pipeline on the training split only.

        ``features`` and ``targets`` are split before ``Pipeline.fit``.
        The scaler is not fit on the held-out rows. Synthetic collapsed
        labels are rejected.
        """
        diagnosis = diagnose_targets(targets)
        x_values = np.asarray(features, dtype=float)
        y_values = np.asarray(targets, dtype=float)
        x_train, x_test, y_train, y_test = train_test_split(
            x_values, y_values, test_size=0.25, random_state=42
        )
        self.pipeline = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "forest",
                    RandomForestRegressor(
                        n_estimators=20,
                        max_depth=6,
                        random_state=42,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        self.pipeline.fit(x_train, y_train)
        predicted = self.pipeline.predict(x_test)
        mean_baseline = np.full_like(y_test, float(np.mean(y_train)))
        mse = mean_squared_error(y_test, predicted)
        baseline_mse = mean_squared_error(y_test, mean_baseline)
        self.metrics = {
            "target_diagnosis": diagnosis,
            "held_out_r2": float(r2_score(y_test, predicted)),
            "held_out_rmse": float(np.sqrt(mse)),
            "mean_baseline_rmse": float(np.sqrt(baseline_mse)),
            "label_source": diagnosis.get("label_source", "caller-supplied"),
            "authoritative": False,
        }
        self.baseline_rmse = self.metrics["mean_baseline_rmse"]
        self.is_trained = True
        return self.metrics
