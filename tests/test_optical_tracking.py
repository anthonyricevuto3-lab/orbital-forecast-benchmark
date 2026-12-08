"""Simulated optical tracking stays off the request path and off the held-out pass."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.optical_tracking import (
    NOISE_SEED,
    angular_separation_deg,
    find_visible_passes,
    fit_initial_orbit,
    imperfect_initial_orbit,
    _add_noise,
    _truth_record,
)


def test_angle_metric_wraps_through_north():
    assert angular_separation_deg(359.5, 0.0, 0.5, 0.0) == pytest.approx(1.0, abs=1e-6)
    wrapped = angular_separation_deg(359.0, 40.0, 1.0, 40.0)
    assert wrapped < 5.0
    assert wrapped < angular_separation_deg(0.0, 0.0, 180.0, 0.0)


def test_held_out_pass_is_not_used_in_the_fit():
    truth = _truth_record()
    passes = find_visible_passes(truth.line1, truth.line2, truth.epoch)
    assert len(passes) >= 2
    rng = np.random.default_rng(NOISE_SEED)
    fit_observations = _add_noise(passes[0], rng)
    held_out = _add_noise(passes[1], rng)
    assert fit_observations[-1]["time"] < held_out[0]["time"]
    initial = imperfect_initial_orbit(truth.line1, truth.line2)
    first = fit_initial_orbit(*initial, fit_observations)
    held_out[0]["azimuth_deg"] = (held_out[0]["azimuth_deg"] + 90.0) % 360.0
    second = fit_initial_orbit(*initial, fit_observations)
    assert first["corrections_deg"] == second["corrections_deg"]
    assert first["observation_count"] == len(fit_observations)
    assert first["observation_count"] != len(fit_observations) + len(held_out)
    assert first["observation_times"][-1] < held_out[0]["time"].isoformat().replace("+00:00", "Z")


def test_saved_optical_result_is_simulated_and_separate():
    report = json.loads(Path("experiments/optical_tracking_results.json").read_text(encoding="utf-8"))
    assert report["claim"].startswith("simulated")
    assert report["separate_from_catalog_benchmark"] is True
    assert report["fit_pass"]["observation_count"] == 13
    assert report["held_out_pass"]["observation_count"] == 15
    assert report["held_out_baseline_rms_deg"] == pytest.approx(0.8262179710382455)
    assert report["held_out_updated_rms_deg"] == pytest.approx(0.06047828071239199)
    assert report["update_reduced_held_out_residual"] is True
    assert "optical_tracking" not in Path("app/routes/__init__.py").read_text(encoding="utf-8")
