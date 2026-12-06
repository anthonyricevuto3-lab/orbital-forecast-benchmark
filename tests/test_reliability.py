"""Forecast window, snapshots, network failures, and the experimental demo."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from app.models.experimental_decay import (
    ExperimentalDecayDemo,
    UnusableTargetError,
    collapsed_synthetic_targets,
    diagnose_targets,
)
from app.models.tle_parser import SourceOutage, TLEParser
from app.services.analysis import SpaceDebrisService
from app.services.snapshots import build_snapshot, load_snapshot, save_snapshot


class _Config:
    API_TIMEOUT_SECONDS = 1
    MAX_API_RETRIES = 2


NEAR = """VANGUARD 1
1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753
2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667
"""


def test_forecast_days_change_the_analysis_window():
    service = SpaceDebrisService(_Config())
    reference = datetime(2000, 6, 27, 18, 50, 19, tzinfo=timezone.utc)
    short = service.process_single_satellite(NEAR, 1, reference)
    long = service.process_single_satellite(NEAR, 30, reference)
    assert short["status"] == "ok"
    assert short["forecast"]["horizon_time_utc"] != long["forecast"]["horizon_time_utc"]
    assert short["orbital_parameters"]["geocentric_altitude_km_at_horizon"] != pytest.approx(
        long["orbital_parameters"]["geocentric_altitude_km_at_horizon"], abs=1e-3
    )
    assert short["reentry_prediction"]["status"] == "not_estimated"
    assert short["risk_assessment"]["overall_reentry_risk"] is None
    assert short["risk_assessment"]["score_type"] == "heuristic"


def test_propagation_failure_has_no_low_score(monkeypatch):
    service = SpaceDebrisService(_Config())

    def fail(*_args, **_kwargs):
        from app.models.propagation import PropagationError
        raise PropagationError("forced")

    monkeypatch.setattr("app.services.analysis.propagate", fail)
    result = service.process_single_satellite(NEAR, 1, datetime(2000, 6, 27, tzinfo=timezone.utc))
    assert result["status"] == "propagation_failed"
    assert result["risk_assessment"] is None


def test_snapshot_replay_is_stable(tmp_path):
    service = SpaceDebrisService(_Config())
    text = Path("benchmarks/fixture_catalog.tle").read_text(encoding="utf-8")
    snapshot = build_snapshot(text, "unit-test", service.tle_parser)
    path = save_snapshot(snapshot, tmp_path)
    loaded = load_snapshot(path)
    assert loaded["sha256"] == snapshot["sha256"]
    start = datetime(2000, 6, 27, 18, 50, 19, tzinfo=timezone.utc)
    kwargs = dict(start=start, horizon=timedelta(minutes=20), interval=timedelta(seconds=60), screening_distance_km=50)
    one = service.screen_snapshot(loaded, "VANGUARD 1", **kwargs)
    two = service.screen_snapshot(loaded, "VANGUARD 1", **kwargs)
    assert one["encounters"] == two["encounters"]
    assert one["snapshot_sha256"] == snapshot["sha256"]


def test_source_outage_and_stale_flag(monkeypatch):
    parser = TLEParser(_Config())

    def boom(*_args, **_kwargs):
        raise __import__("requests").RequestException("offline")

    monkeypatch.setattr("app.models.tle_parser.requests.get", boom)
    with pytest.raises(SourceOutage):
        parser.fetch_tle_data(5)
    parsed = parser.parse_tle_string(NEAR)
    assert parsed["epoch"]["stale"] is True


def test_collapsed_synthetic_targets_are_rejected_and_real_split_is_isolated():
    _features, targets, diagnosis = collapsed_synthetic_targets(128)
    assert diagnosis["usable"] is False
    with pytest.raises(UnusableTargetError):
        diagnose_targets(targets)
    rng = np.random.default_rng(1)
    features = rng.normal(size=(40, 3))
    labels = features[:, 0] * 2 + 0.1
    demo = ExperimentalDecayDemo()
    metrics = demo.train(features, labels)
    assert metrics["label_source"] == "caller-supplied"
    assert metrics["authoritative"] is False
    scale = demo.pipeline.named_steps["scale"]
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    x_train, _x_test, _y_train, _y_test = train_test_split(features, labels, test_size=0.25, random_state=42)
    expected = StandardScaler().fit(x_train)
    assert scale.mean_ == pytest.approx(expected.mean_)
    assert scale.mean_ != pytest.approx(StandardScaler().fit(features).mean_)
