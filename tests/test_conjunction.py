"""Close-approach screening behavior."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from app.models.conjunction import screen_pair
from app.services.analysis import SpaceDebrisService


class _Config:
    pass


def _load_blocks():
    text = open("benchmarks/fixture_catalog.tle", encoding="utf-8").read()
    return [block.strip() for block in text.split("\n\n") if block.strip()]


def _constant(position):
    def state(_moment):
        return np.asarray(position, dtype=float), np.zeros(3)

    return state


def test_boundary_minimum_and_multiple_minima():
    start = datetime(2000, 1, 1, tzinfo=timezone.utc)
    times = [start + timedelta(seconds=10 * i) for i in range(5)]
    # Distances: 1, 8, 2, 9, 1. Two endpoint minima and one interior minimum.
    samples = {
        times[0]: 1.0,
        times[1]: 8.0,
        times[2]: 2.0,
        times[3]: 9.0,
        times[4]: 1.0,
    }

    def debris(_moment):
        return np.array([samples[_moment], 0, 0]), np.array([1.0, 0, 0])

    found = screen_pair(
        _constant([0, 0, 0]),
        debris,
        times,
        3.0,
        {
            "protected_catalog": 1,
            "debris_catalog": 2,
            "protected_name": "P",
            "debris_name": "D",
        },
        refine=False,
    )
    assert len(found) == 3
    assert found[0].time_utc.startswith("2000-01-01T00:00:00")


def test_coarse_grid_misses_a_peak_between_samples():
    start = datetime(2000, 1, 1, tzinfo=timezone.utc)
    times = [start, start + timedelta(seconds=10)]

    def debris(moment):
        # 100 km at the samples, 1 km halfway between them.
        if moment in times:
            return np.array([100.0, 0, 0]), np.zeros(3)
        return np.array([1.0, 0, 0]), np.zeros(3)

    found = screen_pair(
        _constant([0, 0, 0]),
        debris,
        times,
        5.0,
        {"protected_catalog": 1, "debris_catalog": 2, "protected_name": "P", "debris_name": "D"},
    )
    assert found == []


def test_refinement_matches_slower_reference_on_sgp4_pair():
    blocks = _load_blocks()
    service = SpaceDebrisService(_Config())
    parser = service.tle_parser
    protected = parser.parse_tle_string(blocks[0])
    close = parser.parse_tle_string(blocks[1])
    start = protected["epoch"]["datetime"]
    horizon = timedelta(minutes=20)
    coarse = timedelta(seconds=60)
    result = service.screen(blocks[0], blocks[1], start, horizon, coarse, 50)
    assert result["encounters"], result
    best = result["encounters"][0]

    from app.models.propagation import propagate, satellite_from_tle

    sat_p = satellite_from_tle(protected["raw_lines"]["line1"], protected["raw_lines"]["line2"])
    sat_d = satellite_from_tle(close["raw_lines"]["line1"], close["raw_lines"]["line2"])
    slow_best = None
    moment = start
    while moment <= start + horizon:
        miss = np.linalg.norm(propagate(sat_d, moment)[0] - propagate(sat_p, moment)[0])
        if slow_best is None or miss < slow_best:
            slow_best = miss
        moment += timedelta(seconds=1)
    assert best["miss_distance_km"] == pytest.approx(slow_best, abs=0.05)


def test_catalog_rules_and_stable_order():
    blocks = _load_blocks()
    service = SpaceDebrisService(_Config())
    protected = blocks[0]
    debris = "\n".join(blocks[1:])
    start = datetime(2000, 6, 27, 18, 50, 19, tzinfo=timezone.utc)
    first = service.screen(protected, debris, start, timedelta(minutes=30), timedelta(seconds=60), 50)
    second = service.screen(protected, debris, start, timedelta(minutes=30), timedelta(seconds=60), 50)
    assert [item["miss_distance_km"] for item in first["encounters"]] == [
        item["miss_distance_km"] for item in second["encounters"]
    ]
    statuses = {item["status"] for item in first["objects"]}
    assert "skipped_self" in statuses
    assert "skipped_duplicate" in statuses
    assert "propagation_failed" not in statuses or first["counts"]["failure"] >= 1
    assert first["counts"]["failure"] >= 1
    assert first["counts"]["skipped"] >= 2
    assert first["not_a_collision_probability"] is True
    empty = service.screen(protected, "", start, timedelta(minutes=30), timedelta(seconds=60), 50)
    assert empty["encounters"] == []


def test_clearly_separated_object_is_not_inside_a_tight_threshold():
    blocks = _load_blocks()
    service = SpaceDebrisService(_Config())
    start = datetime(2000, 6, 27, 18, 50, 19, tzinfo=timezone.utc)
    result = service.screen(blocks[0], blocks[2], start, timedelta(minutes=10), timedelta(seconds=60), 10)
    assert result["counts"]["success"] == 1
    assert result["encounters"] == []
