"""Multi-pass optical benchmark: pairing, isolation, repeats, and failed fits."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from experiments.optical_benchmark import (
    assign_bin,
    evaluate_trial,
    gap_days,
    load_config,
    select_catalog_ids,
    select_pass_pairs,
    summarize_trials,
)
from experiments.optical_tracking import (
    find_visible_passes,
    imperfect_initial_orbit,
    _truth_record,
)


def _pass(start: datetime, count: int = 8):
    return [
        {
            "time": start + timedelta(seconds=30 * index),
            "azimuth_deg": 10.0,
            "elevation_deg": 20.0,
        }
        for index in range(count)
    ]


def test_pass_pairs_stay_chronological_and_keep_long_gaps():
    origin = datetime(2009, 4, 20, tzinfo=timezone.utc)
    passes = [
        _pass(origin),
        _pass(origin + timedelta(hours=2)),
        _pass(origin + timedelta(days=2, hours=2)),
        _pass(origin + timedelta(days=4, hours=3)),
    ]
    # A reversed candidate would have a negative gap and must be omitted.
    passes.append(_pass(origin + timedelta(hours=1)))
    selected = select_pass_pairs(passes, [2.0, 4.0])
    assert (0, 1) in selected
    assert (0, 2) in selected
    assert (0, 3) in selected
    assert all(earlier < later for earlier, later in selected)
    assert all(gap_days(passes[earlier], passes[later]) > 0 for earlier, later in selected)
    assert (3, 4) not in selected
    short = gap_days(passes[0], passes[1])
    assert short == pytest.approx((2 * 3600 - 7 * 30) / 86400.0)
    assert assign_bin(short, [0.0, 0.25, 1.5, 3.0]) == "[0, 0.25)"
    assert assign_bin(2.1, [0.0, 0.25, 1.5, 3.0]) == "[1.5, 3)"
    assert assign_bin(4.2, [0.0, 0.25, 1.5, 3.0]) == "[3, inf)"


def test_catalog_spacing_is_deterministic():
    assert select_catalog_ids([30, 10, 20, 40], 2) == [10, 30]
    assert select_catalog_ids([1, 1, 2], 5) == [1, 2]


def test_fit_uses_the_earlier_pass_and_the_same_initial_orbit(monkeypatch):
    origin = datetime(2009, 4, 20, tzinfo=timezone.utc)
    fit_pass = _pass(origin)
    eval_pass = _pass(origin + timedelta(hours=3))
    truth = _truth_record()
    seen = {}

    def fake_fit(line1, line2, observations):
        seen["lines"] = (line1, line2)
        seen["times"] = [item["time"] for item in observations]
        return {
            "line1": line1,
            "line2": line2,
            "corrections_deg": {},
            "observation_count": len(observations),
            "observation_times": [],
        }

    def fake_score(line1, line2, observations):
        seen.setdefault("scored", []).append([item["time"] for item in observations])
        return [{"angular_residual_deg": 0.2} for _item in observations]

    monkeypatch.setattr("experiments.optical_benchmark.fit_initial_orbit", fake_fit)
    monkeypatch.setattr("experiments.optical_benchmark._score_pass", fake_score)
    config = load_config()
    trial = evaluate_trial(truth.line1, truth.line2, fit_pass, eval_pass, 33757, config)
    assert seen["lines"] == imperfect_initial_orbit(truth.line1, truth.line2)
    assert seen["times"] == [item["time"] for item in fit_pass]
    assert seen["times"][-1] < eval_pass[0]["time"]
    assert all(times == [item["time"] for item in eval_pass] for times in seen["scored"])
    assert trial["fit_status"] == "ok"
    assert trial["paired_change_deg"] == 0.0


def test_repeat_seeds_are_aggregated_before_the_pair_count():
    config = load_config()
    trials = [
        _trial(33757, "a", "b", 0.1, 1, 1.0, 0.4),
        _trial(33757, "a", "b", 0.1, 2, 1.0, 0.6),
        _trial(33758, "a", "b", 2.0, 1, 0.2, 0.5),
        _trial(33758, "a", "b", 2.0, 2, 0.2, 0.5),
    ]
    summary = summarize_trials(trials, config)
    assert summary["distinct_pair_count"] == 2
    assert summary["pairs_entering_comparison"] == 2
    assert summary["pairs_improved"] == 1
    assert summary["pairs_worsened"] == 1
    first = summary["pairs"][0]
    assert first["median_paired_change_deg"] == pytest.approx(float(np.median([-0.6, -0.4])))
    assert summary["median_paired_change_deg"] == pytest.approx(
        float(np.median([first["median_paired_change_deg"], 0.3]))
    )
    labels = [item["label"] for item in summary["bins"]]
    assert "[0, 0.25)" in labels
    assert "[1.5, 3)" in labels
    assert "[3, inf)" in labels
    empty = [item for item in summary["bins"] if item["label"] == "[3, inf)"][0]
    assert empty["pair_count"] == 0
    assert empty["median_paired_change_deg"] is None


def test_failed_fits_stay_out_of_the_comparison(monkeypatch):
    origin = datetime(2009, 4, 20, tzinfo=timezone.utc)
    fit_pass = _pass(origin)
    eval_pass = _pass(origin + timedelta(hours=3))
    truth = _truth_record()

    def boom(_line1, _line2, _observations):
        raise RuntimeError("singular jacobian")

    monkeypatch.setattr("experiments.optical_benchmark.fit_initial_orbit", boom)
    monkeypatch.setattr(
        "experiments.optical_benchmark._score_pass",
        lambda _a, _b, observations: [{"angular_residual_deg": 0.5} for _item in observations],
    )
    config = load_config()
    failed = evaluate_trial(truth.line1, truth.line2, fit_pass, eval_pass, 11, config)
    assert failed["fit_status"] == "failed"
    assert "singular jacobian" in failed["fit_reason"]
    assert failed["updated_rms_deg"] is None
    success = _trial(truth.catalog_id, "fit", "eval", 0.1, 12, 1.0, 0.25)
    failed_row = {
        "catalog_id": truth.catalog_id,
        "fit_pass_id": "fit",
        "eval_pass_id": "eval",
        "gap_days": 0.1,
        "seed": 11,
        "fit_status": "failed",
        "fit_reason": failed["fit_reason"],
        "baseline_rms_deg": failed["baseline_rms_deg"],
        "updated_rms_deg": None,
        "paired_change_deg": None,
    }
    summary = summarize_trials([failed_row, success], config)
    assert summary["fit_failure_trial_count"] == 1
    assert summary["pairs_entering_comparison"] == 1
    assert summary["pairs_improved"] == 1
    assert summary["failures"][0]["seed"] == 11


def test_documented_33757_pair_still_matches_the_single_pass_example():
    truth = _truth_record()
    passes = find_visible_passes(truth.line1, truth.line2, truth.epoch)
    config = load_config()
    trial = evaluate_trial(truth.line1, truth.line2, passes[0], passes[1], 33757, config)
    assert trial["fit_status"] == "ok"
    assert trial["fit_observation_count"] == 13
    assert trial["eval_observation_count"] == 15
    assert trial["baseline_rms_deg"] == pytest.approx(0.8262179710382455)
    assert trial["updated_rms_deg"] == pytest.approx(0.06047828071239199)
    assert "optical_benchmark" not in open("app/routes/__init__.py", encoding="utf-8").read()


def _trial(catalog_id, fit_id, eval_id, gap, seed, baseline, updated):
    return {
        "catalog_id": catalog_id,
        "fit_pass_id": fit_id,
        "eval_pass_id": eval_id,
        "gap_days": gap,
        "seed": seed,
        "fit_status": "ok",
        "fit_reason": "",
        "baseline_rms_deg": baseline,
        "updated_rms_deg": updated,
        "paired_change_deg": updated - baseline,
    }
