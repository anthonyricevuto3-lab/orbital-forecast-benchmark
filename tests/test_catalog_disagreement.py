"""Historical catalog replay, pairing, and the primary dashboard."""

import json
from pathlib import Path

import numpy as np
import pytest

from app.models.catalog_disagreement import (
    CatalogMismatchError,
    ElementRecord,
    EpochOrderError,
    assign_bin,
    compare_records,
    load_fixture,
    pair_consecutive,
    ric_components,
    summarize_bins,
)
from app.models.experimental_decay import legacy_decay_targets
from app.models.propagation import PropagationError
from app.services.catalog_replay import FIXTURE_PATH, RESULTS_PATH

FIXTURE = Path("benchmarks/cosmos2251_deb_elements.jsonl")
RESULTS = Path("benchmarks/catalog_disagreement_results.json")


def _record(catalog_id, epoch, capture, line1, line2, name="COSMOS 2251 DEB"):
    return ElementRecord(
        catalog_id=catalog_id,
        name=name,
        line1=line1,
        line2=line2,
        epoch=epoch,
        epoch_utc=epoch.isoformat().replace("+00:00", "Z"),
        capture_timestamp=capture,
    )


@pytest.fixture(scope="module")
def cohort():
    provenance, records = load_fixture(FIXTURE)
    pairs, notes = pair_consecutive(records)
    return provenance, records, pairs, notes


def test_legacy_generator_is_entirely_on_the_floor():
    _features, targets, diagnosis = legacy_decay_targets()
    assert diagnosis["count"] == 5000
    assert diagnosis["unique_rounded_values"] == 1
    assert diagnosis["fraction_at_floor"] == 1.0
    assert diagnosis["usable"] is False
    assert targets.min() == pytest.approx(0.001)
    assert targets.max() == pytest.approx(0.001)
    assert diagnosis["raw_rate_maximum_km_per_day"] < 0.001


def test_ric_component_signs_and_norm():
    # r along +x, v along +y => radial +x, cross +z, along +y.
    components = ric_components([7000.0, 0.0, 0.0], [0.0, 7.5, 0.0], [1.5, -2.0, 3.0])
    assert components == pytest.approx([1.5, -2.0, 3.0])
    assert np.linalg.norm(components) == pytest.approx(np.linalg.norm([1.5, -2.0, 3.0]))


def test_catalog_mismatch_and_reversed_epochs_are_rejected(cohort):
    _provenance, records, _pairs, _notes = cohort
    first = next(item for item in records if item.catalog_id == 33757)
    other = next(item for item in records if item.catalog_id == 33758)
    with pytest.raises(CatalogMismatchError):
        compare_records(first, other)
    later = next(
        item for item in records
        if item.catalog_id == 33757 and item.epoch > first.epoch
    )
    with pytest.raises(EpochOrderError):
        compare_records(later, first)


def test_propagation_failure_is_not_a_zero_disagreement(monkeypatch, cohort):
    _provenance, records, pairs, _notes = cohort
    earlier, later = pairs[0]

    def fail(*_args, **_kwargs):
        return 1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    monkeypatch.setattr("app.models.propagation._call_sgp4", fail)
    with pytest.raises(PropagationError):
        compare_records(earlier, later)


def test_pairing_is_consecutive_same_catalog_and_deduped(cohort):
    provenance, records, pairs, notes = cohort
    assert provenance["catalog_count"] == 347
    assert len({item.catalog_id for item in records}) == 347
    assert notes == []
    assert len(pairs) == 347 * 10
    seen = set()
    by_catalog = {}
    for earlier, later in pairs:
        assert earlier.catalog_id == later.catalog_id
        assert earlier.epoch < later.epoch
        key = (earlier.catalog_id, earlier.epoch_utc, later.epoch_utc)
        assert key not in seen
        seen.add(key)
        by_catalog.setdefault(earlier.catalog_id, []).append((earlier.epoch, later.epoch))
    for epochs in by_catalog.values():
        flat = [epochs[0][0]] + [item[1] for item in epochs]
        assert flat == sorted(flat)
        for left, right in zip(flat, flat[1:]):
            assert all(not (left < other < right) for other in flat)


def test_component_norm_matches_separation_on_the_headline_pair(cohort):
    _provenance, _records, pairs, _notes = cohort
    earlier, later = next(pair for pair in pairs if pair[0].catalog_id == 33757)
    result = compare_records(earlier, later)
    assert result["claim"] == "disagreement with a later catalog estimate"
    assert result["component_norm_km"] == pytest.approx(result["position_disagreement_km"], rel=1e-12)
    stored = json.loads(RESULTS.read_text(encoding="utf-8"))["headline"]
    assert result["position_disagreement_km"] == pytest.approx(stored["position_disagreement_km"], abs=1e-6)
    assert result["radial_km"] == pytest.approx(stored["radial_km"], abs=1e-6)
    assert result["along_track_km"] == pytest.approx(stored["along_track_km"], abs=1e-6)
    assert result["cross_track_km"] == pytest.approx(stored["cross_track_km"], abs=1e-6)
    assert result["forecast_epoch_utc"] == stored["forecast_epoch_utc"]
    assert result["comparison_epoch_utc"] == stored["comparison_epoch_utc"]


def test_empty_bins_stay_empty_and_counts_match_ages(cohort):
    _provenance, _records, pairs, _notes = cohort
    stored = json.loads(RESULTS.read_text(encoding="utf-8"))
    failed = {(row["catalog_id"], row["forecast_epoch_utc"]) for row in stored["failures"]}
    ages = [
        assign_bin((later.epoch - earlier.epoch).total_seconds() / 86400.0)
        for earlier, later in pairs
        if (earlier.catalog_id, earlier.epoch_utc) not in failed
    ]
    assert stored["fixture_sha256"]
    assert stored["failure_count"] == len(stored["failures"])
    assert sum(row["pair_count"] for row in stored["bins"]) + stored["failure_count"] == len(pairs)
    assert Path(RESULTS_PATH).is_file()
    assert any(row["catalog_id"] == 34730 and "error code 6" in row["error"] for row in stored["failures"])
    for row in stored["bins"]:
        assert ages.count(row["label"]) == row["pair_count"]
        if row["pair_count"] == 0:
            assert row["object_count"] == 0
            assert row["median_disagreement_km"] is None
            assert row["p90_disagreement_km"] is None
        else:
            assert row["median_disagreement_km"] is not None
            assert row["p90_disagreement_km"] >= row["median_disagreement_km"]
    labels = [row["label"] for row in stored["bins"]]
    assert "[14, 30)" in labels
    assert "[90, 180)" in labels
    assert ages.count("[14, 30)") == 0
    assert ages.count("[90, 180)") == 0
    # summarize_bins on a hand-built empty comparison list still emits every bin.
    empty = summarize_bins([])
    assert len(empty) == len(stored["bins"])
    assert all(row["pair_count"] == 0 for row in empty)


def test_primary_dashboard_reveal_matches_the_fixture():
    from app import create_app

    app = create_app("testing")
    client = app.test_client()
    page = client.get("/")
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert "Reveal later estimate" in html
    assert "disagreement with a later catalog estimate" in html.lower() or "Disagreement with a later catalog estimate" in html
    assert 'id="objectSelect"' in html
    assert 'id="forecastSelect"' in html
    assert 'id="agePlot"' in html
    stored = json.loads(RESULTS.read_text(encoding="utf-8"))
    headline = stored["headline"]
    assert str(headline["catalog_id"]) in html
    revealed = client.get(
        "/api/catalog-replay/reveal",
        query_string={
            "catalog_id": headline["catalog_id"],
            "forecast_epoch": headline["forecast_epoch_utc"],
        },
    )
    assert revealed.status_code == 200
    body = revealed.get_json()["data"]
    assert body["position_disagreement_km"] == pytest.approx(headline["position_disagreement_km"], abs=1e-6)
    assert body["forecast_age_days"] == pytest.approx(headline["forecast_age_days"], abs=1e-9)
    assert "absolute position accuracy" in body["claim"] or body["not_absolute_position_accuracy"] is True
    mismatch = client.get("/api/catalog-replay/reveal", query_string={"catalog_id": 1, "forecast_epoch": headline["forecast_epoch_utc"]})
    assert mismatch.status_code == 404
    missing = client.get("/api/catalog-replay/reveal", query_string={"catalog_id": headline["catalog_id"]})
    assert missing.status_code == 400


def test_fixture_file_is_the_one_the_service_loads():
    assert FIXTURE_PATH.name == "cosmos2251_deb_elements.jsonl"
    assert FIXTURE.is_file()
