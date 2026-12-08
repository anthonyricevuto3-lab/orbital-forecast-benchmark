"""Flask API and dashboard compatibility."""

import json
from datetime import datetime, timezone

import pytest

from app import create_app
from app.services.analysis import DataValidationService


@pytest.fixture
def client():
    app = create_app("testing")
    app.config["TESTING"] = True
    return app.test_client()


NEAR = """VANGUARD 1
1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753
2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667
"""


def test_health_dashboard_and_single_analysis(client):
    assert client.get("/").status_code == 200
    page = client.get("/").get_data(as_text=True)
    assert "Reveal later estimate" in page
    assert "Disagreement with a later catalog estimate" in page
    lowered = page.lower()
    assert "collision probability" not in lowered or "not a collision probability" in lowered
    health = client.get("/api/health").get_json()
    assert health["success"] is True
    assert health["data"]["services"]["experimental_ml_enabled"] is False
    result = client.post("/api/analyze/single", json={"tle_data": NEAR, "forecast_days": 2}).get_json()
    assert result["success"] is True
    assert result["data"]["risk_assessment"]["score_type"] == "heuristic"
    assert result["data"]["reentry_prediction"]["predicted_date"] is None


def test_dashboard_embeds_committed_33757_measurements(client):
    page = client.get("/").get_data(as_text=True)
    assert "function showEmbeddedMeasurement()" in page
    assert "function clearResult()" in page
    start = page.index('id="replay-data"')
    start = page.index(">", start) + 1
    payload = json.loads(page[start:page.index("</script>", start)])
    obj = next(item for item in payload["objects"] if item["catalog_id"] == 33757)
    long_forecast = next(
        row for row in obj["forecasts"]
        if row["forecast_epoch_utc"] == "2009-04-19T21:23:22.303968Z"
    )
    short_forecast = next(
        row for row in obj["forecasts"]
        if row["forecast_epoch_utc"] == "2010-01-27T18:30:23.709600Z"
    )
    points = [point for point in payload["points"] if point["catalog_id"] == 33757]
    long_point = next(
        point for point in points
        if point["forecast_age_days"] == long_forecast["forecast_age_days"]
    )
    short_point = next(
        point for point in points
        if point["forecast_age_days"] == short_forecast["forecast_age_days"]
    )
    assert round(long_forecast["forecast_age_days"], 4) == 198.9525
    assert round(long_point["position_disagreement_km"], 3) == 45.418
    assert round(short_forecast["forecast_age_days"], 4) == 0.8386
    assert round(short_point["position_disagreement_km"], 3) == 0.075
    empty = [row["label"] for row in payload["bins"] if row["pair_count"] == 0]
    assert empty == ["[14, 30)", "[90, 180)"]


def test_screening_validation_and_demo(client):
    rejected = client.post("/api/screen/conjunction", json={"protected_tle": NEAR, "debris_tles": NEAR, "start_utc": "2000-06-27T18:50:19Z", "horizon_seconds": 99999999, "sample_interval_seconds": 60, "screening_distance_km": 10})
    assert rejected.status_code == 400
    demo = client.get("/api/demo/screening")
    assert demo.status_code == 200
    body = demo.get_json()["data"]
    assert body["reference_frame"] == "TEME"
    assert body["gravity_model"] == "WGS72"
    assert "encounters" in body


def test_snapshot_endpoint_and_catalog_outage(client, monkeypatch):
    created = client.post("/api/snapshots", json={"tle_text": NEAR, "source": "test"}).get_json()
    assert created["data"]["sha256"]
    def boom(*_args, **_kwargs):
        raise __import__("requests").RequestException("offline")
    monkeypatch.setattr("app.models.tle_parser.requests.get", boom)
    response = client.post("/api/analyze/catalog", json={"catalog_numbers": [25544], "forecast_days": 1})
    assert response.status_code == 503


def test_input_validation_helpers():
    assert DataValidationService.validate_tle_input("only one line")[0] is False
    assert DataValidationService.validate_forecast_days(0)[0] is False
    assert DataValidationService.validate_forecast_days(10)[0] is True
