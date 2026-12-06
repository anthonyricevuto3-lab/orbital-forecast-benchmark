"""Authoritative analysis is SGP4 state plus explicitly heuristic scores.

No model is trained during startup or during an ordinary request.
A failed propagation is an error, not a low score.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from ..models.propagation import (
    PropagationError,
    geocentric_altitude_km,
    propagate,
    satellite_from_tle,
)
from ..models.tle_parser import SourceOutage, TLEParser
from .screening_service import screen_catalog
from .snapshots import build_snapshot, load_snapshot

logger = logging.getLogger(__name__)

REENTRY_DISABLED = {
    "status": "not_estimated",
    "predicted_date": None,
    "days_from_now": None,
    "uncertainty_days": None,
    "reason": (
        "Precise reentry time is not estimated. Dividing altitude by a "
        "constant decay rate is not a defensible reentry model."
    ),
}


class SpaceDebrisService:
    """Flask-facing service. One parser and no hidden model training."""

    def __init__(self, config):
        self.config = config
        self.tle_parser = TLEParser(config)
        self.risk_threshold_high = 0.7
        self.risk_threshold_medium = 0.4
        self.predictor = _DisabledModelInfo()

    def process_single_satellite(
        self,
        tle_data: str,
        forecast_days: int = 30,
        reference_time: Optional[datetime] = None,
    ) -> Dict:
        parsed = self.tle_parser.parse_tle_string(tle_data)
        if not parsed["ok"]:
            return {
                "status": "invalid_input",
                "error": "; ".join(parsed["errors"]),
                "errors": parsed["errors"],
            }
        reference = reference_time or datetime.now(timezone.utc)
        if reference.tzinfo is None:
            reference = reference.replace(tzinfo=timezone.utc)
        horizon = reference + timedelta(days=int(forecast_days))
        try:
            satellite = satellite_from_tle(
                parsed["raw_lines"]["line1"], parsed["raw_lines"]["line2"]
            )
            position_now, _velocity_now = propagate(satellite, reference)
            position_end, _velocity_end = propagate(satellite, horizon)
        except PropagationError as exc:
            return {
                "status": "propagation_failed",
                "error": str(exc),
                "satellite_info": parsed["satellite_info"],
                "risk_assessment": None,
                "reentry_prediction": REENTRY_DISABLED,
            }
        altitude_now = geocentric_altitude_km(position_now)
        altitude_end = geocentric_altitude_km(position_end)
        heuristic = _altitude_heuristic(min(altitude_now, altitude_end))
        return {
            "status": "ok",
            "analysis_kind": "sgp4_state_plus_heuristic_score",
            "satellite_info": parsed["satellite_info"],
            "orbital_parameters": {
                "geocentric_altitude_km_at_reference": round(altitude_now, 3),
                "geocentric_altitude_km_at_horizon": round(altitude_end, 3),
                "current_altitude_km": round(altitude_now, 3),
                "inclination_deg": parsed["orbital_elements"]["inclination_deg"],
                "eccentricity": parsed["orbital_elements"]["eccentricity"],
            },
            "forecast": {
                "forecast_days": int(forecast_days),
                "reference_time_utc": reference.isoformat().replace("+00:00", "Z"),
                "horizon_time_utc": horizon.isoformat().replace("+00:00", "Z"),
            },
            "reentry_prediction": REENTRY_DISABLED,
            "risk_assessment": {
                "score_type": "heuristic",
                "not_a_calibrated_probability": True,
                "not_a_confidence_interval": True,
                "overall_reentry_risk": None,
                "heuristic_concern": heuristic,
                "peak_spatial_risk": None,
                "uncertainty_bounds": None,
                "meaning": (
                    "Heuristic concern from the lower geocentric altitude in "
                    "the requested window. It is not a reentry probability."
                ),
            },
            "data_quality": {
                "tle_age_days": parsed["epoch"]["age_days"],
                "stale": parsed["epoch"]["stale"],
                "age_warning": self.tle_parser.get_tle_age_warning(parsed),
                "epoch_utc": parsed["epoch"]["utc"],
            },
            "metadata": {
                "experimental_ml": "disabled",
                "reference_frame": "TEME",
                "gravity_model": "WGS72",
            },
        }

    def process_multiple_satellites(self, satellite_identifiers: List, forecast_days: int = 30) -> Dict:
        results = []
        errors = []
        for index, identifier in enumerate(satellite_identifiers):
            try:
                if isinstance(identifier, str) and len(identifier.splitlines()) >= 3:
                    result = self.process_single_satellite(identifier, forecast_days)
                elif isinstance(identifier, int):
                    objects = self.tle_parser.fetch_tle_data(identifier)
                    if not objects:
                        result = {"status": "invalid_input", "error": "no element set returned"}
                    else:
                        item = objects[0]
                        text = _as_text(item)
                        result = self.process_single_satellite(text, forecast_days)
                else:
                    result = self._process_group(str(identifier), forecast_days)
            except SourceOutage as exc:
                result = {"status": "source_outage", "error": str(exc)}
            except Exception as exc:
                logger.exception("analysis failed")
                result = {"status": "analysis_failed", "error": str(exc)}
            if result.get("status") == "group":
                results.extend(result["individual_results"])
                errors.extend(result["processing_errors"])
            elif result.get("status") == "ok":
                results.append(result)
            else:
                errors.append({"satellite_index": index, "error": result.get("error"), "status": result.get("status")})
        results.sort(key=lambda item: item["risk_assessment"]["heuristic_concern"], reverse=True)
        return {
            "summary": _summarize(results),
            "individual_results": results,
            "processing_errors": errors,
            "metadata": {
                "successful_analyses": len(results),
                "failed_analyses": len(errors),
                "skipped": 0,
                "stale": sum(1 for item in results if item["data_quality"]["stale"]),
            },
        }

    def screen(
        self,
        protected_tle: str,
        debris_text: str,
        start: datetime,
        horizon: timedelta,
        interval: timedelta,
        screening_distance_km: float,
    ) -> Dict:
        protected = self.tle_parser.parse_tle_string(protected_tle)
        if not protected["ok"]:
            raise ValueError("; ".join(protected["errors"]))
        catalog = self.tle_parser.parse_catalog_text(debris_text)
        screened = screen_catalog(
            protected,
            catalog["objects"],
            start,
            horizon,
            interval,
            screening_distance_km,
        )
        screened["catalog_failures"] = [
            {"name": item["satellite_info"]["name"], "errors": item["errors"]}
            for item in catalog["failures"]
        ]
        screened["counts"]["failure"] += len(catalog["failures"])
        return screened

    def snapshot_from_text(self, text: str, source: str) -> Dict:
        return build_snapshot(text, source, self.tle_parser)

    def screen_snapshot(self, snapshot: Dict, protected_name_contains: str, **kwargs) -> Dict:
        loaded = snapshot
        protected = None
        debris = []
        needle = protected_name_contains.lower()
        for item in self.tle_parser.parse_catalog_text(loaded["tle_text"])["objects"]:
            name = item["satellite_info"]["name"].lower()
            if protected is None and name == needle:
                protected = item
            else:
                debris.append(item)
        if protected is None:
            raise ValueError("protected object was not in the snapshot")
        text = _as_text(protected)
        debris_text = "".join(_as_text(item) for item in debris)
        result = self.screen(text, debris_text, **kwargs)
        result["snapshot_sha256"] = loaded["sha256"]
        return result

    def get_high_risk_satellites(self, satellite_data: List[Dict]) -> List[Dict]:
        selected = []
        for item in satellite_data:
            score = (item.get("risk_assessment") or {}).get("heuristic_concern")
            if score is None:
                continue
            if score >= self.risk_threshold_medium:
                selected.append(item)
        selected.sort(key=lambda item: item["risk_assessment"]["heuristic_concern"], reverse=True)
        return selected

    def generate_risk_report(self, processed_data: Dict) -> Dict:
        results = processed_data.get("individual_results") or []
        return {
            "executive_summary": _summarize(results),
            "note": "Scores are heuristic altitude concerns, not reentry probabilities.",
            "reentry_estimates": "disabled",
            "critical_satellites": self.get_high_risk_satellites(results),
        }

    def _process_group(self, group_name: str, forecast_days: int) -> Dict:
        objects = self.tle_parser.fetch_tle_data(group_name)
        individual = []
        errors = []
        for item in objects:
            result = self.process_single_satellite(_as_text(item), forecast_days)
            if result.get("status") == "ok":
                individual.append(result)
            else:
                errors.append(result)
        return {
            "status": "group",
            "individual_results": individual,
            "processing_errors": errors,
        }


class DataValidationService:
    """Request-shape checks used by the Flask routes."""

    @staticmethod
    def validate_tle_input(data: Any) -> Tuple[bool, Optional[str]]:
        if isinstance(data, str):
            if len([line for line in data.splitlines() if line.strip()]) < 3:
                return False, "TLE must contain a name and two data lines"
            return True, None
        if isinstance(data, int):
            if data <= 0:
                return False, "Catalog number must be positive"
            return True, None
        if isinstance(data, list):
            for index, item in enumerate(data):
                valid, message = DataValidationService.validate_tle_input(item)
                if not valid:
                    return False, f"index {index}: {message}"
            return True, None
        return False, "expected a TLE string, catalog number, or list"

    @staticmethod
    def validate_forecast_days(days: Any) -> Tuple[bool, Optional[str]]:
        try:
            value = int(days)
        except (TypeError, ValueError):
            return False, "Forecast days must be an integer"
        if value < 1 or value > 365:
            return False, "Forecast days must be from 1 through 365"
        return True, None


class _DisabledModelInfo:
    is_trained = False

    @staticmethod
    def get_model_info():
        return {
            "experimental_decay_model": "disabled",
            "authoritative": False,
            "reason": (
                "No independently evaluated decay dataset is shipped. "
                "The legacy 5000-sample generator places every target on the "
                "0.001 km/day floor, and diagnose_targets rejects that constant."
            ),
        }


def _altitude_heuristic(altitude_km: float) -> float:
    if altitude_km < 200:
        return 0.9
    if altitude_km < 400:
        return 0.6
    if altitude_km < 800:
        return 0.3
    return 0.1


def _summarize(results: List[Dict]) -> Dict:
    scores = [item["risk_assessment"]["heuristic_concern"] for item in results]
    return {
        "total_satellites": len(results),
        "high_heuristic_count": sum(1 for score in scores if score >= 0.7),
        "score_type": "heuristic",
        "reentries_within_30_days": None,
        "note": "Imminent reentry counts are not computed.",
    }


def _as_text(item: Dict) -> str:
    return (
        f"{item['satellite_info']['name']}\n"
        f"{item['raw_lines']['line1']}\n"
        f"{item['raw_lines']['line2']}\n"
    )


def load_saved_snapshot(path):
    return load_snapshot(path)
