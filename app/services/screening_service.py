"""Close-approach screening over parsed elements or a saved snapshot."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, List, Sequence

from ..models.conjunction import (
    SAMPLING_LIMITATION,
    rank_encounters,
    screen_pair,
)
from ..models.propagation import (
    FRAME,
    GRAVITY_MODEL,
    POSITION_UNITS,
    TIME_CONVENTION,
    VELOCITY_UNITS,
    PropagationError,
    propagate,
    sample_times,
    satellite_from_tle,
)

MAX_OBJECTS = 200
MAX_HORIZON = timedelta(days=7)
MIN_INTERVAL = timedelta(seconds=30)
MAX_SAMPLES = 20000


class ScreeningInputError(ValueError):
    """The screening request is incomplete or too large."""


def _state_function(line1: str, line2: str):
    satellite = satellite_from_tle(line1, line2)

    def state(moment):
        return propagate(satellite, moment)

    return state


def screen_catalog(
    protected: Dict,
    debris: Sequence[Dict],
    start: datetime,
    horizon: timedelta,
    interval: timedelta,
    screening_distance_km: float,
) -> Dict:
    """Screen one protected object against a debris list.

    Duplicate catalog numbers and the protected object itself are skipped.
    A propagation failure is counted and does not become a low miss distance.
    """
    if horizon <= timedelta(0) or horizon > MAX_HORIZON:
        raise ScreeningInputError("horizon must be between 0 and 7 days")
    if interval < MIN_INTERVAL:
        raise ScreeningInputError("sample interval must be at least 30 seconds")
    if screening_distance_km <= 0 or screening_distance_km > 5000:
        raise ScreeningInputError("screening distance must be in (0, 5000] km")
    times = sample_times(start, horizon, interval)
    if len(times) > MAX_SAMPLES:
        raise ScreeningInputError(
            f"requested {len(times)} samples; the cap is {MAX_SAMPLES}"
        )
    if len(debris) > MAX_OBJECTS:
        raise ScreeningInputError(f"debris catalog exceeds {MAX_OBJECTS} objects")

    protected_state = _state_function(
        protected["raw_lines"]["line1"], protected["raw_lines"]["line2"]
    )
    seen = set()
    counts = {"success": 0, "failure": 0, "skipped": 0, "stale": 0}
    objects: List[Dict] = []
    encounters = []
    protected_id = protected["satellite_info"]["catalog_number"]

    for item in debris:
        catalog = item["satellite_info"]["catalog_number"]
        name = item["satellite_info"]["name"]
        if item.get("epoch", {}).get("stale"):
            counts["stale"] += 1
        if catalog == protected_id:
            counts["skipped"] += 1
            objects.append({"catalog": catalog, "name": name, "status": "skipped_self"})
            continue
        if catalog in seen:
            counts["skipped"] += 1
            objects.append({"catalog": catalog, "name": name, "status": "skipped_duplicate"})
            continue
        seen.add(catalog)
        try:
            debris_state = _state_function(item["raw_lines"]["line1"], item["raw_lines"]["line2"])
            found = screen_pair(
                protected_state,
                debris_state,
                times,
                screening_distance_km,
                {
                    "protected_catalog": protected_id,
                    "debris_catalog": catalog,
                    "protected_name": protected["satellite_info"]["name"],
                    "debris_name": name,
                    "protected_epoch_utc": protected["epoch"]["utc"],
                    "debris_epoch_utc": item["epoch"]["utc"],
                    "protected_data_age_days": protected["epoch"]["age_days"],
                    "debris_data_age_days": item["epoch"]["age_days"],
                },
            )
        except PropagationError as exc:
            counts["failure"] += 1
            objects.append(
                {"catalog": catalog, "name": name, "status": "propagation_failed", "detail": str(exc)}
            )
            continue
        counts["success"] += 1
        objects.append(
            {
                "catalog": catalog,
                "name": name,
                "status": "propagated",
                "encounter_count": len(found),
            }
        )
        encounters.extend(found)

    ranked = rank_encounters(encounters)
    return {
        "terminology": "close-approach screening",
        "reference_frame": FRAME,
        "gravity_model": GRAVITY_MODEL,
        "time_convention": TIME_CONVENTION,
        "position_units": POSITION_UNITS,
        "velocity_units": VELOCITY_UNITS,
        "settings": {
            "start_utc": times[0].isoformat().replace("+00:00", "Z"),
            "horizon_seconds": horizon.total_seconds(),
            "sample_interval_seconds": interval.total_seconds(),
            "sample_count": len(times),
            "screening_distance_km": screening_distance_km,
        },
        "counts": counts,
        "objects": objects,
        "encounters": [item.as_dict() for item in ranked],
        "limitations": [SAMPLING_LIMITATION],
        "not_a_collision_probability": True,
    }
