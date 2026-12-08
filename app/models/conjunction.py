"""Satellite-to-debris close-approach screening.

This is a geometric screening aid. A miss distance below the caller's
threshold is a screening priority, not a collision probability. No
covariance or object size is invented.

Coarse samples can miss an encounter that peaks between timestamps.
Refinement only tightens minima that the coarse grid already detected,
including interval endpoints. It does not prove that every close approach
was found.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .propagation import ensure_utc

StateFn = Callable[[datetime], Tuple[np.ndarray, np.ndarray]]


@dataclass
class Encounter:
    """One screened close approach."""

    protected_catalog: int
    debris_catalog: int
    protected_name: str
    debris_name: str
    time_utc: str
    miss_distance_km: float
    relative_velocity_km_s: float
    protected_epoch_utc: Optional[str]
    debris_epoch_utc: Optional[str]
    protected_data_age_days: Optional[float]
    debris_data_age_days: Optional[float]
    status: str = "screened"
    refinement: str = "coarse"

    def as_dict(self) -> Dict:
        return {
            "protected_catalog": self.protected_catalog,
            "debris_catalog": self.debris_catalog,
            "protected_name": self.protected_name,
            "debris_name": self.debris_name,
            "closest_approach_utc": self.time_utc,
            "miss_distance_km": round(self.miss_distance_km, 6),
            "relative_velocity_km_s": round(self.relative_velocity_km_s, 6),
            "protected_epoch_utc": self.protected_epoch_utc,
            "debris_epoch_utc": self.debris_epoch_utc,
            "protected_data_age_days": self.protected_data_age_days,
            "debris_data_age_days": self.debris_data_age_days,
            "status": self.status,
            "refinement": self.refinement,
            "terminology": "close-approach screening priority",
        }


@dataclass
class ObjectScreenResult:
    """Per-debris processing status."""

    catalog: int
    name: str
    status: str
    detail: str = ""
    encounters: List[Encounter] = field(default_factory=list)


def _metrics(protected_state, debris_state) -> Tuple[float, float]:
    pr, pv = protected_state
    dr, dv = debris_state
    miss = float(np.linalg.norm(dr - pr))
    relative = float(np.linalg.norm(dv - pv))
    return miss, relative


def _local_minima(distances: Sequence[float], threshold_km: float) -> List[int]:
    """Indices of coarse minima at or below the screening distance.

    Endpoints qualify when they are below the threshold and are not higher
    than the neighboring sample. Interior points must be less than or equal
    to both neighbors.
    """
    found = []
    count = len(distances)
    if count == 0:
        return found
    if count == 1:
        return [0] if distances[0] <= threshold_km else []
    if distances[0] <= threshold_km and distances[0] <= distances[1]:
        found.append(0)
    for index in range(1, count - 1):
        if (
            distances[index] <= threshold_km
            and distances[index] <= distances[index - 1]
            and distances[index] <= distances[index + 1]
        ):
            found.append(index)
    if distances[-1] <= threshold_km and distances[-1] <= distances[-2]:
        found.append(count - 1)
    return found


def _refine(
    times: Sequence[datetime],
    index: int,
    protected: StateFn,
    debris: StateFn,
    steps: int = 16,
) -> Tuple[datetime, float, float]:
    """Densely resample the coarse bracket around one detected minimum."""
    left = times[index - 1] if index > 0 else times[index]
    right = times[index + 1] if index + 1 < len(times) else times[index]
    if left == right:
        miss, speed = _metrics(protected(left), debris(left))
        return left, miss, speed
    best_time = times[index]
    best_miss, best_speed = _metrics(protected(best_time), debris(best_time))
    span = (right - left).total_seconds()
    for step in range(steps + 1):
        moment = left + timedelta(seconds=span * step / steps)
        miss, speed = _metrics(protected(moment), debris(moment))
        if miss < best_miss:
            best_time = moment
            best_miss = miss
            best_speed = speed
    return best_time, best_miss, best_speed


def screen_pair(
    protected_state: StateFn,
    debris_state: StateFn,
    times: Sequence[datetime],
    screening_distance_km: float,
    identity: Dict,
    refine: bool = True,
) -> List[Encounter]:
    """Screen one pair. Propagation errors must be raised by the state functions."""
    distances = []
    for moment in times:
        miss, _speed = _metrics(protected_state(moment), debris_state(moment))
        distances.append(miss)
    encounters = []
    for index in _local_minima(distances, screening_distance_km):
        if refine:
            moment, miss, speed = _refine(times, index, protected_state, debris_state)
            how = "local_refinement"
        else:
            moment = times[index]
            miss, speed = _metrics(protected_state(moment), debris_state(moment))
            how = "coarse"
        if miss > screening_distance_km:
            continue
        encounters.append(
            Encounter(
                protected_catalog=identity["protected_catalog"],
                debris_catalog=identity["debris_catalog"],
                protected_name=identity["protected_name"],
                debris_name=identity["debris_name"],
                time_utc=ensure_utc(moment).isoformat().replace("+00:00", "Z"),
                miss_distance_km=miss,
                relative_velocity_km_s=speed,
                protected_epoch_utc=identity.get("protected_epoch_utc"),
                debris_epoch_utc=identity.get("debris_epoch_utc"),
                protected_data_age_days=identity.get("protected_data_age_days"),
                debris_data_age_days=identity.get("debris_data_age_days"),
                refinement=how,
            )
        )
    return encounters


def rank_encounters(encounters: Sequence[Encounter]) -> List[Encounter]:
    """Stable order: smaller miss, then catalog, then time."""
    return sorted(
        encounters,
        key=lambda item: (
            round(item.miss_distance_km, 6),
            item.debris_catalog,
            item.time_utc,
        ),
    )


SAMPLING_LIMITATION = (
    "Coarse sampling does not guarantee detection of every close approach. "
    "An encounter shorter than the sample interval can fall between timestamps. "
    "Local refinement only tightens minima that the coarse grid already shows, "
    "including interval endpoints."
)
