"""SGP4 propagation helpers.

Reference frame: TEME.
Gravity model: WGS-72 (the model used to generate standard GP/TLE elements).
Time: caller supplies UTC. It is converted to a Julian date. The small
UT1-UTC difference is not applied.
Position units: kilometers. Velocity units: kilometers per second.
Geocentric altitude is ``|r| - 6378.135 km`` (WGS-72 equatorial radius).
That is not a geodetic altitude.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import List, Sequence, Tuple

import numpy as np
from sgp4.api import Satrec, WGS72, jday

WGS72_EQUATORIAL_RADIUS_KM = 6378.135
FRAME = "TEME"
GRAVITY_MODEL = "WGS72"
TIME_CONVENTION = "UTC converted to Julian date; UT1-UTC neglected"
POSITION_UNITS = "km"
VELOCITY_UNITS = "km/s"


class PropagationError(RuntimeError):
    """SGP4 could not produce a state at the requested time."""


def ensure_utc(moment: datetime) -> datetime:
    """Return an aware UTC datetime. Naive values are treated as UTC."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _call_sgp4(satellite: Satrec, whole: float, fraction: float):
    """Isolated so tests can simulate a non-zero SGP4 error code."""
    return satellite.sgp4(whole, fraction)


def satellite_from_tle(line1: str, line2: str) -> Satrec:
    """Build an SGP4 satellite on the WGS-72 constants."""
    try:
        satellite = Satrec.twoline2rv(line1, line2, WGS72)
    except Exception as exc:  # sgp4 raises ValueError for bad lines
        raise PropagationError(f"SGP4 rejected the TLE: {exc}") from exc
    return satellite


def propagate(satellite: Satrec, moment: datetime) -> Tuple[np.ndarray, np.ndarray]:
    """Propagate to ``moment`` and return TEME position and velocity.

    A non-zero SGP4 error code raises ``PropagationError``. It is never
    converted into a low-risk or zero-distance result.
    """
    moment = ensure_utc(moment)
    whole, fraction = jday(
        moment.year,
        moment.month,
        moment.day,
        moment.hour,
        moment.minute,
        moment.second + moment.microsecond / 1e6,
    )
    error, position, velocity = _call_sgp4(satellite, whole, fraction)
    if error != 0:
        raise PropagationError(f"SGP4 error code {error} at {moment.isoformat()}")
    position_km = np.asarray(position, dtype=float)
    velocity_km_s = np.asarray(velocity, dtype=float)
    if not np.all(np.isfinite(position_km)) or not np.all(np.isfinite(velocity_km_s)):
        raise PropagationError("SGP4 returned a non-finite state")
    return position_km, velocity_km_s


def geocentric_altitude_km(position_km: Sequence[float]) -> float:
    """Approximate altitude from geocentric radius and the WGS-72 equator."""
    radius = float(np.linalg.norm(np.asarray(position_km, dtype=float)))
    return radius - WGS72_EQUATORIAL_RADIUS_KM


def sample_times(
    start: datetime,
    horizon: timedelta,
    interval: timedelta,
) -> List[datetime]:
    """Inclusive UTC sample times from start through start+horizon."""
    start = ensure_utc(start)
    if horizon.total_seconds() < 0:
        raise ValueError("horizon must be non-negative")
    if interval.total_seconds() <= 0:
        raise ValueError("interval must be positive")
    times = []
    moment = start
    end = start + horizon
    while moment <= end + timedelta(microseconds=1):
        times.append(moment)
        moment = moment + interval
        if len(times) > 100000:
            raise ValueError("sample count exceeded the safety cap")
    if times[-1] != end and (end - times[-1]).total_seconds() > 1e-6:
        times.append(end)
    return times
