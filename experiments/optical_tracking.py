"""Simulated optical angles from Long Beach Airport.

Every azimuth and elevation in this experiment is simulated. None of them
is a telescope measurement, and none of the results belong to the catalog
disagreement benchmark. The Flask application does not import this module.

Station
    Long Beach Airport (Daugherty Field), FAA identifier LGB / KLGB.
    Airport reference point from AirNav's reprint of FAA data effective
    26 November 2026: 33-49-04.5470N, 118-09-06.8060W.
    Horizontal position method is FAA estimated. Elevation is 60.4 ft,
    surveyed, converted here with 0.3048 m/ft.

Time
    UTC. UT1-UTC is not applied.

Frames
    Satellite motion is SGP4 TEME with WGS-72 constants, kilometers.
    The station is converted from WGS-84 geodetic coordinates to ECEF.
    TEME is rotated to ECEF by Greenwich mean sidereal time
    (IAU 1982 polynomial). Polar motion and the equation of the equinoxes
    are neglected.
    Azimuth is degrees clockwise from north. Elevation is degrees above
    the local horizon.

Visibility
    Truth elevation is at least 10 degrees, the Sun's elevation at the
    station is below -6 degrees, and the satellite is outside a
    cylindrical Earth shadow of radius 6378.135 km. The Sun direction is
    a low-precision Meeus vector treated as parallel to TEME.

Noise
    Independent normal deviates with standard deviation 0.05 degrees are
    added to azimuth and elevation. The generator seed is 33757.
    Azimuth is wrapped into [0, 360) after the noise is added.

Initial orbit
    The same archived element set used as the truth trajectory is copied
    and then inclination is increased by 0.08 degrees and mean anomaly by
    0.25 degrees. The estimator and the no-update baseline both start
    from that imperfect copy. The truth element set is not a fit parameter.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sgp4.api import jday

from app.models.catalog_disagreement import load_fixture
from app.models.propagation import propagate, satellite_from_tle
from app.models.tle_fields import with_checksum
from app.services.catalog_replay import FIXTURE_PATH

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "experiments" / "optical_tracking_results.json"
PLOT_PATH = ROOT / "experiments" / "optical_residuals.png"

STATION_NAME = "Long Beach Airport (Daugherty Field), LGB"
STATION_SOURCE = (
    "AirNav KLGB reprint of FAA data effective 26 November 2026: "
    "33-49-04.5470N 118-09-06.8060W, elevation 60.4 ft surveyed, "
    "horizontal position estimated"
)
LATITUDE_DEG = 33.0 + 49.0 / 60.0 + 4.547 / 3600.0
LONGITUDE_DEG = -(118.0 + 9.0 / 60.0 + 6.806 / 3600.0)
HEIGHT_KM = 60.4 * 0.3048 / 1000.0
WGS84_A_KM = 6378.137
WGS84_F = 1.0 / 298.257223563
EARTH_RADIUS_KM = 6378.135
MASK_DEG = 10.0
SUN_ELEVATION_LIMIT_DEG = -6.0
NOISE_SIGMA_DEG = 0.05
NOISE_SEED = 33757
INCLINATION_OFFSET_DEG = 0.08
MEAN_ANOMALY_OFFSET_DEG = 0.25
CATALOG_ID = 33757
SAMPLE_SECONDS = 30
SEARCH_DAYS = 6

CLAIM = "simulated optical observations, not telescope measurements"


def angular_separation_deg(azimuth_a: float, elevation_a: float, azimuth_b: float, elevation_b: float) -> float:
    """Great-circle angle between two look directions, in degrees.

    Azimuth is measured from north toward east. A pair such as 359.5 and
    0.5 degrees is a short step across north, not a 359 degree turn.
    """
    first = _look_vector(azimuth_a, elevation_a)
    second = _look_vector(azimuth_b, elevation_b)
    cosine = float(np.clip(np.dot(first, second), -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def _look_vector(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    azimuth = math.radians(azimuth_deg)
    elevation = math.radians(elevation_deg)
    east = math.cos(elevation) * math.sin(azimuth)
    north = math.cos(elevation) * math.cos(azimuth)
    up = math.sin(elevation)
    return np.array([east, north, up], dtype=float)


def _julian_date(moment: datetime) -> float:
    moment = moment.astimezone(timezone.utc)
    whole, fraction = jday(
        moment.year,
        moment.month,
        moment.day,
        moment.hour,
        moment.minute,
        moment.second + moment.microsecond / 1e6,
    )
    return whole + fraction


def _gmst_rad(moment: datetime) -> float:
    """IAU 1982 Greenwich mean sidereal time, radians."""
    julian = _julian_date(moment)
    centuries = (julian - 2451545.0) / 36525.0
    degrees = (
        280.46061837
        + 360.98564736629 * (julian - 2451545.0)
        + 0.000387933 * centuries ** 2
        - centuries ** 3 / 38710000.0
    )
    return math.radians(degrees % 360.0)


def _sun_unit_teme(moment: datetime) -> np.ndarray:
    """Low-precision Sun direction, treated as parallel to TEME."""
    days = _julian_date(moment) - 2451545.0
    mean_longitude = math.radians((280.460 + 0.9856474 * days) % 360.0)
    mean_anomaly = math.radians((357.528 + 0.9856003 * days) % 360.0)
    ecliptic = mean_longitude + math.radians(1.915 * math.sin(mean_anomaly) + 0.020 * math.sin(2 * mean_anomaly))
    obliquity = math.radians(23.439 - 0.0000004 * days)
    return np.array(
        [
            math.cos(ecliptic),
            math.cos(obliquity) * math.sin(ecliptic),
            math.sin(obliquity) * math.sin(ecliptic),
        ],
        dtype=float,
    )


def _station_ecef() -> np.ndarray:
    lat = math.radians(LATITUDE_DEG)
    lon = math.radians(LONGITUDE_DEG)
    eccentricity_sq = WGS84_F * (2.0 - WGS84_F)
    normal = WGS84_A_KM / math.sqrt(1.0 - eccentricity_sq * math.sin(lat) ** 2)
    return np.array(
        [
            (normal + HEIGHT_KM) * math.cos(lat) * math.cos(lon),
            (normal + HEIGHT_KM) * math.cos(lat) * math.sin(lon),
            (normal * (1.0 - eccentricity_sq) + HEIGHT_KM) * math.sin(lat),
        ],
        dtype=float,
    )


def _teme_to_ecef(position_km: np.ndarray, moment: datetime) -> np.ndarray:
    angle = _gmst_rad(moment)
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array(
        [
            cosine * position_km[0] + sine * position_km[1],
            -sine * position_km[0] + cosine * position_km[1],
            position_km[2],
        ],
        dtype=float,
    )


def azimuth_elevation_deg(position_teme_km: np.ndarray, moment: datetime) -> tuple:
    """Topocentric azimuth and elevation of a TEME position."""
    rho = _teme_to_ecef(np.asarray(position_teme_km, dtype=float), moment) - _station_ecef()
    lat = math.radians(LATITUDE_DEG)
    lon = math.radians(LONGITUDE_DEG)
    east = -math.sin(lon) * rho[0] + math.cos(lon) * rho[1]
    north = (
        -math.sin(lat) * math.cos(lon) * rho[0]
        - math.sin(lat) * math.sin(lon) * rho[1]
        + math.cos(lat) * rho[2]
    )
    up = (
        math.cos(lat) * math.cos(lon) * rho[0]
        + math.cos(lat) * math.sin(lon) * rho[1]
        + math.sin(lat) * rho[2]
    )
    azimuth = math.degrees(math.atan2(east, north)) % 360.0
    elevation = math.degrees(math.atan2(up, math.hypot(east, north)))
    return azimuth, elevation


def _in_sunlight(position_teme_km: np.ndarray, moment: datetime) -> bool:
    position = np.asarray(position_teme_km, dtype=float)
    sun = _sun_unit_teme(moment)
    if float(np.dot(position, sun)) >= 0.0:
        return True
    perpendicular = float(np.linalg.norm(np.cross(position, sun)))
    return perpendicular > EARTH_RADIUS_KM


def _visible(position_teme_km: np.ndarray, moment: datetime) -> bool:
    _azimuth, elevation = azimuth_elevation_deg(position_teme_km, moment)
    if elevation < MASK_DEG:
        return False
    sun_position = _sun_unit_teme(moment) * 149597870.7
    _sun_azimuth, sun_elevation = azimuth_elevation_deg(sun_position, moment)
    if sun_elevation >= SUN_ELEVATION_LIMIT_DEG:
        return False
    return _in_sunlight(position_teme_km, moment)


def _format_angle(value: float) -> str:
    wrapped = value % 360.0
    return f"{wrapped:8.4f}"


def _replace_angle(line: str, start: int, value: float) -> str:
    field = _format_angle(value)
    updated = line[:start] + field + line[start + 8:]
    return with_checksum(updated)


def adjust_elements(line1: str, line2: str, inclination_deg: float, raan_deg: float, mean_anomaly_deg: float) -> tuple:
    """Return TLE lines with three mean angles replaced and a new checksum."""
    updated = _replace_angle(line2, 8, inclination_deg)
    updated = _replace_angle(updated, 17, raan_deg)
    updated = _replace_angle(updated, 43, mean_anomaly_deg)
    return line1, updated


def imperfect_initial_orbit(
    line1: str,
    line2: str,
    inclination_offset_deg: float = None,
    mean_anomaly_offset_deg: float = None,
) -> tuple:
    """Copy the truth elements and apply the documented angle offsets."""
    if inclination_offset_deg is None:
        inclination_offset_deg = INCLINATION_OFFSET_DEG
    if mean_anomaly_offset_deg is None:
        mean_anomaly_offset_deg = MEAN_ANOMALY_OFFSET_DEG
    inclination = float(line2[8:16]) + inclination_offset_deg
    raan = float(line2[17:25])
    mean_anomaly = float(line2[43:51]) + mean_anomaly_offset_deg
    return adjust_elements(line1, line2, inclination, raan, mean_anomaly)


def _truth_record():
    _provenance, records = load_fixture(FIXTURE_PATH)
    matches = [item for item in records if item.catalog_id == CATALOG_ID]
    if not matches:
        raise RuntimeError(f"catalog {CATALOG_ID} is not in the offline fixture")
    return min(matches, key=lambda item: item.epoch)


def _predict_angles(line1: str, line2: str, moment: datetime) -> tuple:
    position, _velocity = propagate(satellite_from_tle(line1, line2), moment)
    return azimuth_elevation_deg(position, moment)


def _lines_from_corrections(base_line1: str, base_line2: str, corrections: np.ndarray) -> tuple:
    inclination = float(base_line2[8:16]) + float(corrections[0])
    raan = float(base_line2[17:25]) + float(corrections[1])
    mean_anomaly = float(base_line2[43:51]) + float(corrections[2])
    return adjust_elements(base_line1, base_line2, inclination, raan, mean_anomaly)


def _residual_vector(line1: str, line2: str, observations: list) -> np.ndarray:
    values = []
    for observation in observations:
        azimuth, elevation = _predict_angles(line1, line2, observation["time"])
        delta_az = math.atan2(
            math.sin(math.radians(observation["azimuth_deg"] - azimuth)),
            math.cos(math.radians(observation["azimuth_deg"] - azimuth)),
        )
        values.append(math.degrees(delta_az))
        values.append(observation["elevation_deg"] - elevation)
    return np.asarray(values, dtype=float)


def fit_initial_orbit(base_line1: str, base_line2: str, observations: list) -> dict:
    """Gauss-Newton update using only the supplied observations.

    ``observations`` must be the fitting pass. Held-out observations are
    not an argument of this function.
    """
    if len(observations) < 4:
        raise ValueError("the fitting pass needs at least four observations")
    corrections = np.zeros(3, dtype=float)
    steps = np.array([1e-3, 1e-3, 1e-3])
    for _iteration in range(8):
        line1, line2 = _lines_from_corrections(base_line1, base_line2, corrections)
        residual = _residual_vector(line1, line2, observations)
        columns = []
        for index, step in enumerate(steps):
            trial = corrections.copy()
            trial[index] += step
            trial_lines = _lines_from_corrections(base_line1, base_line2, trial)
            columns.append((_residual_vector(*trial_lines, observations) - residual) / step)
        jacobian = np.column_stack(columns)
        delta, *_rest = np.linalg.lstsq(jacobian, -residual, rcond=None)
        cost = float(residual @ residual)
        accepted = False
        scale = 1.0
        for _attempt in range(8):
            candidate = corrections + scale * delta
            candidate_lines = _lines_from_corrections(base_line1, base_line2, candidate)
            candidate_residual = _residual_vector(*candidate_lines, observations)
            if float(candidate_residual @ candidate_residual) < cost:
                corrections = candidate
                accepted = True
                break
            scale *= 0.5
        if not accepted or float(np.linalg.norm(delta)) < 1e-4:
            break
    line1, line2 = _lines_from_corrections(base_line1, base_line2, corrections)
    return {
        "line1": line1,
        "line2": line2,
        "corrections_deg": {
            "inclination": float(corrections[0]),
            "raan": float(corrections[1]),
            "mean_anomaly": float(corrections[2]),
        },
        "observation_count": len(observations),
        "observation_times": [item["time"].isoformat().replace("+00:00", "Z") for item in observations],
    }


def _angles_from_lines(line1: str, line2: str, moment: datetime) -> tuple:
    position, _velocity = propagate(satellite_from_tle(line1, line2), moment)
    if not _visible(position, moment):
        return None
    return azimuth_elevation_deg(position, moment)


def find_visible_passes(line1: str, line2: str, start: datetime, search_days: float = None) -> list:
    """Group simulated truth samples that satisfy the visibility rule."""
    if search_days is None:
        search_days = SEARCH_DAYS
    satellite_samples = []
    moment = start
    end = start + timedelta(days=search_days)
    while moment <= end:
        angles = _angles_from_lines(line1, line2, moment)
        if angles is not None:
            satellite_samples.append({"time": moment, "azimuth_deg": angles[0], "elevation_deg": angles[1]})
        moment += timedelta(seconds=SAMPLE_SECONDS)
    passes = []
    current = []
    previous = None
    for sample in satellite_samples:
        if previous is not None and (sample["time"] - previous).total_seconds() > SAMPLE_SECONDS * 2:
            if len(current) >= 8:
                passes.append(current)
            current = []
        current.append(sample)
        previous = sample["time"]
    if len(current) >= 8:
        passes.append(current)
    return passes


def _add_noise(samples: list, rng: np.random.Generator, sigma_deg: float = None) -> list:
    if sigma_deg is None:
        sigma_deg = NOISE_SIGMA_DEG
    noisy = []
    for sample in samples:
        azimuth = (sample["azimuth_deg"] + float(rng.normal(0.0, sigma_deg))) % 360.0
        elevation = sample["elevation_deg"] + float(rng.normal(0.0, sigma_deg))
        noisy.append(
            {
                "time": sample["time"],
                "azimuth_deg": azimuth,
                "elevation_deg": elevation,
                "simulated": True,
            }
        )
    return noisy


def _rms(values: list) -> float:
    array = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(array ** 2)))


def _score_pass(line1: str, line2: str, observations: list) -> list:
    residuals = []
    for observation in observations:
        azimuth, elevation = _predict_angles(line1, line2, observation["time"])
        residuals.append(
            {
                "time": observation["time"].isoformat().replace("+00:00", "Z"),
                "angular_residual_deg": angular_separation_deg(
                    observation["azimuth_deg"],
                    observation["elevation_deg"],
                    azimuth,
                    elevation,
                ),
            }
        )
    return residuals


def _png(path: Path, width: int, height: int, rgb: bytearray) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes(rgb[row * width * 3:(row + 1) * width * 3]) for row in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def _draw(path: Path, baseline: list, updated: list) -> None:
    width, height = 960, 420
    rgb = bytearray([248, 250, 252] * width * height)
    left, right, top, bottom = 50, 20, 20, 30
    values = [row["angular_residual_deg"] for row in baseline + updated]
    ymax = max(values) * 1.1
    xmin, xmax = 0.0, float(len(baseline) - 1)

    def sx(index):
        return int(left + (index - xmin) / max(xmax - xmin, 1.0) * (width - left - right))

    def sy(value):
        return int(top + (ymax - value) / ymax * (height - top - bottom))

    for series, color in ((baseline, (180, 83, 9)), (updated, (14, 116, 144))):
        for index, row in enumerate(series):
            cx, cy = sx(index), sy(row["angular_residual_deg"])
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    x, y = cx + dx, cy + dy
                    if 0 <= x < width and 0 <= y < height and dx * dx + dy * dy <= 4:
                        start = (y * width + x) * 3
                        rgb[start:start + 3] = bytes(color)
    _png(path, width, height, rgb)


def run() -> dict:
    """Simulate two passes, fit the first, and score the second."""
    truth = _truth_record()
    initial_line1, initial_line2 = imperfect_initial_orbit(truth.line1, truth.line2)
    passes = find_visible_passes(truth.line1, truth.line2, truth.epoch)
    if len(passes) < 2:
        raise RuntimeError(
            f"visibility rule produced {len(passes)} passes in {SEARCH_DAYS} days; "
            "two passes are required and no synthetic passes were added"
        )
    rng = np.random.default_rng(NOISE_SEED)
    fit_observations = _add_noise(passes[0], rng)
    held_out_observations = _add_noise(passes[1], rng)
    if fit_observations[-1]["time"] >= held_out_observations[0]["time"]:
        raise RuntimeError("the held-out pass is not later than the fitting pass")
    fitted = fit_initial_orbit(initial_line1, initial_line2, fit_observations)
    if fitted["observation_count"] != len(fit_observations):
        raise RuntimeError("the estimator recorded a different observation count")
    baseline = _score_pass(initial_line1, initial_line2, held_out_observations)
    updated = _score_pass(fitted["line1"], fitted["line2"], held_out_observations)
    baseline_rms = _rms([row["angular_residual_deg"] for row in baseline])
    updated_rms = _rms([row["angular_residual_deg"] for row in updated])
    report = {
        "claim": CLAIM,
        "separate_from_catalog_benchmark": True,
        "station": {
            "name": STATION_NAME,
            "source": STATION_SOURCE,
            "latitude_deg": LATITUDE_DEG,
            "longitude_deg": LONGITUDE_DEG,
            "height_km": HEIGHT_KM,
        },
        "time_system": "UTC; UT1-UTC not applied",
        "frames": (
            "SGP4 TEME WGS-72 for the satellite; WGS-84 ECEF for the station; "
            "TEME rotated by IAU 1982 GMST; polar motion and equation of the equinoxes neglected"
        ),
        "visibility_rule": (
            f"truth elevation >= {MASK_DEG} deg, station sun elevation < {SUN_ELEVATION_LIMIT_DEG} deg, "
            "and satellite outside a cylindrical Earth shadow"
        ),
        "noise": {
            "distribution": "independent normal on azimuth and elevation",
            "sigma_deg": NOISE_SIGMA_DEG,
            "seed": NOISE_SEED,
        },
        "angle_metric": "great-circle angle between look directions, so azimuth wraps through north",
        "reference_catalog_id": truth.catalog_id,
        "reference_name": truth.name,
        "reference_epoch_utc": truth.epoch_utc,
        "reference_capture_timestamp": truth.capture_timestamp,
        "initial_orbit_offsets_deg": {
            "inclination": INCLINATION_OFFSET_DEG,
            "mean_anomaly": MEAN_ANOMALY_OFFSET_DEG,
        },
        "fit_pass": {
            "observation_count": len(fit_observations),
            "start_utc": fit_observations[0]["time"].isoformat().replace("+00:00", "Z"),
            "end_utc": fit_observations[-1]["time"].isoformat().replace("+00:00", "Z"),
        },
        "held_out_pass": {
            "observation_count": len(held_out_observations),
            "start_utc": held_out_observations[0]["time"].isoformat().replace("+00:00", "Z"),
            "end_utc": held_out_observations[-1]["time"].isoformat().replace("+00:00", "Z"),
        },
        "corrections_deg": fitted["corrections_deg"],
        "held_out_baseline_rms_deg": baseline_rms,
        "held_out_updated_rms_deg": updated_rms,
        "update_reduced_held_out_residual": updated_rms < baseline_rms,
        "baseline_residuals_deg": [row["angular_residual_deg"] for row in baseline],
        "updated_residuals_deg": [row["angular_residual_deg"] for row in updated],
        "plot": {
            "path": "experiments/optical_residuals.png",
            "orange": "no-update baseline",
            "teal": "estimator updated on the first pass",
            "horizontal_axis": "held-out sample index",
            "vertical_axis": "angular residual in degrees",
        },
    }
    _draw(PLOT_PATH, baseline, updated)
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: report[key] for key in (
        "fit_pass",
        "held_out_pass",
        "held_out_baseline_rms_deg",
        "held_out_updated_rms_deg",
        "update_reduced_held_out_residual",
        "corrections_deg",
    )}, indent=2))
    return report


if __name__ == "__main__":
    run()
