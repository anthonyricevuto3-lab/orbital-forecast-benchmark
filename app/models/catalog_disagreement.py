"""Disagreement between an older SGP4 forecast and a later catalog estimate.

Both states are TEME positions in kilometers from SGP4 with WGS-72 constants.
The comparison instant is the newer element epoch, parsed as UTC. UT1-UTC is
not applied. The newer state is the SGP4 evaluation of the later element set
at that instant. The older state is the earlier element set propagated to
that same instant.

Subtraction order:
    disagreement = propagated_earlier_position - later_catalog_position

Component basis, taken from the later catalog position and velocity:
    radial      R = r / |r|
    cross-track C = (r × v) / |r × v|
    along-track A = C × R

The signed components are the projections of the disagreement vector onto
R, A, and C. The frame is right-handed: R × A = C. A positive radial
component means the propagated earlier estimate is farther from Earth's
center than the later catalog state. A positive along-track component means
it lies ahead of the later state in the A direction. This is disagreement
with a later catalog estimate, not absolute position accuracy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .propagation import PropagationError, propagate, satellite_from_tle
from .tle_parser import TLEParser

CLAIM = "disagreement with a later catalog estimate"
SUBTRACTION_ORDER = (
    "position of the older element set propagated to the comparison epoch, "
    "minus the position of the newer element set evaluated at that same epoch"
)
COMPONENT_BASIS = (
    "Radial, along-track, and cross-track unit vectors are built from the "
    "newer catalog position and velocity at the comparison epoch. "
    "Along-track is cross-track cross radial. Components are projections "
    "of (propagated earlier position minus newer position)."
)
FRAME = "TEME"
GRAVITY_MODEL = "WGS72"
POSITION_UNITS = "km"

# Round day boundaries. Empty bins are retained.
BIN_EDGES_DAYS = (0.0, 1.0, 7.0, 14.0, 30.0, 90.0, 180.0, 365.0)

ORIGINAL_ARCHIVE_URL = "http://celestrak.com/NORAD/elements/cosmos-2251-debris.txt"
ARCHIVE_CAPTURES = (
    "20090420124455",
    "20091106132431",
    "20100129062202",
    "20100130091417",
    "20100820232529",
    "20110520101719",
    "20110528045422",
    "20120208154304",
    "20130127000448",
    "20140402210105",
    "20150927140810",
)
COHORT_NAME = (
    "COSMOS 2251 debris with one distinct element epoch in each selected archive capture"
)
INCLUSION_RULE = (
    "From each Internet Archive capture of the CelesTrak cosmos-2251-debris "
    "file, keep element sets whose name contains DEB. A catalog number is in "
    "the cohort only when it occurs once in every selected capture and those "
    "epochs are all different. The intact parent is excluded because its name "
    "does not contain DEB. Membership is decided from presence and epoch "
    "uniqueness, not from the size of a disagreement."
)
PAIRING_RULE = (
    "Group by catalog number. Drop repeated line pairs, keeping the earliest "
    "capture timestamp. If two different line pairs share an epoch, keep the "
    "earlier capture. Sort the remaining sets by epoch and pair only "
    "consecutive epochs. Forecast age is the exact epoch difference. Pairs "
    "are not chosen by disagreement."
)


class CatalogDisagreementError(ValueError):
    """The two element sets cannot be compared."""


class CatalogMismatchError(CatalogDisagreementError):
    """The element sets do not belong to the same catalog number."""


class EpochOrderError(CatalogDisagreementError):
    """The forecast epoch is not strictly earlier than the comparison epoch."""


@dataclass(frozen=True)
class ElementRecord:
    """One archived element set."""

    catalog_id: int
    name: str
    line1: str
    line2: str
    epoch: datetime
    epoch_utc: str
    capture_timestamp: str


def wayback_raw_url(capture_timestamp: str) -> str:
    """Raw Internet Archive URL for one CelesTrak capture."""
    return (
        "https://web.archive.org/web/"
        + capture_timestamp
        + "id_/"
        + ORIGINAL_ARCHIVE_URL
    )


def bin_label(lower: float, upper: Optional[float]) -> str:
    """Right-open interval label. The last bin is unbounded."""
    if upper is None:
        return f"[{lower:g}, inf)"
    return f"[{lower:g}, {upper:g})"


def bin_edges() -> List[Tuple[float, Optional[float], str]]:
    """Return (lower inclusive, upper exclusive or None, label) for every bin."""
    edges = list(BIN_EDGES_DAYS)
    intervals = []
    for lower, upper in zip(edges, edges[1:]):
        intervals.append((lower, upper, bin_label(lower, upper)))
    intervals.append((edges[-1], None, bin_label(edges[-1], None)))
    return intervals


def assign_bin(age_days: float) -> str:
    """Place a non-negative age on the fixed day boundaries."""
    if age_days < 0:
        raise EpochOrderError("forecast age is negative")
    for lower, upper, label in bin_edges():
        if upper is None or age_days < upper:
            if age_days >= lower:
                return label
    raise CatalogDisagreementError(f"forecast age {age_days} did not match a bin")


def ric_components(
    reference_position_km: Sequence[float],
    reference_velocity_km_s: Sequence[float],
    disagreement_km: Sequence[float],
) -> np.ndarray:
    """Project a TEME disagreement into the newer state's radial frame.

    Returns signed kilometers in the order radial, along-track, cross-track.
    """
    position = np.asarray(reference_position_km, dtype=float)
    velocity = np.asarray(reference_velocity_km_s, dtype=float)
    disagreement = np.asarray(disagreement_km, dtype=float)
    radius = float(np.linalg.norm(position))
    angular = np.cross(position, velocity)
    angular_norm = float(np.linalg.norm(angular))
    if radius == 0.0 or angular_norm == 0.0:
        raise CatalogDisagreementError("the newer state does not define a RIC basis")
    radial = position / radius
    cross = angular / angular_norm
    along = np.cross(cross, radial)
    return np.array(
        [
            float(np.dot(disagreement, radial)),
            float(np.dot(disagreement, along)),
            float(np.dot(disagreement, cross)),
        ],
        dtype=float,
    )


def compare_records(earlier: ElementRecord, later: ElementRecord) -> Dict:
    """Propagate ``earlier`` to ``later.epoch`` and compare TEME positions.

    A non-zero SGP4 error code raises ``PropagationError`` and is not turned
    into a zero disagreement.
    """
    if earlier.catalog_id != later.catalog_id:
        raise CatalogMismatchError(
            f"catalog {earlier.catalog_id} does not match {later.catalog_id}"
        )
    if earlier.epoch >= later.epoch:
        raise EpochOrderError(
            f"forecast epoch {earlier.epoch_utc} is not before {later.epoch_utc}"
        )
    forecast_position, _forecast_velocity = propagate(
        satellite_from_tle(earlier.line1, earlier.line2), later.epoch
    )
    reference_position, reference_velocity = propagate(
        satellite_from_tle(later.line1, later.line2), later.epoch
    )
    disagreement = forecast_position - reference_position
    components = ric_components(reference_position, reference_velocity, disagreement)
    total = float(np.linalg.norm(disagreement))
    elapsed = (later.epoch - earlier.epoch).total_seconds()
    return {
        "claim": CLAIM,
        "not_absolute_position_accuracy": True,
        "catalog_id": earlier.catalog_id,
        "name": earlier.name,
        "forecast_epoch_utc": earlier.epoch_utc,
        "comparison_epoch_utc": later.epoch_utc,
        "forecast_age_days": elapsed / 86400.0,
        "elapsed_seconds": elapsed,
        "position_disagreement_km": total,
        "radial_km": float(components[0]),
        "along_track_km": float(components[1]),
        "cross_track_km": float(components[2]),
        "component_norm_km": float(np.linalg.norm(components)),
        "position_units": POSITION_UNITS,
        "reference_frame": FRAME,
        "gravity_model": GRAVITY_MODEL,
        "subtraction_order": SUBTRACTION_ORDER,
        "component_basis": COMPONENT_BASIS,
        "older_capture_timestamp": earlier.capture_timestamp,
        "newer_capture_timestamp": later.capture_timestamp,
        "bin": assign_bin(elapsed / 86400.0),
    }


def select_cohort(records: Sequence[ElementRecord]) -> List[ElementRecord]:
    """Apply the presence rule. Disagreement is not an input."""
    debris = [item for item in records if "DEB" in item.name.upper()]
    by_capture: Dict[str, Dict[int, ElementRecord]] = {stamp: {} for stamp in ARCHIVE_CAPTURES}
    duplicated = set()
    for item in debris:
        if item.capture_timestamp not in by_capture:
            continue
        slot = by_capture[item.capture_timestamp]
        if item.catalog_id in slot:
            duplicated.add(item.catalog_id)
        else:
            slot[item.catalog_id] = item
    selected = []
    catalog_ids = set()
    for capture in by_capture.values():
        catalog_ids.update(capture)
    for catalog_id in sorted(catalog_ids):
        if catalog_id in duplicated:
            continue
        if any(catalog_id not in by_capture[stamp] for stamp in ARCHIVE_CAPTURES):
            continue
        group = [by_capture[stamp][catalog_id] for stamp in ARCHIVE_CAPTURES]
        epochs = [item.epoch for item in group]
        if len(set(epochs)) != len(ARCHIVE_CAPTURES):
            continue
        selected.extend(group)
    return selected


def pair_consecutive(
    records: Sequence[ElementRecord],
) -> Tuple[List[Tuple[ElementRecord, ElementRecord]], List[Dict]]:
    """Pair consecutive distinct epochs within each catalog number."""
    grouped: Dict[int, List[ElementRecord]] = {}
    for item in records:
        grouped.setdefault(item.catalog_id, []).append(item)
    pairs = []
    notes = []
    for catalog_id in sorted(grouped):
        ordered = sorted(
            grouped[catalog_id],
            key=lambda item: (item.epoch, item.capture_timestamp, item.line1, item.line2),
        )
        kept: List[ElementRecord] = []
        seen_lines = set()
        for item in ordered:
            identity = (item.line1, item.line2)
            if identity in seen_lines:
                notes.append(
                    {
                        "catalog_id": catalog_id,
                        "action": "dropped_duplicate_lines",
                        "epoch_utc": item.epoch_utc,
                        "capture_timestamp": item.capture_timestamp,
                    }
                )
                continue
            if kept and kept[-1].epoch == item.epoch:
                notes.append(
                    {
                        "catalog_id": catalog_id,
                        "action": "dropped_same_epoch",
                        "epoch_utc": item.epoch_utc,
                        "capture_timestamp": item.capture_timestamp,
                    }
                )
                continue
            seen_lines.add(identity)
            kept.append(item)
        for earlier, later in zip(kept, kept[1:]):
            if earlier.catalog_id != later.catalog_id or earlier.epoch >= later.epoch:
                notes.append(
                    {
                        "catalog_id": catalog_id,
                        "action": "rejected_pair",
                        "forecast_epoch_utc": earlier.epoch_utc,
                        "comparison_epoch_utc": later.epoch_utc,
                    }
                )
                continue
            pairs.append((earlier, later))
    return pairs, notes


def _median(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=float)))


def _percentile(values: Sequence[float], quantile: float) -> Optional[float]:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), quantile, method="linear"))


def summarize_bins(comparisons: Sequence[Dict]) -> List[Dict]:
    """Object count, pair count, median, and 90th percentile for every bin."""
    summary = []
    for _lower, upper, label in bin_edges():
        rows = [row for row in comparisons if row["bin"] == label]
        catalogs = {row["catalog_id"] for row in rows}
        radial = [row["radial_km"] for row in rows]
        along = [row["along_track_km"] for row in rows]
        cross = [row["cross_track_km"] for row in rows]
        total = [row["position_disagreement_km"] for row in rows]
        summary.append(
            {
                "label": label,
                "upper_days_exclusive": upper,
                "pair_count": len(rows),
                "object_count": len(catalogs),
                "median_disagreement_km": _median(total),
                "p90_disagreement_km": _percentile(total, 90),
                "median_radial_km": _median(radial),
                "median_along_track_km": _median(along),
                "median_cross_track_km": _median(cross),
                "p90_abs_radial_km": _percentile([abs(value) for value in radial], 90),
                "p90_abs_along_track_km": _percentile([abs(value) for value in along], 90),
                "p90_abs_cross_track_km": _percentile([abs(value) for value in cross], 90),
            }
        )
    return summary


def evaluate_pairs(
    pairs: Sequence[Tuple[ElementRecord, ElementRecord]],
) -> Dict:
    """Compare each pair. Propagation failures stay in ``failures``."""
    comparisons = []
    failures = []
    for earlier, later in pairs:
        try:
            comparisons.append(compare_records(earlier, later))
        except PropagationError as exc:
            failures.append(
                {
                    "catalog_id": earlier.catalog_id,
                    "forecast_epoch_utc": earlier.epoch_utc,
                    "comparison_epoch_utc": later.epoch_utc,
                    "error": str(exc),
                }
            )
        except CatalogDisagreementError as exc:
            failures.append(
                {
                    "catalog_id": earlier.catalog_id,
                    "forecast_epoch_utc": earlier.epoch_utc,
                    "comparison_epoch_utc": later.epoch_utc,
                    "error": str(exc),
                }
            )
    return {
        "comparisons": comparisons,
        "failures": failures,
        "bins": summarize_bins(comparisons),
    }


def load_fixture(path: Path) -> Tuple[Dict, List[ElementRecord]]:
    """Load the committed jsonl fixture and re-parse every element set."""
    parser = TLEParser()
    provenance = None
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("record_type") == "provenance":
            provenance = item
            continue
        parsed = parser.parse_tle_lines(item["name"], item["line1"], item["line2"])
        if not parsed["ok"]:
            raise CatalogDisagreementError(
                f"fixture line {line_number} failed validation: {parsed['errors']}"
            )
        catalog_id = parsed["satellite_info"]["catalog_number"]
        if catalog_id != item["catalog_id"]:
            raise CatalogMismatchError(
                f"fixture catalog {item['catalog_id']} does not match lines {catalog_id}"
            )
        records.append(
            ElementRecord(
                catalog_id=catalog_id,
                name=parsed["satellite_info"]["name"],
                line1=parsed["raw_lines"]["line1"],
                line2=parsed["raw_lines"]["line2"],
                epoch=parsed["epoch"]["datetime"],
                epoch_utc=parsed["epoch"]["utc"],
                capture_timestamp=item["capture_timestamp"],
            )
        )
    if provenance is None:
        raise CatalogDisagreementError("fixture is missing its provenance record")
    return provenance, records


def forecast_index(pairs: Sequence[Tuple[ElementRecord, ElementRecord]]) -> List[Dict]:
    """Object selector rows. Each forecast is the earlier member of a pair."""
    grouped: Dict[int, Dict] = {}
    for earlier, later in pairs:
        row = grouped.setdefault(
            earlier.catalog_id,
            {"catalog_id": earlier.catalog_id, "name": earlier.name, "forecasts": []},
        )
        row["forecasts"].append(
            {
                "forecast_epoch_utc": earlier.epoch_utc,
                "comparison_epoch_utc": later.epoch_utc,
                "forecast_age_days": (later.epoch - earlier.epoch).total_seconds() / 86400.0,
                "older_capture_timestamp": earlier.capture_timestamp,
                "newer_capture_timestamp": later.capture_timestamp,
            }
        )
    return [grouped[key] for key in sorted(grouped)]


def point_records(comparisons: Iterable[Dict]) -> List[Dict]:
    """Measured scatter points, without the long explanatory strings."""
    points = []
    for row in comparisons:
        points.append(
            {
                "catalog_id": row["catalog_id"],
                "forecast_age_days": row["forecast_age_days"],
                "position_disagreement_km": row["position_disagreement_km"],
                "radial_km": row["radial_km"],
                "along_track_km": row["along_track_km"],
                "cross_track_km": row["cross_track_km"],
            }
        )
    return points
