"""Regenerate catalog-disagreement results from the committed fixture.

No network access. Writes ``catalog_disagreement_results.json`` and
``disagreement_vs_age.png``. Ages and separations in the plot use log10
axes because the archive gaps and the disagreements each span more than
one order of magnitude. The bin table keeps the linear measured values.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.models.catalog_disagreement import (  # noqa: E402
    CLAIM,
    COMPONENT_BASIS,
    PAIRING_RULE,
    SUBTRACTION_ORDER,
    evaluate_pairs,
    load_fixture,
    pair_consecutive,
    point_records,
)
from app.models.experimental_decay import legacy_decay_targets  # noqa: E402
from app.services.catalog_replay import FIXTURE_PATH, PLOT_PATH, RESULTS_PATH  # noqa: E402


def _chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def _png(path: Path, width: int, height: int, rgb: bytearray) -> None:
    raw = b"".join(b"\x00" + bytes(rgb[row * width * 3:(row + 1) * width * 3]) for row in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, 9)) + _chunk(b"IEND", b"")
    path.write_bytes(png)


def _pix(rgb: bytearray, width: int, height: int, x: int, y: int, color: tuple) -> None:
    if 0 <= x < width and 0 <= y < height:
        start = (y * width + x) * 3
        rgb[start:start + 3] = bytes(color)


def write_plot(path: Path, points: list) -> None:
    """Scatter log10(age in days) against log10(disagreement in km)."""
    width, height = 960, 560
    left, right, top, bottom = 70, 20, 20, 50
    rgb = bytearray([244, 247, 251] * width * height)
    usable = [
        point for point in points
        if point["forecast_age_days"] > 0 and point["position_disagreement_km"] > 0
    ]
    ages = np.log10([point["forecast_age_days"] for point in usable])
    seps = np.log10([point["position_disagreement_km"] for point in usable])
    xmin, xmax = float(ages.min()) - 0.05, float(ages.max()) + 0.05
    ymin, ymax = float(seps.min()) - 0.05, float(seps.max()) + 0.05

    def sx(value):
        return int(left + (value - xmin) / (xmax - xmin) * (width - left - right))

    def sy(value):
        return int(top + (ymax - value) / (ymax - ymin) * (height - top - bottom))

    axis = (30, 41, 59)
    for x in range(left, width - right):
        _pix(rgb, width, height, x, sy(ymin), axis)
    for y in range(top, height - bottom):
        _pix(rgb, width, height, sx(xmin), y, axis)
    color = (14, 116, 144)
    for age, sep in zip(ages, seps):
        cx, cy = sx(float(age)), sy(float(sep))
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                if dx * dx + dy * dy <= 4:
                    _pix(rgb, width, height, cx + dx, cy + dy, color)
    _png(path, width, height, rgb)


def run() -> dict:
    provenance, records = load_fixture(FIXTURE_PATH)
    pairs, notes = pair_consecutive(records)
    evaluated = evaluate_pairs(pairs)
    comparisons = evaluated["comparisons"]
    headline = min(comparisons, key=lambda row: (row["catalog_id"], row["forecast_epoch_utc"]))
    _features, _targets, decay = legacy_decay_targets()
    fixture_hash = hashlib.sha256(FIXTURE_PATH.read_bytes()).hexdigest()
    report = {
        "claim": CLAIM,
        "not_absolute_position_accuracy": True,
        "subtraction_order": SUBTRACTION_ORDER,
        "component_basis": COMPONENT_BASIS,
        "pairing_rule": PAIRING_RULE,
        "percentile_method": "numpy.percentile method=linear; median is numpy.median",
        "plot_axes": {
            "x": "log10(forecast age in days)",
            "y": "log10(position disagreement in kilometers)",
        },
        "fixture": str(FIXTURE_PATH.name),
        "fixture_sha256": fixture_hash,
        "cohort_name": provenance["cohort_name"],
        "catalog_count": provenance["catalog_count"],
        "element_set_count": provenance["element_set_count"],
        "pair_count": len(comparisons),
        "failure_count": len(evaluated["failures"]),
        "dropped_pair_notes": len(notes),
        "headline": headline,
        "bins": evaluated["bins"],
        "failures": evaluated["failures"],
        "points": point_records(comparisons),
        "legacy_decay": {
            "count": decay["count"],
            "unique_rounded_values": decay["unique_rounded_values"],
            "fraction_at_floor": decay["fraction_at_floor"],
            "floor_km_per_day": decay["floor_km_per_day"],
            "raw_rate_maximum_km_per_day": decay["raw_rate_maximum_km_per_day"],
            "usable": decay["usable"],
            "label_source": decay["label_source"],
            "limitation": (
                "Every legacy training target sits on the 0.001 km/day floor, "
                "so the old reentry regressor is not a result of this project."
            ),
        },
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    write_plot(PLOT_PATH, report["points"])
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    printable = {
        "headline_catalog": headline["catalog_id"],
        "forecast_epoch_utc": headline["forecast_epoch_utc"],
        "comparison_epoch_utc": headline["comparison_epoch_utc"],
        "forecast_age_days": headline["forecast_age_days"],
        "position_disagreement_km": headline["position_disagreement_km"],
        "radial_km": headline["radial_km"],
        "along_track_km": headline["along_track_km"],
        "cross_track_km": headline["cross_track_km"],
        "component_norm_km": headline["component_norm_km"],
        "pair_count": report["pair_count"],
        "failure_count": report["failure_count"],
        "bins": [
            {
                "label": row["label"],
                "pair_count": row["pair_count"],
                "object_count": row["object_count"],
                "median_disagreement_km": row["median_disagreement_km"],
                "p90_disagreement_km": row["p90_disagreement_km"],
            }
            for row in report["bins"]
        ],
        "legacy_decay": report["legacy_decay"],
        "results": str(RESULTS_PATH),
        "plot": str(PLOT_PATH),
    }
    print(json.dumps(printable, indent=2))
    return report


if __name__ == "__main__":
    run()
