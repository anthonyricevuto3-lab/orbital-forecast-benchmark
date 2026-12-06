"""Measure SGP4 propagation and conjunction screening on the committed fixture.

This does not estimate full-catalog runtime. The fixture contains a handful
of element sets. Peak memory is the RSS delta reported by psutil for this
process, which includes the Python interpreter and is not a dedicated allocator trace.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.analysis import SpaceDebrisService
from app.services.snapshots import build_snapshot


def run() -> dict:
    root = Path(__file__).resolve().parent
    text = (root / "fixture_catalog.tle").read_text(encoding="utf-8")
    service = SpaceDebrisService(object())
    snapshot = build_snapshot(text, "benchmarks/fixture_catalog.tle", service.tle_parser)
    blocks = [block.strip() for block in text.split("\n\n") if block.strip()]
    protected = blocks[0]
    debris = "\n".join(blocks[1:])
    start = datetime(2000, 6, 27, 18, 50, 19, tzinfo=timezone.utc)
    horizon = timedelta(minutes=30)
    interval = timedelta(seconds=60)
    process = psutil.Process()
    rss_before = process.memory_info().rss

    def once():
        began = time.perf_counter()
        result = service.screen(protected, debris, start, horizon, interval, 50)
        return time.perf_counter() - began, result

    cold, cold_result = once()
    warm_samples = [once()[0] for _ in range(5)]
    rss_after = process.memory_info().rss
    report = {
        "snapshot_sha256": snapshot["sha256"],
        "object_count": len(blocks),
        "horizon_seconds": horizon.total_seconds(),
        "sample_interval_seconds": interval.total_seconds(),
        "sample_count": cold_result["settings"]["sample_count"],
        "encounter_count": len(cold_result["encounters"]),
        "cold_seconds": cold,
        "warm_seconds": {
            "repeats": len(warm_samples),
            "min": min(warm_samples),
            "max": max(warm_samples),
            "mean": sum(warm_samples) / len(warm_samples),
        },
        "peak_rss_mib": rss_after / (1024 * 1024),
        "rss_delta_mib": (rss_after - rss_before) / (1024 * 1024),
        "memory_method": "psutil.Process.memory_info.rss before the first screen and after the warm repeats",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "scope": "committed fixture only; not a full catalog",
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
