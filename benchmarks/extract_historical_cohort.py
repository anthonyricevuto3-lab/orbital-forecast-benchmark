"""Extract the committed COSMOS 2251 debris cohort from local archive captures.

The captures are Internet Archive copies of the public CelesTrak file
``cosmos-2251-debris.txt``. This script does not download them. Pass the
directory that already holds ``<timestamp>.txt`` files named with the
capture timestamps in ``ARCHIVE_CAPTURES``. The benchmark reads the jsonl
this script writes; it does not need the original downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.models.catalog_disagreement import (  # noqa: E402
    ARCHIVE_CAPTURES,
    COHORT_NAME,
    INCLUSION_RULE,
    ORIGINAL_ARCHIVE_URL,
    PAIRING_RULE,
    ElementRecord,
    select_cohort,
    wayback_raw_url,
)
from app.models.tle_parser import TLEParser  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _records_from_capture(path: Path, capture_timestamp: str, parser: TLEParser):
    parsed = parser.parse_catalog_text(path.read_text(encoding="utf-8"))
    records = []
    for item in parsed["objects"]:
        records.append(
            ElementRecord(
                catalog_id=item["satellite_info"]["catalog_number"],
                name=item["satellite_info"]["name"],
                line1=item["raw_lines"]["line1"],
                line2=item["raw_lines"]["line2"],
                epoch=item["epoch"]["datetime"],
                epoch_utc=item["epoch"]["utc"],
                capture_timestamp=capture_timestamp,
            )
        )
    return records, parsed["counts"]


def extract(capture_dir: Path, destination: Path) -> dict:
    parser = TLEParser()
    incoming = []
    captures = []
    for timestamp in ARCHIVE_CAPTURES:
        path = capture_dir / f"{timestamp}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"missing capture {path}")
        records, counts = _records_from_capture(path, timestamp, parser)
        incoming.extend(records)
        captures.append(
            {
                "capture_timestamp": timestamp,
                "original_url": ORIGINAL_ARCHIVE_URL,
                "wayback_raw_url": wayback_raw_url(timestamp),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
                "parsed_success": counts["success"],
                "parsed_failure": counts["failure"],
            }
        )
    selected = select_cohort(incoming)
    provenance = {
        "record_type": "provenance",
        "cohort_name": COHORT_NAME,
        "inclusion_rule": INCLUSION_RULE,
        "pairing_rule": PAIRING_RULE,
        "object_type": "DEB",
        "parent_excluded": "COSMOS 2251 catalog 22675 is omitted because the archived name does not contain DEB",
        "satcat_spot_check": {
            "catalog_id": 33757,
            "source": "https://celestrak.org/satcat/records.php?CATNR=33757&FORMAT=JSON",
            "object_name": "COSMOS 2251 DEB",
            "object_id": "1993-036E",
            "object_type": "DEB",
            "retrieved_utc": "2026-12-06",
        },
        "not_included": {
            "reason": (
                "CelesTrak gp-first for 33757 is an earlier authentic element "
                "set and was not mixed into this single-source capture series."
            ),
            "source": "https://celestrak.org/NORAD/elements/gp-first.php?CATNR=33757&FORMAT=TLE",
            "retrieved_utc": "2026-12-06",
            "name": "COSMOS 2251 DEB",
            "line1": "1 33757U 93036E   09048.32546762  .00000009  00000+0  12970-4 0    17",
            "line2": "2 33757  74.0386   5.2022 0014141  71.6803 288.5885 14.31560516   817",
        },
        "captures": captures,
        "element_set_count": len(selected),
        "catalog_count": len({item.catalog_id for item in selected}),
        "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "license_note": (
            "Element sets were copied from Internet Archive captures of the "
            "public CelesTrak GP file, not from a fresh CelesTrak bulk download. "
            "CelesTrak's usage policy limits repeat downloads from its own site. "
            "A small excerpt is stored so the replay can run offline. "
            "The lines are general perturbation element sets, not telemetry."
        ),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(provenance, separators=(",", ":")) + "\n")
        for item in selected:
            handle.write(
                json.dumps(
                    {
                        "record_type": "element_set",
                        "catalog_id": item.catalog_id,
                        "name": item.name,
                        "line1": item.line1,
                        "line2": item.line2,
                        "capture_timestamp": item.capture_timestamp,
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "cosmos2251_deb_elements.jsonl",
    )
    args = parser.parse_args()
    provenance = extract(args.capture_dir, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "catalog_count": provenance["catalog_count"],
                "element_set_count": provenance["element_set_count"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
