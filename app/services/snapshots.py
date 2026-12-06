"""Saved orbital-element snapshots for offline replay."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List


def content_hash(text: str) -> str:
    normalized = text.replace("\r\n", "\n").strip() + "\n"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def build_snapshot(text: str, source: str, parser) -> Dict:
    """Attach source, retrieval time, epochs, and a content hash."""
    parsed = parser.parse_catalog_text(text)
    retrieved = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    epochs = [
        {
            "catalog": item["satellite_info"]["catalog_number"],
            "name": item["satellite_info"]["name"],
            "epoch_utc": item["epoch"]["utc"],
        }
        for item in parsed["objects"]
    ]
    return {
        "source": source,
        "retrieved_at_utc": retrieved,
        "sha256": content_hash(text),
        "tle_text": text.replace("\r\n", "\n").strip() + "\n",
        "epochs": epochs,
        "counts": parsed["counts"],
        "failures": [
            {"name": item["satellite_info"]["name"], "errors": item["errors"]}
            for item in parsed["failures"]
        ],
    }


def save_snapshot(snapshot: Dict, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{snapshot['sha256'][:16]}.json"
    path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    return path


def load_snapshot(path: Path) -> Dict:
    snapshot = json.loads(Path(path).read_text(encoding="utf-8"))
    actual = content_hash(snapshot["tle_text"])
    if actual != snapshot["sha256"]:
        raise ValueError("snapshot content hash does not match the saved elements")
    return snapshot
