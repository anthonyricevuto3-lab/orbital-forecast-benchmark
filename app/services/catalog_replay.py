"""Offline catalog-disagreement replay used by the dashboard.

The fixture and the result file are local. Loading them does not open a
network connection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..models.catalog_disagreement import (
    CLAIM,
    COMPONENT_BASIS,
    SUBTRACTION_ORDER,
    CatalogDisagreementError,
    ElementRecord,
    compare_records,
    forecast_index,
    load_fixture,
    pair_consecutive,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATH = ROOT / "benchmarks" / "cosmos2251_deb_elements.jsonl"
RESULTS_PATH = ROOT / "benchmarks" / "catalog_disagreement_results.json"
PLOT_PATH = ROOT / "benchmarks" / "disagreement_vs_age.png"
_FIXTURE_CACHE = {}


class ReplayInputError(ValueError):
    """The requested object or forecast is not in the offline cohort."""


class CatalogReplayService:
    """Serve the committed cohort and recompute one revealed pair."""

    def __init__(self, fixture_path: Path = FIXTURE_PATH, results_path: Path = RESULTS_PATH):
        self.fixture_path = fixture_path
        self.results_path = results_path
        self._provenance = None
        self._records: Optional[List[ElementRecord]] = None
        self._pairs: Optional[List[Tuple[ElementRecord, ElementRecord]]] = None

    def _load(self):
        if self._records is None:
            stamp = self.fixture_path.stat().st_mtime_ns
            cached = _FIXTURE_CACHE.get(self.fixture_path)
            if cached and cached[0] == stamp:
                self._provenance, self._records = cached[1], cached[2]
            else:
                self._provenance, self._records = load_fixture(self.fixture_path)
                _FIXTURE_CACHE[self.fixture_path] = (stamp, self._provenance, self._records)
            self._pairs, _notes = pair_consecutive(self._records)
        return self._provenance, self._records, self._pairs

    def results(self) -> Dict:
        if not self.results_path.is_file():
            raise CatalogDisagreementError(
                "benchmark results are missing; run python benchmarks/run_catalog_disagreement.py"
            )
        return json.loads(self.results_path.read_text(encoding="utf-8"))

    def dashboard_payload(self) -> Dict:
        """Measured plot, bin table, and the object/forecast selectors."""
        provenance, _records, pairs = self._load()
        results = self.results()
        headline = results["headline"]
        return {
            "claim": CLAIM,
            "question": (
                "When an older orbit estimate is propagated forward, how far "
                "does it disagree with a later catalog estimate for the same "
                "object, and how does that disagreement change with forecast age?"
            ),
            "subtraction_order": SUBTRACTION_ORDER,
            "component_basis": COMPONENT_BASIS,
            "cohort_name": provenance["cohort_name"],
            "catalog_count": provenance["catalog_count"],
            "element_set_count": provenance["element_set_count"],
            "objects": forecast_index(pairs),
            "headline": headline,
            "bins": results["bins"],
            "points": results["points"],
            "failure_count": results["failure_count"],
            "pair_count": results["pair_count"],
            "legacy_decay": results["legacy_decay"],
            "plot": {
                "x": "log10 of forecast age in days",
                "y": "log10 of position disagreement in kilometers",
                "source": "benchmarks/catalog_disagreement_results.json",
            },
        }

    def reveal(self, catalog_id: int, forecast_epoch_utc: str) -> Dict:
        """Propagate the selected earlier set and compare it with the next one."""
        _provenance, _records, pairs = self._load()
        match = [
            (earlier, later)
            for earlier, later in pairs
            if earlier.catalog_id == catalog_id and earlier.epoch_utc == forecast_epoch_utc
        ]
        if not match:
            known = any(earlier.catalog_id == catalog_id for earlier, _later in pairs)
            if not known:
                raise ReplayInputError(f"catalog {catalog_id} is not in the offline cohort")
            raise ReplayInputError(
                "that forecast epoch has no later catalog estimate in the consecutive pairing"
            )
        return compare_records(match[0][0], match[0][1])
