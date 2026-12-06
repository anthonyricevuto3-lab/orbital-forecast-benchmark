"""TLE parsing, validation, and conservative CelesTrak retrieval.

Validation failures are returned on the result. They are not dropped.
"""

from __future__ import annotations

import calendar
import hashlib
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Union

import requests

from .tle_fields import TLEFieldError, line_checksum, parse_decimal, parse_tle_scientific

# CelesTrak asks operators not to download the same GP file repeatedly.
# https://celestrak.org/NORAD/documentation/gp-data-formats.php
MINIMUM_REFRESH_SECONDS = 2 * 60 * 60
USER_AGENT = "SpaceDebrisRiskAssessment/2.1 (educational research; not operational)"


class SourceOutage(RuntimeError):
    """The orbital-data source could not be reached or returned an error."""


class TLEParser:
    """Parse three-line elements and optionally fetch a cached GP group."""

    def __init__(self, config=None):
        self.config = config
        self.celestrak_url = getattr(
            config, "CELESTRAK_BASE_URL", "https://celestrak.org/NORAD/elements/"
        )
        self.api_timeout = getattr(config, "API_TIMEOUT_SECONDS", 30)
        self.max_retries = getattr(config, "MAX_API_RETRIES", 3)
        self._cache = {}
        self._lock = threading.Lock()
        self.minimum_refresh_seconds = MINIMUM_REFRESH_SECONDS

    def parse_tle_string(self, tle_string: str) -> Dict:
        """Parse a name plus two lines. The result always includes errors."""
        lines = [line.strip() for line in tle_string.strip().splitlines() if line.strip()]
        if len(lines) < 3:
            return self._failure(["TLE must contain a name line and two data lines"])
        return self.parse_tle_lines(lines[0], lines[1], lines[2])

    def parse_tle_lines(self, name: str, line1: str, line2: str) -> Dict:
        """Validate and parse one element set."""
        errors: List[str] = []
        if len(line1) != 69 or len(line2) != 69:
            errors.append(
                f"TLE lines must be 69 characters (got {len(line1)} and {len(line2)})"
            )
            return self._failure(errors, name, line1, line2)
        if not line1.startswith("1 ") or not line2.startswith("2 "):
            errors.append("line numbers must be 1 and 2")
        if not line1[-1].isdigit() or not line2[-1].isdigit():
            errors.append("checksum digit is missing")
        else:
            if line_checksum(line1) != int(line1[-1]):
                errors.append(
                    f"line 1 checksum {line1[-1]} does not match computed {line_checksum(line1)}"
                )
            if line_checksum(line2) != int(line2[-1]):
                errors.append(
                    f"line 2 checksum {line2[-1]} does not match computed {line_checksum(line2)}"
                )
        try:
            catalog_1 = int(line1[2:7])
            catalog_2 = int(line2[2:7])
        except ValueError:
            errors.append("catalog number is not numeric")
            return self._failure(errors, name, line1, line2)
        if catalog_1 != catalog_2:
            errors.append(
                f"catalog mismatch: line 1 has {catalog_1} and line 2 has {catalog_2}"
            )
        try:
            epoch = self._parse_epoch(line1[18:32])
        except TLEFieldError as exc:
            errors.append(str(exc))
            epoch = None
        try:
            ndot = parse_decimal(line1[33:43], "mean-motion derivative")
            nddot = parse_tle_scientific(line1[44:52])
            bstar = parse_tle_scientific(line1[53:61])
            inclination = parse_decimal(line2[8:16], "inclination")
            raan = parse_decimal(line2[17:25], "raan")
            eccentricity = int(line2[26:33]) / 10_000_000
            arg_perigee = parse_decimal(line2[34:42], "argument of perigee")
            mean_anomaly = parse_decimal(line2[43:51], "mean anomaly")
            mean_motion = parse_decimal(line2[52:63], "mean motion")
            revolution = int(line2[63:68])
        except (TLEFieldError, ValueError) as exc:
            errors.append(str(exc))
            return self._failure(errors, name, line1, line2)
        errors.extend(
            self._range_errors(
                inclination, raan, eccentricity, arg_perigee, mean_anomaly, mean_motion
            )
        )
        if errors:
            return self._failure(errors, name, line1, line2)
        now = datetime.now(timezone.utc)
        age_days = (now - epoch).total_seconds() / 86400.0
        return {
            "ok": True,
            "errors": [],
            "satellite_info": {
                "name": name.strip(),
                "catalog_number": catalog_1,
                "classification": line1[7],
                "international_designator": line1[9:17].strip(),
            },
            "epoch": {
                "datetime": epoch,
                "utc": epoch.isoformat().replace("+00:00", "Z"),
                "age_days": round(age_days, 4),
                "stale": age_days > 14,
            },
            "orbital_elements": {
                "inclination_deg": inclination,
                "raan_deg": raan,
                "eccentricity": eccentricity,
                "arg_perigee_deg": arg_perigee,
                "mean_anomaly_deg": mean_anomaly,
                "mean_motion_rev_per_day": mean_motion,
                "revolution_number": revolution,
            },
            "derivatives": {
                "mean_motion_derivative": ndot,
                "mean_motion_second_derivative": nddot,
                "drag_term": bstar,
            },
            "raw_lines": {"line1": line1, "line2": line2},
            "validation": {"is_valid": True, "errors": []},
        }

    def parse_catalog_text(self, text: str) -> Dict:
        """Parse a 3-line-grouped catalog. Invalid sets are listed, not dropped."""
        lines = [line.rstrip() for line in text.splitlines() if line.strip()]
        parsed = []
        failures = []
        for offset in range(0, len(lines) - 2, 3):
            result = self.parse_tle_lines(lines[offset], lines[offset + 1], lines[offset + 2])
            if result["ok"]:
                parsed.append(result)
            else:
                failures.append(result)
        return {
            "objects": parsed,
            "failures": failures,
            "counts": {
                "success": len(parsed),
                "failure": len(failures),
                "skipped": 0,
                "stale": sum(1 for item in parsed if item["epoch"]["stale"]),
            },
        }

    def fetch_tle_data(self, catalog_or_group: Union[str, int]) -> List[Dict]:
        """Fetch one GP query, using the cache when it is younger than two hours.

        A source failure raises ``SourceOutage``. An empty but valid file
        returns an empty object list inside the usual catalog parse by the
        caller. This method returns parsed objects and raises if the source
        failed and no cached copy exists.
        """
        url = self._url_for(catalog_or_group)
        cache_key = url
        with self._lock:
            cached = self._cache.get(cache_key)
        if cached and time.time() - cached["retrieved_at"] < self.minimum_refresh_seconds:
            return cached["objects"]
        try:
            text = self._fetch_with_retry(url)
        except SourceOutage:
            if cached:
                raise SourceOutage(
                    "source outage; cached elements are older than the refresh policy"
                )
            raise
        parsed = self.parse_catalog_text(text)
        record = {
            "retrieved_at": time.time(),
            "objects": parsed["objects"],
            "failures": parsed["failures"],
            "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "source": url,
        }
        with self._lock:
            self._cache[cache_key] = record
        if parsed["failures"] and not parsed["objects"]:
            raise SourceOutage(
                "source returned no usable elements; "
                + "; ".join(parsed["failures"][0]["errors"][:2])
            )
        return parsed["objects"]

    def clear_cache(self):
        with self._lock:
            self._cache.clear()

    def get_cache_stats(self) -> Dict:
        with self._lock:
            return {
                "entries": len(self._cache),
                "minimum_refresh_seconds": self.minimum_refresh_seconds,
                "policy": "same URL is not refreshed before the minimum interval",
            }

    def get_tle_age_warning(self, tle_data: Dict) -> Optional[str]:
        age = tle_data["epoch"]["age_days"]
        if age > 30:
            return f"TLE epoch is {age:.1f} days old"
        if age > 14:
            return f"TLE epoch is {age:.1f} days old and marked stale"
        return None

    def _url_for(self, catalog_or_group: Union[str, int]) -> str:
        if isinstance(catalog_or_group, int):
            return f"{self.celestrak_url}gp.php?CATNR={catalog_or_group}&FORMAT=TLE"
        return f"{self.celestrak_url}gp.php?GROUP={catalog_or_group}&FORMAT=TLE"

    def _fetch_with_retry(self, url: str) -> str:
        last_error = "no attempt"
        for attempt in range(self.max_retries):
            try:
                response = requests.get(
                    url,
                    timeout=self.api_timeout,
                    headers={"User-Agent": USER_AGENT},
                )
            except requests.RequestException as exc:
                last_error = str(exc)
                time.sleep(min(8, 2 ** attempt))
                continue
            if response.status_code == 200 and response.text.strip():
                return response.text
            if response.status_code in (429, 503):
                last_error = f"HTTP {response.status_code}"
                time.sleep(min(8, 2 ** attempt))
                continue
            raise SourceOutage(f"HTTP {response.status_code} from orbital data source")
        raise SourceOutage(f"orbital data source failed after retries: {last_error}")

    def _parse_epoch(self, field: str) -> datetime:
        text = field.strip()
        if len(text) < 4:
            raise TLEFieldError("epoch is blank or truncated")
        try:
            year_two = int(text[:2])
            day = float(text[2:])
        except ValueError as exc:
            raise TLEFieldError(f"epoch is malformed: {field!r}") from exc
        year = 2000 + year_two if year_two < 57 else 1900 + year_two
        last_day = 366 if calendar.isleap(year) else 365
        if day <= 0 or day >= last_day + 1:
            raise TLEFieldError(f"epoch day {day} is outside 1-{last_day} for {year}")
        start = datetime(year, 1, 1, tzinfo=timezone.utc)
        return start + timedelta(days=day - 1)

    @staticmethod
    def _range_errors(inclination, raan, eccentricity, arg_perigee, mean_anomaly, mean_motion):
        errors = []
        if not 0 <= inclination <= 180:
            errors.append(f"inclination {inclination} is outside 0-180 degrees")
        if not 0 <= raan < 360:
            errors.append(f"RAAN {raan} is outside 0-360 degrees")
        if not 0 <= arg_perigee < 360:
            errors.append(f"argument of perigee {arg_perigee} is outside 0-360 degrees")
        if not 0 <= mean_anomaly < 360:
            errors.append(f"mean anomaly {mean_anomaly} is outside 0-360 degrees")
        if not 0 <= eccentricity < 1:
            errors.append(f"eccentricity {eccentricity} is outside [0, 1)")
        if not 0 < mean_motion < 20:
            errors.append(f"mean motion {mean_motion} rev/day is outside (0, 20)")
        return errors

    @staticmethod
    def _failure(errors, name="", line1="", line2=""):
        return {
            "ok": False,
            "errors": errors,
            "satellite_info": {"name": name, "catalog_number": None},
            "raw_lines": {"line1": line1, "line2": line2},
            "validation": {"is_valid": False, "errors": errors},
        }


# Historical class name kept so older imports continue to resolve.
OptimizedTLEParser = TLEParser
