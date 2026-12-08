"""Multi-pass optical update benchmark.

This module reuses the Long Beach station, visibility rule, angle metric,
and Gauss-Newton estimator in ``optical_tracking``. It does not import Flask
and it does not read held-out angles during the fit.

The checked-in configuration fixes eligibility, seeds, and gap bins before
any trial is scored. A repeated seed on one pass pair is another trial, not
another pair.
"""

from __future__ import annotations

import csv
import json
import struct
import zlib
from pathlib import Path

import numpy as np

from experiments.optical_tracking import (
    INCLINATION_OFFSET_DEG,
    MEAN_ANOMALY_OFFSET_DEG,
    NOISE_SIGMA_DEG,
    SAMPLE_SECONDS,
    SEARCH_DAYS,
    _add_noise,
    _rms,
    _score_pass,
    find_visible_passes,
    fit_initial_orbit,
    imperfect_initial_orbit,
)
from app.models.catalog_disagreement import load_fixture
from app.services.catalog_replay import FIXTURE_PATH

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "experiments" / "optical_benchmark_config.json"
TRIALS_PATH = ROOT / "experiments" / "optical_benchmark_trials.csv"
SUMMARY_PATH = ROOT / "experiments" / "optical_benchmark_summary.json"
FIGURE_PATH = ROOT / "experiments" / "optical_benchmark_rms.png"

TRIAL_FIELDS = [
    "catalog_id",
    "fit_pass_id",
    "eval_pass_id",
    "gap_days",
    "seed",
    "fit_observation_count",
    "eval_observation_count",
    "fit_status",
    "fit_reason",
    "baseline_rms_deg",
    "updated_rms_deg",
    "paired_change_deg",
]


def load_config(path: Path = None) -> dict:
    source = CONFIG_PATH if path is None else path
    config = json.loads(source.read_text(encoding="utf-8"))
    expected = {
        "search_days": SEARCH_DAYS,
        "sample_seconds": SAMPLE_SECONDS,
        "noise_sigma_deg": NOISE_SIGMA_DEG,
        "inclination_offset_deg": INCLINATION_OFFSET_DEG,
        "mean_anomaly_offset_deg": MEAN_ANOMALY_OFFSET_DEG,
    }
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(
                f"config {key}={config[key]} does not match optical_tracking.{key}={value}"
            )
    return config


def select_catalog_ids(catalog_ids, object_count: int) -> list:
    """Evenly spaced catalog numbers, in ascending order."""
    ordered = sorted(set(catalog_ids))
    if object_count < 1:
        raise ValueError("object_count must be positive")
    if len(ordered) <= object_count:
        return ordered
    stride = len(ordered) // object_count
    return [ordered[index * stride] for index in range(object_count)]


def gap_days(fit_pass: list, eval_pass: list) -> float:
    """Elapsed days from the end of the fitting pass to the start of the later pass."""
    elapsed = (eval_pass[0]["time"] - fit_pass[-1]["time"]).total_seconds()
    return elapsed / 86400.0


def select_pass_pairs(passes: list, long_gap_minima_days: list) -> list:
    """Earlier-then-later pairs chosen before any residual is computed."""
    chosen = []
    seen = set()

    def add(earlier: int, later: int) -> None:
        if later <= earlier or (earlier, later) in seen:
            return
        if gap_days(passes[earlier], passes[later]) <= 0.0:
            return
        seen.add((earlier, later))
        chosen.append((earlier, later))

    count = len(passes)
    for earlier in range(count):
        if earlier + 1 < count:
            add(earlier, earlier + 1)
        for minimum in long_gap_minima_days:
            for later in range(earlier + 1, count):
                if gap_days(passes[earlier], passes[later]) >= minimum:
                    add(earlier, later)
                    break
    return chosen


def assign_bin(gap: float, edges: list) -> str:
    """Right-open day bins. The last edge starts a bin that has no upper bound."""
    if gap < edges[0]:
        raise ValueError(f"gap {gap} is below the first bin edge")
    for lower, upper in zip(edges, edges[1:]):
        if lower <= gap < upper:
            return f"[{_edge_label(lower)}, {_edge_label(upper)})"
    return f"[{_edge_label(edges[-1])}, inf)"


def _edge_label(value: float) -> str:
    text = format(value, "g")
    return text


def pass_id(samples: list) -> str:
    return samples[0]["time"].isoformat().replace("+00:00", "Z")


def _format_float(value) -> str:
    if value is None:
        return ""
    return format(float(value), ".16g")


def evaluate_trial(line1: str, line2: str, fit_pass: list, eval_pass: list, seed: int, config: dict) -> dict:
    """Fit on the earlier pass and score both predictions on the later pass."""
    if fit_pass[-1]["time"] >= eval_pass[0]["time"]:
        raise ValueError("the evaluation pass is not later than the fitting pass")
    initial = imperfect_initial_orbit(
        line1,
        line2,
        inclination_offset_deg=config["inclination_offset_deg"],
        mean_anomaly_offset_deg=config["mean_anomaly_offset_deg"],
    )
    generator = np.random.default_rng(seed)
    fit_observations = _add_noise(fit_pass, generator, sigma_deg=config["noise_sigma_deg"])
    held_out = _add_noise(eval_pass, generator, sigma_deg=config["noise_sigma_deg"])
    gap = gap_days(fit_pass, eval_pass)
    row = {
        "fit_observation_count": len(fit_observations),
        "eval_observation_count": len(held_out),
        "gap_days": gap,
        "seed": seed,
        "initial_lines": initial,
        "fit_times": [item["time"] for item in fit_observations],
        "held_out_times": [item["time"] for item in held_out],
    }
    try:
        if len(fit_observations) < config["minimum_fit_observations"]:
            raise ValueError("the fitting pass needs at least four observations")
        fitted = fit_initial_orbit(initial[0], initial[1], fit_observations)
        if fitted["observation_count"] != len(fit_observations):
            raise RuntimeError("the estimator recorded a different observation count")
        if max(row["fit_times"]) >= min(row["held_out_times"]):
            raise RuntimeError("held-out samples were mixed into the fit")
        baseline = _score_pass(initial[0], initial[1], held_out)
        updated = _score_pass(fitted["line1"], fitted["line2"], held_out)
        baseline_rms = _rms([item["angular_residual_deg"] for item in baseline])
        updated_rms = _rms([item["angular_residual_deg"] for item in updated])
        row.update(
            {
                "fit_status": "ok",
                "fit_reason": "",
                "baseline_rms_deg": baseline_rms,
                "updated_rms_deg": updated_rms,
                "paired_change_deg": updated_rms - baseline_rms,
            }
        )
    except Exception as exc:
        baseline_rms = None
        try:
            baseline = _score_pass(initial[0], initial[1], held_out)
            baseline_rms = _rms([item["angular_residual_deg"] for item in baseline])
        except Exception:
            baseline_rms = None
        row.update(
            {
                "fit_status": "failed",
                "fit_reason": f"{type(exc).__name__}: {exc}",
                "baseline_rms_deg": baseline_rms,
                "updated_rms_deg": None,
                "paired_change_deg": None,
            }
        )
    return row


def summarize_trials(trials: list, config: dict) -> dict:
    """Median of repeat trials, then counts across distinct pass pairs."""
    edges = config["gap_bin_edges_days"]
    labels = [assign_bin(edges[index], edges) for index in range(len(edges))]
    grouped = {}
    failures = []
    for trial in trials:
        key = (int(trial["catalog_id"]), trial["fit_pass_id"], trial["eval_pass_id"])
        bucket = grouped.setdefault(
            key,
            {
                "catalog_id": int(trial["catalog_id"]),
                "fit_pass_id": trial["fit_pass_id"],
                "eval_pass_id": trial["eval_pass_id"],
                "gap_days": float(trial["gap_days"]),
                "successful_changes": [],
                "successful_baseline": [],
                "successful_updated": [],
                "trial_count": 0,
                "failure_count": 0,
            },
        )
        bucket["trial_count"] += 1
        if trial["fit_status"] != "ok" or trial["paired_change_deg"] in ("", None):
            bucket["failure_count"] += 1
            failures.append(
                {
                    "catalog_id": int(trial["catalog_id"]),
                    "fit_pass_id": trial["fit_pass_id"],
                    "eval_pass_id": trial["eval_pass_id"],
                    "seed": int(trial["seed"]),
                    "reason": trial["fit_reason"],
                }
            )
            continue
        bucket["successful_changes"].append(float(trial["paired_change_deg"]))
        bucket["successful_baseline"].append(float(trial["baseline_rms_deg"]))
        bucket["successful_updated"].append(float(trial["updated_rms_deg"]))

    pairs = []
    for bucket in grouped.values():
        label = assign_bin(bucket["gap_days"], edges)
        record = {
            "catalog_id": bucket["catalog_id"],
            "fit_pass_id": bucket["fit_pass_id"],
            "eval_pass_id": bucket["eval_pass_id"],
            "gap_days": bucket["gap_days"],
            "bin": label,
            "trial_count": bucket["trial_count"],
            "failure_count": bucket["failure_count"],
            "entered_comparison": bool(bucket["successful_changes"]),
        }
        if bucket["successful_changes"]:
            record["median_baseline_rms_deg"] = float(np.median(bucket["successful_baseline"]))
            record["median_updated_rms_deg"] = float(np.median(bucket["successful_updated"]))
            record["median_paired_change_deg"] = float(np.median(bucket["successful_changes"]))
        pairs.append(record)
    pairs.sort(key=lambda item: (item["catalog_id"], item["fit_pass_id"], item["eval_pass_id"]))

    compared = [item for item in pairs if item["entered_comparison"]]
    improved = [item for item in compared if item["median_paired_change_deg"] < 0.0]
    worsened = [item for item in compared if item["median_paired_change_deg"] > 0.0]
    unchanged = [item for item in compared if item["median_paired_change_deg"] == 0.0]
    bins = []
    for label in labels:
        members = [item for item in compared if item["bin"] == label]
        bins.append(
            {
                "label": label,
                "pair_count": len(members),
                "object_count": len({item["catalog_id"] for item in members}),
                "improved_count": sum(item["median_paired_change_deg"] < 0.0 for item in members),
                "worsened_count": sum(item["median_paired_change_deg"] > 0.0 for item in members),
                "median_paired_change_deg": (
                    None if not members else float(np.median([item["median_paired_change_deg"] for item in members]))
                ),
            }
        )
    return {
        "question": config["question"],
        "claim": "simulated optical observations, not telescope measurements",
        "separate_from_catalog_benchmark": True,
        "units": config["units"],
        "sign_convention": config["sign_convention"],
        "median_definition": "numpy.median of the per-seed paired changes, then numpy.median across pairs",
        "seeds": config["seeds"],
        "selected_object_count": config["object_count"],
        "eligible_object_count": len({item["catalog_id"] for item in pairs}),
        "distinct_pair_count": len(pairs),
        "trial_count": len(trials),
        "fit_failure_trial_count": len(failures),
        "pairs_entering_comparison": len(compared),
        "pairs_improved": len(improved),
        "pairs_worsened": len(worsened),
        "pairs_unchanged": len(unchanged),
        "median_paired_change_deg": (
            None if not compared else float(np.median([item["median_paired_change_deg"] for item in compared]))
        ),
        "bins": bins,
        "failures": failures,
        "pairs": pairs,
        "ineligible_objects": config.get("_ineligible_objects", []),
    }


def write_trials(path: Path, trials: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRIAL_FIELDS, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for trial in trials:
            writer.writerow({field: _csv_value(trial.get(field)) for field in TRIAL_FIELDS})


def read_trials(path: Path) -> list:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    parsed = []
    for row in rows:
        parsed.append(
            {
                "catalog_id": int(row["catalog_id"]),
                "fit_pass_id": row["fit_pass_id"],
                "eval_pass_id": row["eval_pass_id"],
                "gap_days": float(row["gap_days"]),
                "seed": int(row["seed"]),
                "fit_observation_count": int(row["fit_observation_count"]),
                "eval_observation_count": int(row["eval_observation_count"]),
                "fit_status": row["fit_status"],
                "fit_reason": row["fit_reason"],
                "baseline_rms_deg": _blank_float(row["baseline_rms_deg"]),
                "updated_rms_deg": _blank_float(row["updated_rms_deg"]),
                "paired_change_deg": _blank_float(row["paired_change_deg"]),
            }
        )
    return parsed


def _blank_float(value: str):
    if value == "":
        return None
    return float(value)


def _csv_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return _format_float(value)
    return str(value)


def _records_by_catalog(path: Path = None):
    _provenance, records = load_fixture(FIXTURE_PATH if path is None else path)
    grouped = {}
    for record in records:
        grouped.setdefault(record.catalog_id, []).append(record)
    return grouped


def collect_trials(config: dict) -> tuple:
    """Run every configured trial. Returns trials and objects that had too few passes."""
    grouped = _records_by_catalog()
    selected = select_catalog_ids(grouped, config["object_count"])
    trials = []
    ineligible = []
    for catalog_id in selected:
        truth = min(grouped[catalog_id], key=lambda item: item.epoch)
        passes = find_visible_passes(
            truth.line1,
            truth.line2,
            truth.epoch,
            search_days=config["search_days"],
        )
        eligible = [item for item in passes if len(item) >= config["minimum_pass_samples"]]
        pairs = select_pass_pairs(eligible, config["long_gap_minima_days"])
        if not pairs:
            ineligible.append(
                {
                    "catalog_id": catalog_id,
                    "visible_pass_count": len(eligible),
                    "reason": "fewer than two visible passes, so no held-out pair exists",
                }
            )
            continue
        for earlier, later in pairs:
            fit_pass = eligible[earlier]
            eval_pass = eligible[later]
            for seed in config["seeds"]:
                trial = evaluate_trial(truth.line1, truth.line2, fit_pass, eval_pass, seed, config)
                trial.update(
                    {
                        "catalog_id": catalog_id,
                        "fit_pass_id": pass_id(fit_pass),
                        "eval_pass_id": pass_id(eval_pass),
                    }
                )
                trials.append(trial)
    config = dict(config)
    config["_ineligible_objects"] = ineligible
    return trials, config


def write_summary(path: Path, summary: dict) -> None:
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")


def draw_figure(path: Path, summary: dict) -> None:
    """One square plot: median baseline RMS versus median updated RMS."""
    compared = [item for item in summary["pairs"] if item["entered_comparison"]]
    labels = [item["label"] for item in summary["bins"]]
    colors = [(180, 83, 9), (14, 116, 144), (37, 99, 235), (126, 34, 206)]
    width = height = 840
    rgb = bytearray([248, 250, 252] * width * height)
    _text(rgb, width, height, 16, 14, "Simulated optical observations", (15, 23, 42), scale=2)
    left, top, side = 92, 58, 640
    values = []
    for item in compared:
        values.append(item["median_baseline_rms_deg"])
        values.append(item["median_updated_rms_deg"])
    limit = max(values) * 1.08 if values else 1.0

    def sx(value: float) -> int:
        return int(left + value / limit * side)

    def sy(value: float) -> int:
        return int(top + (limit - value) / limit * side)

    for step in range(side + 1):
        _pixel(rgb, width, height, left + step, sy(0), (148, 163, 184))
        _pixel(rgb, width, height, sx(0), top + step, (148, 163, 184))
    for step in range(side + 1):
        _pixel(rgb, width, height, sx(limit * step / side), sy(limit * step / side), (100, 116, 139))
    for item in compared:
        color = colors[labels.index(item["bin"]) % len(colors)]
        _disc(rgb, width, height, sx(item["median_baseline_rms_deg"]), sy(item["median_updated_rms_deg"]), 4, color)
    _text(rgb, width, height, left + 150, top + side + 28, "Baseline RMS (deg)", (15, 23, 42), scale=2)
    _text_vertical(rgb, width, height, 14, top + side // 2 + 120, "Updated RMS (deg)", (15, 23, 42), scale=2)
    legend_x = left
    for index, label in enumerate(labels):
        color = colors[index % len(colors)]
        _disc(rgb, width, height, legend_x + 6, top + side + 58, 4, color)
        _text(rgb, width, height, legend_x + 16, top + side + 50, label + " d", color, scale=1)
        legend_x += 150
    _png(path, width, height, rgb)


def _pixel(rgb: bytearray, width: int, height: int, x: int, y: int, color: tuple) -> None:
    if 0 <= x < width and 0 <= y < height:
        start = (y * width + x) * 3
        rgb[start:start + 3] = bytes(color)


def _disc(rgb, width, height, cx, cy, radius, color) -> None:
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= radius * radius:
                _pixel(rgb, width, height, cx + dx, cy + dy, color)


_GLYPHS = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    ".": (0, 0, 0, 0, 0, 0b00100, 0b00100),
    ",": (0, 0, 0, 0, 0b00100, 0b00100, 0b01000),
    "-": (0, 0, 0, 0b01110, 0, 0, 0),
    "(": (0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010),
    ")": (0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000),
    "[": (0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110),
    "]": (0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110),
    "0": (0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110),
    "1": (0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "2": (0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111),
    "3": (0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110),
    "4": (0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010),
    "5": (0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110),
    "6": (0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110),
    "7": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000),
    "8": (0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110),
    "9": (0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100),
    "A": (0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "B": (0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110),
    "C": (0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110),
    "D": (0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110),
    "E": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111),
    "F": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000),
    "G": (0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111),
    "I": (0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "L": (0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111),
    "M": (0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001),
    "N": (0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001),
    "O": (0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "P": (0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000),
    "R": (0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001),
    "S": (0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110),
    "T": (0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100),
    "U": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "V": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100),
    "Y": (0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100),
}


def _text(rgb, width, height, x, y, text, color, scale: int) -> None:
    cursor = x
    for character in text.upper():
        glyph = _GLYPHS.get(character, _GLYPHS[" "])
        for row, bits in enumerate(glyph):
            for column in range(5):
                if bits & (1 << (4 - column)):
                    for dy in range(scale):
                        for dx in range(scale):
                            _pixel(rgb, width, height, cursor + column * scale + dx, y + row * scale + dy, color)
        cursor += 6 * scale


def _text_vertical(rgb, width, height, x, y, text, color, scale: int) -> None:
    cursor = y
    for character in text.upper():
        glyph = _GLYPHS.get(character, _GLYPHS[" "])
        for row, bits in enumerate(glyph):
            for column in range(5):
                if bits & (1 << (4 - column)):
                    for dy in range(scale):
                        for dx in range(scale):
                            _pixel(
                                rgb,
                                width,
                                height,
                                x + row * scale + dy,
                                cursor + (4 - column) * scale + dx,
                                color,
                            )
        cursor -= 6 * scale


def _png(path: Path, width: int, height: int, rgb: bytearray) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes(rgb[row * width * 3:(row + 1) * width * 3]) for row in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    )


def publish(trials: list, config: dict, trials_path: Path = None, summary_path: Path = None, figure_path: Path = None) -> dict:
    public = [{key: value for key, value in trial.items() if key in TRIAL_FIELDS} for trial in trials]
    write_trials(TRIALS_PATH if trials_path is None else trials_path, public)
    summary = summarize_trials(public, config)
    write_summary(SUMMARY_PATH if summary_path is None else summary_path, summary)
    draw_figure(FIGURE_PATH if figure_path is None else figure_path, summary)
    return summary


def run() -> dict:
    config = load_config()
    trials, config = collect_trials(config)
    summary = publish(trials, config)
    print(json.dumps({
        "distinct_pair_count": summary["distinct_pair_count"],
        "eligible_object_count": summary["eligible_object_count"],
        "pairs_entering_comparison": summary["pairs_entering_comparison"],
        "pairs_improved": summary["pairs_improved"],
        "pairs_worsened": summary["pairs_worsened"],
        "median_paired_change_deg": summary["median_paired_change_deg"],
        "fit_failure_trial_count": summary["fit_failure_trial_count"],
        "bins": summary["bins"],
    }, indent=2))
    return summary


def regenerate_from_trials() -> dict:
    config = load_config()
    config["_ineligible_objects"] = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")).get("ineligible_objects", [])
    trials = read_trials(TRIALS_PATH)
    return publish(trials, config)


if __name__ == "__main__":
    import sys

    if "--from-trials" in sys.argv:
        regenerate_from_trials()
    else:
        run()
