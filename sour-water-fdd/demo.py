"""Deterministic illustrative telemetry. Values and fault signatures are invented."""
from __future__ import annotations

import csv
import io
from datetime import datetime, timedelta, timezone

import numpy as np

from data import METADATA, Profile

TAGS = (
    ("feed_flow", "m3/h"), ("steam_flow", "t/h"), ("column_pressure", "kPa(g)"),
    ("column_dp", "kPa"), ("bottom_temp", "degC"), ("overhead_temp", "degC"),
    ("bottom_level", "%"), ("feed_temp", "degC"),
)
PATTERNS = {
    "reduced_heat_input": [0, -11, -1, -1, -9, -4, 2, 0],
    "hydraulic_restriction": [0, 1, 6, 12, 1, 1, 8, 0],
    "feed_disturbance": [11, 4, 1, 2, -2, 1, 3, -8],
    "overhead_temperature_excursion": [0, 1, 8, 1, 2, 10, 0, 0],
    "unknown": [1, 0, -8, -8, 8, -9, 11, 11],
}
PROFILE = Profile(name="Synthetic sour-water stripper", tags=[
    {"name": tag, "unit": unit, "flatline": 10} for tag, unit in TAGS
], alpha=.015)


def generate(split: str, *, strength: float = 1.0, seed_offset: int = 0) -> bytes:
    seed = {"train": 7186, "calibration": 3519, "test": 9618, "demo": 2991}[split]
    rng = np.random.default_rng(seed + seed_offset)
    stamp = datetime(2026, 1, {"train": 1, "calibration": 10, "test": 20, "demo": 25}[split], tzinfo=timezone.utc)
    raw = io.StringIO()
    writer = csv.writer(raw, lineterminator="\n")
    writer.writerow([*METADATA, "label", *(name for name, unit in TAGS)])
    modes = ("standard",) if split == "demo" else ("standard", "high_load")
    baseline = np.array([82, 13, 76, 15, 118, 88, 55, 78])
    scale = np.array([1.7, .31, .85, .37, .61, .71, .8, .67])
    for mode in modes:
        mode_offset = np.array([20, 4, 9, 4, 3, 2, 2, 6]) if mode == "high_load" else 0
        if split == "demo":
            episodes = ["normal", "reduced_heat_input", "unknown", "quality_test"]
        else:
            repeats = 3 if split in {"train", "calibration"} else 4
            episodes = ["normal"] * 8 + [label for label in PATTERNS if label != "unknown" for _ in range(repeats)]
            if split == "test":
                episodes += ["unknown"] * 3 + ["quality_test"] * 2
        for number, label in enumerate(episodes):
            episode = f"{split}-{mode}-{number:02}"
            disturbance = rng.normal(0, .28, len(TAGS))
            noise = rng.normal(0, .5, len(TAGS))
            amplitude = rng.uniform(.8, 1.2)
            onset = int(rng.integers(22, 35))
            for i in range(85):
                innovation = rng.normal(0, .65, len(TAGS))
                innovation[1] += innovation[0] * .48
                innovation[3] += innovation[2] * .37
                noise = .61 * noise + innovation
                live = baseline + mode_offset + scale * (noise + disturbance)
                truth = "normal"
                if label in PATTERNS and i >= onset:
                    truth = label
                    live += strength * amplitude * scale * np.array(PATTERNS[label]) * min(1, (i - onset + 1) / 7)
                values = [format(value, ".6f") for value in live]
                if label == "quality_test":
                    if 26 <= i < 30:
                        values[1] = ""
                    if 46 <= i < 59:
                        values[4] = "116.5"
                    if i == 65:
                        stamp += timedelta(minutes=10)
                writer.writerow([stamp.isoformat(), "SWS-DEMO", mode, episode, truth, *values])
                stamp += timedelta(minutes=1)
            stamp += timedelta(hours=1)
    return raw.getvalue().encode()
