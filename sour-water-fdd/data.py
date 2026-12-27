"""Strict historian export contract. A bad measurement is a quality event."""
from __future__ import annotations

import csv
import io
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_BYTES = 16 * 1024 * 1024
MAX_ROWS = 50_000
KEY = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}\Z")
METADATA = ("timestamp", "unit", "mode", "episode")


class InputError(ValueError):
    """The supplied data cannot be interpreted under the configured contract."""


class Tag(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    name: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")
    unit: str = Field(min_length=1, max_length=32)
    minimum: float | None = None
    maximum: float | None = None
    flatline: int | None = Field(None, ge=3, le=120)

    @model_validator(mode="after")
    def bounds(self):
        if self.minimum is not None and self.maximum is not None and self.minimum >= self.maximum:
            raise ValueError("Minimum must be below maximum")
        return self


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=100)
    tags: list[Tag] = Field(min_length=2, max_length=24)
    cadence_seconds: int = Field(60, ge=1, le=3600)
    cadence_tolerance_seconds: int = Field(5, ge=0, le=900)
    window: int = Field(5, ge=3, le=60)
    persistence: int = Field(3, ge=1, le=30)
    recovery: int = Field(3, ge=1, le=30)
    alpha: float = Field(.01, ge=.001, le=.1)
    shrinkage: float = Field(.25, ge=.05, le=1)
    min_normal_windows: int = Field(200, ge=100)
    min_normal_episodes: int = Field(3, ge=2)
    diagnosis_margin: float = Field(.12, ge=0, le=.9)
    min_fault_episodes: int = Field(2, ge=2)

    @model_validator(mode="after")
    def verify(self):
        names = [tag.name for tag in self.tags]
        if len(names) != len(set(names)) or set(names) & {*METADATA, "label"}:
            raise ValueError("Duplicate or reserved tag name")
        if self.cadence_tolerance_seconds >= self.cadence_seconds:
            raise ValueError("Cadence tolerance must be smaller than cadence")
        return self


@dataclass(frozen=True)
class Row:
    timestamp: datetime
    unit: str
    mode: str
    episode: str
    values: tuple[float, ...]
    quality: tuple[str, ...]
    label: str | None

    @property
    def group(self):
        return (self.unit, self.mode)

    @property
    def identity(self):
        return (self.unit, self.episode)


def read_csv(payload: bytes, profile: Profile, *, labeled: bool = False) -> list[Row]:
    if not payload or len(payload) > MAX_BYTES:
        raise InputError("CSV is empty or exceeds 16 MiB")
    tags = profile.tags
    required = {*METADATA, *(tag.name for tag in tags)}
    if labeled:
        required.add("label")
    rows = []
    seen = {}
    episodes = defaultdict(set)
    active = {}
    try:
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or set(fields) - (required | {"label"}) or required - set(fields):
            raise InputError(f"Expected unique columns [{', '.join(sorted(required))}] and optional label")
        for index, fields in enumerate(reader, 2):
            if len(rows) >= MAX_ROWS:
                raise InputError("CSV exceeds 50,000 records")
            if None in fields or None in fields.values():
                raise InputError(f"Row {index} has the wrong number of fields")
            unit, mode, episode = (fields[field] for field in METADATA[1:])
            label = fields.get("label") or None
            if not all(KEY.fullmatch(v) for v in (unit, mode, episode)) or (
                label is not None and not KEY.fullmatch(label)
            ) or (labeled and label is None):
                raise InputError(f"Row {index} has an invalid unit, mode, episode, or label")
            try:
                stamp = datetime.fromisoformat(fields["timestamp"])
                if stamp.utcoffset() is None or "T" not in fields["timestamp"]:
                    raise ValueError
                stamp = stamp.astimezone(timezone.utc)
            except (ValueError, OverflowError):
                raise InputError(f"Row {index} needs an ISO 8601 timestamp with explicit timezone") from None
            if unit in seen and stamp <= seen[unit]:
                raise InputError(f"Row {index} is non-increasing for unit {unit}")
            seen[unit] = stamp
            if active.get(unit) != episode:
                if episode in episodes[unit]:
                    raise InputError(f"Row {index} reuses an earlier episode for unit {unit}")
                active[unit] = episode
                episodes[unit].add(episode)
            values, issues = [], []
            for tag in tags:
                raw = fields[tag.name]
                try:
                    value = float(raw)
                    if not math.isfinite(value) or abs(value) > 1e12:
                        raise ValueError
                    if (tag.minimum is not None and value < tag.minimum) or (
                        tag.maximum is not None and value > tag.maximum
                    ):
                        issues.append(f"{tag.name}:outside_input_range")
                except ValueError:
                    issues.append(f"{tag.name}:{'missing' if not raw.strip() else 'invalid'}")
                    value = 0.0
                values.append(value)
            rows.append(Row(stamp, unit, mode, episode, tuple(values), tuple(issues), label))
    except (UnicodeError, csv.Error) as error:
        raise InputError("Malformed UTF-8 CSV") from error
    if not rows:
        raise InputError("CSV has no telemetry rows")
    return rows


def split_guard(*splits: list[Row]):
    """Require forward-only partitions per unit with disjoint episodes."""
    latest = {}
    all_episodes = set()
    for rows in splits:
        first, last = {}, {}
        for row in rows:
            first.setdefault(row.unit, row.timestamp)
            last[row.unit] = row.timestamp
        overlap = all_episodes & {row.identity for row in rows}
        if overlap:
            raise InputError(f"Episode appears in multiple partitions: {sorted(overlap)[0]}")
        for unit, start in first.items():
            if unit in latest and start <= latest[unit]:
                raise InputError(f"Partitions overlap or are out of chronological order for {unit}")
        all_episodes.update(row.identity for row in rows)
        latest.update(last)
