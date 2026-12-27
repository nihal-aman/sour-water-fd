"""Map a reviewed wide historian export into the strict telemetry contract."""
from __future__ import annotations

import csv
import io
import math

from pydantic import BaseModel, ConfigDict, Field, model_validator

from data import METADATA, MAX_BYTES, MAX_ROWS, InputError, Profile, read_csv


class MeasurementMapping(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    column: str = Field(min_length=1)
    source_unit: str = Field(min_length=1)
    scale: float = 1
    offset: float = 0
    quality_column: str | None = None
    accepted_quality: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check(self):
        if self.scale == 0 or bool(self.quality_column) != bool(self.accepted_quality):
            raise ValueError("Scale must be nonzero. Configure both quality column and accepted values.")
        return self


class HistorianMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timestamp: str
    unit: str
    mode: str
    episode: str
    label: str | None = None
    tags: dict[str, MeasurementMapping]


def prepare(payload: bytes, profile: Profile, mapping: HistorianMapping):
    if set(mapping.tags) != {tag.name for tag in profile.tags}:
        raise InputError("Map every profile tag exactly once")
    for tag in profile.tags:
        entry = mapping.tags[tag.name]
        if entry.source_unit != tag.unit and (entry.scale, entry.offset) == (1, 0):
            raise InputError(f"{tag.name} has different units without an explicit conversion")
    source_fields = {key: getattr(mapping, key) for key in METADATA}
    if mapping.label:
        source_fields["label"] = mapping.label
    expected = set(source_fields.values()) | {tag.column for tag in mapping.tags.values()}
    expected |= {tag.quality_column for tag in mapping.tags.values() if tag.quality_column}
    target = io.StringIO()
    writer = csv.writer(target, lineterminator="\n")
    writer.writerow([*source_fields, *(tag.name for tag in profile.tags)])
    quality_rejected = 0
    try:
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or not expected.issubset(header):
            raise InputError("Historian headers are duplicated or required columns are missing")
        for index, row in enumerate(reader, 1):
            if index > MAX_ROWS:
                raise InputError("Historian export exceeds 50,000 rows")
            if None in row or None in row.values():
                raise InputError(f"Historian row {index + 1} has the wrong number of fields")
            values = []
            for tag in profile.tags:
                rule = mapping.tags[tag.name]
                if rule.quality_column and row[rule.quality_column] not in rule.accepted_quality:
                    quality_rejected += 1
                    values.append("")
                    continue
                value = row[rule.column]
                try:
                    if value.strip():
                        converted = float(value) * rule.scale + rule.offset
                        value = repr(converted) if math.isfinite(converted) else "invalid"
                except ValueError:
                    value = "invalid"
                values.append(value)
            writer.writerow([*(row[column] for column in source_fields.values()), *values])
    except (UnicodeError, csv.Error) as error:
        raise InputError("Malformed historian CSV") from error
    output = target.getvalue().encode()
    if len(output) > MAX_BYTES:
        raise InputError("Mapped telemetry exceeds 16 MiB")
    checked = read_csv(output, profile, labeled=bool(mapping.label))
    return output, {
        "rows": len(checked), "samples_with_input_quality_issues": sum(bool(row.quality) for row in checked),
        "measurements_rejected_by_historian_quality": quality_rejected,
    }
