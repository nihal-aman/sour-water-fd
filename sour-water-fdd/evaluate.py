"""Replay metrics with full denominators and explicit acceptance criteria."""
from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median

from pydantic import BaseModel, ConfigDict, Field, model_validator

from data import Row
from model import NORMAL, UNKNOWN, Artifact, score


def ratio(a, b):
    return round(a / b, 6) if b else None


def summarize(rows: list[Row], predictions: list[dict], cadence: int):
    statuses = Counter()
    incident_stats = defaultdict(Counter)
    matrix = defaultdict(Counter)
    notifications = 0
    normal_samples = normal_alerts = 0
    last = {}
    current = {}
    delays, diagnosis_delays = [], []

    def close(event):
        if event:
            record = incident_stats[event["label"]]
            record["incidents"] += 1
            if event["detected"]:
                record["detected"] += 1
                delays.append(event["delay"])
                if event["initial_diagnosis"] == UNKNOWN:
                    record["abstained_at_detection"] += 1
                named = event.get("first_named_diagnosis")
                if named:
                    diagnosis_delays.append(event["diagnosis_delay"])
                    if named == event["label"]:
                        record["correct_first_named_diagnosis"] += 1
                    else:
                        record["incorrect_first_named_diagnosis"] += 1
                else:
                    record["no_named_diagnosis"] += 1
                matrix[event["label"]][named or UNKNOWN] += 1
            else:
                matrix[event["label"]]["missed"] += 1

    for row, result in zip(rows, predictions, strict=True):
        flagged = result["status"] == "alert"
        statuses[result["status"]] += 1
        context = (row.episode, row.mode, row.label)
        previous, was_alert = last.get(row.unit, (None, False))
        if previous != context:
            close(current.pop(row.unit, None))
            if row.label != NORMAL:
                current[row.unit] = dict(label=row.label, onset=row.timestamp, detected=False)
        last[row.unit] = (context, flagged)
        if row.label == NORMAL:
            normal_samples += 1
            normal_alerts += int(flagged)
            notifications += int(flagged and (not was_alert or previous != context))
        elif flagged:
            event = current[row.unit]
            if not event["detected"]:
                event.update(detected=True, initial_diagnosis=result["diagnosis"],
                             delay=(row.timestamp - event["onset"]).total_seconds())
            if result["diagnosis"] != UNKNOWN and "first_named_diagnosis" not in event:
                event.update(first_named_diagnosis=result["diagnosis"],
                             diagnosis_delay=(row.timestamp - event["onset"]).total_seconds())
    for event in current.values():
        close(event)
    total = sum(value["incidents"] for value in incident_stats.values())
    detected = sum(value["detected"] for value in incident_stats.values())
    normal_hours = normal_samples * cadence / 3600
    known = sum(value["incidents"] for key, value in incident_stats.items() if key != UNKNOWN)
    matches = sum(value["correct_first_named_diagnosis"] for value in incident_stats.values())
    return {
        "samples": len(rows), "coverage": ratio(len(rows) - statuses["unscored"], len(rows)),
        "statuses": dict(statuses), "normal_labeled_samples": normal_samples,
        "nominal_normal_hours": round(normal_hours, 6),
        "normal_alert_fraction": ratio(normal_alerts, normal_samples),
        "false_alert_events": notifications,
        "false_alert_events_per_24_normal_hours": ratio(notifications * 24, normal_hours),
        "detected_incidents": detected, "fault_incidents": total,
        "incident_recall": ratio(detected, total),
        "first_named_diagnosis_accuracy_known_incidents": ratio(matches, known),
        "first_named_diagnosis_latency_seconds_median": median(diagnosis_delays) if diagnosis_delays else None,
        "first_named_diagnosis_latency_seconds_max": max(diagnosis_delays) if diagnosis_delays else None,
        "unknown_incidents_without_named_diagnosis": incident_stats.get(UNKNOWN, {}).get("no_named_diagnosis", 0),
        "detected_latency_seconds_median": median(delays) if delays else None,
        "detected_latency_seconds_max": max(delays) if delays else None,
        "faults": {key: dict(incidents=v["incidents"], detected=v["detected"],
                             correct_first_named_diagnosis=v["correct_first_named_diagnosis"],
                             incorrect_first_named_diagnosis=v["incorrect_first_named_diagnosis"],
                             abstained_at_detection=v["abstained_at_detection"],
                             no_named_diagnosis=v["no_named_diagnosis"])
                   for key, v in sorted(incident_stats.items())},
        "incident_confusion": {key: dict(v) for key, v in sorted(matrix.items())},
    }


class Criteria(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    minimum_coverage: float = Field(ge=0, le=1)
    minimum_incident_recall: float = Field(ge=0, le=1)
    minimum_first_named_diagnosis_accuracy: float = Field(ge=0, le=1)
    maximum_false_alert_events_per_24_hours: float = Field(ge=0)
    maximum_detected_latency_seconds: float = Field(gt=0)
    maximum_named_diagnosis_latency_seconds: float = Field(gt=0)
    minimum_unknown_incidents_per_mode: int = Field(ge=1)
    minimum_unknown_abstention: float = Field(ge=0, le=1)
    minimum_normal_hours_per_mode: float = Field(gt=0)
    minimum_incidents_per_fault_per_mode: int = Field(ge=1)
    required_faults: list[str] = Field(min_length=1)
    required_modes: dict[str, list[str]] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_requirements(self):
        if any(not modes or len(modes) != len(set(modes)) for modes in self.required_modes.values()):
            raise ValueError("Specify distinct required modes for each unit")
        if set(self.required_faults) & {NORMAL, UNKNOWN, ""} or len(set(self.required_faults)) != len(self.required_faults):
            raise ValueError("Required faults must be distinct known labels")
        return self


def evaluate(rows: list[Row], artifact: Artifact, criteria: Criteria | None = None):
    predictions = list(score(rows, artifact))
    grouped = defaultdict(list)
    for row, prediction in zip(rows, predictions, strict=True):
        grouped[row.group].append((row, prediction))
    cadence = artifact.profile.cadence_seconds
    result = {
        "overall": summarize(rows, predictions, cadence),
        "by_unit_mode": {f"{unit}/{mode}": summarize(list(r), list(p), cadence)
                         for (unit, mode), pairs in grouped.items() for r, p in (zip(*pairs),)},
    }
    failures = []
    if criteria:
        for unit, modes in criteria.required_modes.items():
            for mode in modes:
                key = f"{unit}/{mode}"
                group = result["by_unit_mode"].get(key)
                if group is None:
                    failures.append(f"{key}: no evaluation data")
                    continue
                for field, limit, minimum in (
                    ("coverage", criteria.minimum_coverage, True),
                    ("incident_recall", criteria.minimum_incident_recall, True),
                    ("first_named_diagnosis_accuracy_known_incidents", criteria.minimum_first_named_diagnosis_accuracy, True),
                    ("false_alert_events_per_24_normal_hours", criteria.maximum_false_alert_events_per_24_hours, False),
                    ("detected_latency_seconds_max", criteria.maximum_detected_latency_seconds, False),
                    ("first_named_diagnosis_latency_seconds_max", criteria.maximum_named_diagnosis_latency_seconds, False),
                    ("nominal_normal_hours", criteria.minimum_normal_hours_per_mode, True),
                ):
                    observed = group[field]
                    if observed is None or (observed < limit if minimum else observed > limit):
                        failures.append(f"{key}: {field} is {observed}, required {'≥' if minimum else '≤'} {limit}")
                unknown_support = group["faults"].get(UNKNOWN, {}).get("incidents", 0)
                unknown_abstention = ratio(group["unknown_incidents_without_named_diagnosis"], unknown_support)
                if unknown_support < criteria.minimum_unknown_incidents_per_mode:
                    failures.append(f"{key}: insufficient held-out unknown incidents ({unknown_support})")
                if unknown_abstention is None or unknown_abstention < criteria.minimum_unknown_abstention:
                    failures.append(f"{key}: detected unknown-incident abstention is {unknown_abstention}")
                for fault in criteria.required_faults:
                    outcomes = group["faults"].get(fault, {})
                    support = outcomes.get("incidents", 0)
                    if support < criteria.minimum_incidents_per_fault_per_mode:
                        failures.append(f"{key}/{fault}: insufficient held-out incidents ({support})")
                        continue
                    recall = ratio(outcomes["detected"], support)
                    accuracy = ratio(outcomes["correct_first_named_diagnosis"], support)
                    if recall < criteria.minimum_incident_recall:
                        failures.append(f"{key}/{fault}: incident recall is {recall}")
                    if accuracy < criteria.minimum_first_named_diagnosis_accuracy:
                        failures.append(f"{key}/{fault}: first named diagnosis accuracy is {accuracy}")
    result["acceptance"] = {
        "status": "not_assessed" if criteria is None else "failed" if failures else "passed_numeric_criteria",
        "failures": failures,
        "scope": "Offline replay only. Independent engineering acceptance is separate.",
    }
    return result
