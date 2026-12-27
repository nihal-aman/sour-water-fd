"""Per-unit, per-mode residual monitoring and conservative fault matching."""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from data import InputError, Profile, Row, split_guard

NORMAL = "normal"
UNKNOWN = "unknown"
EPS = 1e-10


class Signature(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    label: str
    center: list[float]
    radius: float = Field(gt=0)
    training_episodes: int = Field(ge=2)
    calibration_episodes: int = Field(ge=2)


class Baseline(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    unit: str
    mode: str
    center: list[float]
    scale: list[float]
    precision: list[list[float]]
    threshold: float = Field(gt=0)
    train_windows: int = Field(gt=0)
    calibration_windows: int = Field(gt=0)
    signatures: list[Signature]


class Artifact(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    format_version: Literal[1] = 1
    source: Literal["synthetic", "site_candidate"]
    profile: Profile
    baselines: list[Baseline] = Field(min_length=1, max_length=160)
    training_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    calibration_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def verify(self):
        n = 2 * len(self.profile.tags)
        groups = set()
        for base in self.baselines:
            group = (base.unit, base.mode)
            if group in groups or len(base.center) != n or len(base.scale) != n or any(v <= 0 for v in base.scale):
                raise ValueError("Duplicate group or invalid feature dimensions")
            groups.add(group)
            if len(base.precision) != n or any(len(line) != n for line in base.precision):
                raise ValueError("Invalid precision matrix dimensions")
            precision = np.array(base.precision)
            if not np.allclose(precision, precision.T, rtol=1e-7, atol=1e-9):
                raise ValueError("Precision matrix must be symmetric")
            try:
                np.linalg.cholesky(precision)
            except np.linalg.LinAlgError as error:
                raise ValueError("Precision matrix must be positive definite") from error
            names = {signature.label for signature in base.signatures}
            if names & {NORMAL, UNKNOWN} or len(names) != len(base.signatures) or any(
                len(signature.center) != n for signature in base.signatures
            ):
                raise ValueError("Invalid signature labels or dimensions")
        return self


@dataclass(frozen=True)
class Observation:
    row: Row
    feature: np.ndarray | None
    reason: str | None


def features(rows: list[Row], profile: Profile):
    histories = {}
    previous = {}
    flat_runs = {}
    for row in rows:
        history = histories.setdefault(row.unit, deque(maxlen=profile.window))
        prior = previous.get(row.unit)
        previous[row.unit] = row
        discontinuity = False
        if prior:
            interval = (row.timestamp - prior.timestamp).total_seconds()
            discontinuity = (
                (row.mode, row.episode) != (prior.mode, prior.episode)
                or abs(interval - profile.cadence_seconds) > profile.cadence_tolerance_seconds
            )
        if discontinuity or row.quality:
            history.clear()
            flat_runs.pop(row.unit, None)
        if row.quality:
            yield Observation(row, None, ", ".join(row.quality))
            continue
        runs = flat_runs.setdefault(row.unit, [1] * len(profile.tags))
        if prior and not prior.quality and not discontinuity:
            runs[:] = [count + 1 if value == old else 1 for count, value, old in zip(runs, row.values, prior.values)]
        stale = [
            tag.name for tag, count in zip(profile.tags, runs)
            if tag.flatline is not None and count >= tag.flatline
        ]
        if stale:
            history.clear()
            yield Observation(row, None, "flatline: " + ", ".join(stale))
            continue
        history.append(row.values)
        if len(history) < profile.window:
            yield Observation(row, None, "cadence_or_mode_change" if discontinuity else "window_warmup")
            continue
        values = np.array(history)
        third = max(1, profile.window // 3)
        feature = np.r_[values.mean(axis=0), values[-third:].mean(axis=0) - values[:third].mean(axis=0)]
        yield Observation(row, feature, None)


def clean_training_features(rows, profile):
    """Keep features only when every input sample in the window has the same label."""
    labels = {}
    for observation in features(rows, profile):
        row = observation.row
        history = labels.setdefault(row.unit, deque(maxlen=profile.window))
        if observation.feature is None and observation.reason != "window_warmup":
            history.clear()
        history.append(row.label)
        if observation.feature is not None and len(history) == profile.window and len(set(history)) == 1:
            yield observation


def quantile(values, alpha: float) -> float:
    """Upper empirical order statistic from an independent calibration partition."""
    values = np.sort(np.asarray(values))
    rank = min(len(values), math.ceil((len(values) + 1) * (1 - alpha)))
    return max(EPS, float(values[rank - 1]))


def by_group(observations):
    result = defaultdict(lambda: defaultdict(list))
    for observation in observations:
        result[observation.row.group][observation.row.label].append(observation)
    return result


def vectors(observations):
    return np.array([observation.feature for observation in observations])


def episode_count(observations):
    return len({observation.row.episode for observation in observations})


def fit(profile: Profile, training: list[Row], calibration: list[Row], *,
        source: Literal["synthetic", "site_candidate"], hashes: tuple[str, str]) -> Artifact:
    split_guard(training, calibration)
    train = by_group(clean_training_features(training, profile))
    cal = by_group(clean_training_features(calibration, profile))
    baselines, notes = [], []
    for group in sorted({row.group for row in training} | {row.group for row in calibration}):
        normals = train[group].get(NORMAL, [])
        checks = cal[group].get(NORMAL, [])
        minimum = max(profile.min_normal_windows, math.ceil(1 / profile.alpha))
        if any(len(part) < minimum or episode_count(part) < profile.min_normal_episodes
               for part in (normals, checks)):
            notes.append(f"{group[0]}/{group[1]} omitted: insufficient normal training or calibration support")
            continue
        x = vectors(normals)
        center = np.median(x, axis=0)
        mad = 1.4826 * np.median(np.abs(x - center), axis=0)
        floor = np.maximum(1e-8, np.abs(center) * .0001)
        scale = np.maximum(np.maximum(mad, np.std(x, axis=0) * .1), floor)
        z = (x - center) / scale
        bounded = np.clip(z, -6, 6)
        covariance = bounded.T @ bounded / len(bounded)
        covariance = (1 - profile.shrinkage) * covariance + profile.shrinkage * np.eye(z.shape[1])
        precision = np.linalg.solve(covariance, np.eye(z.shape[1]))
        precision = (precision + precision.T) / 2
        room = (vectors(checks) - center) / scale
        threshold = quantile(np.einsum("ij,jk,ik->i", room, precision, room), profile.alpha)
        signatures = []
        for label, examples in sorted(train[group].items()):
            if label in {NORMAL, UNKNOWN, None}:
                continue
            validation = cal[group].get(label, [])
            if min(episode_count(examples), episode_count(validation)) < profile.min_fault_episodes:
                notes.append(f"{group[0]}/{group[1]}/{label} omitted: insufficient labeled episode support")
                continue
            by_episode = defaultdict(list)
            for observation in examples:
                by_episode[observation.row.episode].append((observation.feature - center) / scale)
            prototype = np.median([np.median(values, axis=0) for values in by_episode.values()], axis=0)
            holdout = (vectors(validation) - center) / scale
            distance = np.linalg.norm(holdout - prototype, axis=1) / math.sqrt(len(prototype))
            signatures.append(Signature(label=label, center=prototype.tolist(),
                                        radius=quantile(distance, .05),
                                        training_episodes=episode_count(examples),
                                        calibration_episodes=episode_count(validation)))
        baselines.append(Baseline(unit=group[0], mode=group[1], center=center.tolist(),
                                  scale=scale.tolist(), precision=precision.tolist(), threshold=threshold,
                                  train_windows=len(normals), calibration_windows=len(checks),
                                  signatures=signatures))
    if not baselines:
        raise InputError("No unit/mode has enough independent normal training and calibration telemetry")
    return Artifact(source=source, profile=profile, baselines=baselines, notes=notes,
                    training_hash=hashes[0], calibration_hash=hashes[1])


def digest(payload: bytes):
    return hashlib.sha256(payload).hexdigest()


def diagnosis(z, signatures, min_margin):
    if not signatures:
        return UNKNOWN, []
    distances = sorted(
        (float(np.linalg.norm(z - signature.center) / math.sqrt(len(z))), signature.label, signature.radius)
        for signature in signatures
    )
    best, label, radius = distances[0]
    margin = (distances[1][0] - best) / (distances[1][0] + EPS) if len(distances) > 1 else 1
    candidates = [
        {"label": name, "distance": round(distance, 5), "within_profile": distance <= limit}
        for distance, name, limit in distances[:3]
    ]
    return (label if best <= radius and margin >= min_margin else UNKNOWN), candidates


def score(rows: list[Row], artifact: Artifact):
    profile = artifact.profile
    baselines = {
        (base.unit, base.mode): (base, np.array(base.center), np.array(base.scale), np.array(base.precision))
        for base in artifact.baselines
    }
    counters = {}
    for observation in features(rows, profile):
        row = observation.row
        result = {
            "timestamp": row.timestamp.isoformat(), "unit": row.unit, "mode": row.mode,
            "episode": row.episode, "status": "unscored", "reason": observation.reason,
            "score": None, "threshold": None, "diagnosis": None, "evidence": [], "candidates": [],
        }
        if row.group not in baselines or observation.feature is None:
            counters.pop(row.unit, None)
            if row.group not in baselines:
                result["reason"] = "unsupported_unit_or_mode" + (f"; {observation.reason}" if observation.reason else "")
            yield result
            continue
        base, center, scale, precision = baselines[row.group]
        z = (observation.feature - center) / scale
        distance = max(0.0, float(z @ precision @ z))
        breached = distance > base.threshold
        high, low, active = counters.get(row.unit, (0, 0, False))
        high, low = (high + 1, 0) if breached else (0, low + 1)
        active = (active or high >= profile.persistence) and low < profile.recovery
        counters[row.unit] = (high, low, active)
        result.update(score=distance, threshold=base.threshold,
                      status="alert" if active else "watch" if breached else "within_baseline",
                      reason="recovering" if active and not breached else None)
        if active or breached:
            count = len(profile.tags)
            top = np.argsort(-np.abs(z))[:4]
            result["evidence"] = [
                {"tag": profile.tags[int(i) % count].name,
                 "feature": "window_mean" if i < count else "window_change",
                 "deviation": round(float(z[i]), 4)} for i in top
            ]
        if active:
            name, candidates = diagnosis(z, base.signatures, profile.diagnosis_margin) if breached else (UNKNOWN, [])
            result.update(diagnosis=name, candidates=candidates)
        yield result
