"""Generate the example, fit a versioned artifact, and evaluate a locked replay."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from adapter import HistorianMapping, prepare
from data import MAX_BYTES, InputError, Profile, read_csv, split_guard
from demo import PROFILE, generate
from evaluate import Criteria, evaluate
from model import Artifact, digest, fit, score


def read(path, maximum=MAX_BYTES):
    with Path(path).open("rb") as handle:
        payload = handle.read(maximum + 1)
    if len(payload) > maximum:
        raise InputError("Input exceeds the configured file limit")
    return payload


def publish(path, value: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def json_output(path, value):
    publish(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def train(profile, training, calibration, source):
    return fit(profile, read_csv(training, profile, labeled=True),
               read_csv(calibration, profile, labeled=True), source=source,
               hashes=(digest(training), digest(calibration)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("--output", default="artifacts")
    training = commands.add_parser("train")
    for option in ("profile", "train", "calibration", "output"):
        training.add_argument("--" + option, required=True)
    training.add_argument("--source", choices=["synthetic", "site_candidate"], required=True)
    evaluation = commands.add_parser("evaluate")
    for option in ("model", "train", "calibration", "test", "output"):
        evaluation.add_argument("--" + option, required=True)
    evaluation.add_argument("--criteria")
    inference = commands.add_parser("score")
    for option in ("model", "input", "output"):
        inference.add_argument("--" + option, required=True)

    adapter = commands.add_parser("prepare")
    for option in ("profile", "mapping", "input", "output"):
        adapter.add_argument("--" + option, required=True)

    stress = commands.add_parser("stress-demo")
    stress.add_argument("--model", default="artifacts/model.json")
    stress.add_argument("--output", required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            path = Path(args.output)
            sets = {split: generate(split) for split in ("train", "calibration", "test", "demo")}
            for name, data in sets.items():
                publish(path / (name + ".csv"), data)
            json_output(path / "profile.json", PROFILE.model_dump())
            artifact = train(PROFILE, sets["train"], sets["calibration"], "synthetic")
            json_output(path / "model.json", artifact.model_dump())
            splits = [read_csv(sets[split], PROFILE, labeled=True) for split in ("train", "calibration", "test")]
            split_guard(*splits)
            report = evaluate(splits[-1], artifact)
            json_output(path / "evaluation.json", dict(report, source=artifact.source, test_hash=digest(sets["test"])))
        elif args.command == "train":
            profile = Profile.model_validate_json(read(args.profile))
            artifact = train(profile, read(args.train), read(args.calibration), args.source)
            json_output(args.output, artifact.model_dump())
        elif args.command == "evaluate":
            artifact = Artifact.model_validate_json(read(args.model))
            raw = [read(path) for path in (args.train, args.calibration, args.test)]
            if tuple(map(digest, raw[:2])) != (artifact.training_hash, artifact.calibration_hash):
                raise InputError("Training or calibration file differs from the model manifest")
            rows = [read_csv(data, artifact.profile, labeled=True) for data in raw]
            split_guard(*rows)
            criteria = Criteria.model_validate_json(read(args.criteria)) if args.criteria else None
            report = evaluate(rows[-1], artifact, criteria)
            json_output(args.output, dict(report, source=artifact.source, test_hash=digest(raw[-1])))
            if report["acceptance"]["status"] == "failed":
                return 2
        elif args.command == "stress-demo":
            artifact = Artifact.model_validate_json(read(args.model))
            if artifact.source != "synthetic" or artifact.profile != PROFILE:
                raise InputError("Stress replay requires the bundled synthetic profile and a synthetic artifact")
            cases = []
            for strength in (1.0, .65, .4, .2):
                for seed in (17, 34, 51):
                    raw = generate("test", strength=strength, seed_offset=seed)
                    rows = read_csv(raw, artifact.profile, labeled=True)
                    cases.append({"injected_strength": strength, "seed_offset": seed, "test_hash": digest(raw),
                                  **evaluate(rows, artifact)["overall"]})
            json_output(args.output, {"source": "synthetic", "cases": cases,
                                      "note": "Fixed model and thresholds. Strength is a simulation coefficient."})
        elif args.command == "prepare":
            profile = Profile.model_validate_json(read(args.profile))
            mapping = HistorianMapping.model_validate_json(read(args.mapping))
            output, report = prepare(read(args.input), profile, mapping)
            publish(args.output, output)
            print(json.dumps(report, allow_nan=False))
        else:
            artifact = Artifact.model_validate_json(read(args.model))
            rows = read_csv(read(args.input), artifact.profile)
            json_output(args.output, {"source": artifact.source, "predictions": list(score(rows, artifact))})
        return 0
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
