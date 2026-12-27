import base64
import csv
import io
from dataclasses import replace
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from adapter import HistorianMapping, prepare
from app import create_app
from cli import json_output, main, train
from data import InputError, read_csv, split_guard
from demo import PROFILE, generate
from evaluate import Criteria, evaluate
from model import Artifact, digest, score


@pytest.fixture(scope="module")
def example():
    training, calibration, test = (generate(split) for split in ("train", "calibration", "test"))
    artifact = train(PROFILE, training, calibration, "synthetic")
    return artifact, training, calibration, test


def test_held_out_demo(example):
    artifact, t, c, h = example
    splits = [read_csv(data, PROFILE, labeled=True) for data in (t, c, h)]
    split_guard(*splits)
    report = evaluate(splits[-1], artifact)
    result = report["overall"]
    assert len(artifact.baselines) == 2
    assert result["detected_incidents"] == result["fault_incidents"] == 38
    assert result["unknown_incidents_without_named_diagnosis"] == 6
    assert result["first_named_diagnosis_accuracy_known_incidents"] == 1
    assert all(fault["abstained_at_detection"] > 0 for fault in result["faults"].values())
    assert 0 < result["false_alert_events"] < 8
    assert result["coverage"] < 1
    assert report["acceptance"]["status"] == "not_assessed"


def test_labels_do_not_affect_scoring(example):
    model, _, _, test = example
    rows = read_csv(test, PROFILE)
    assert list(score(rows[:250], model)) == list(score(
        [replace(row, label="made_up") for row in rows[:250]], model))


def test_score_is_causal_when_batch_is_extended(example):
    model = example[0]
    rows = read_csv(generate("demo"), PROFILE)
    assert list(score(rows[:102], model)) == list(score(rows, model))[:102]


@pytest.mark.parametrize("alteration", ["gap", "mode", "missing"])
def test_abstain_and_reset_window(example, alteration):
    model = example[0]
    rows = read_csv(generate("demo"), PROFILE)[:20]
    if alteration == "gap":
        rows[10:] = [replace(row, timestamp=row.timestamp + timedelta(minutes=4)) for row in rows[10:]]
    elif alteration == "mode":
        rows[10:] = [replace(row, mode="new_mode") for row in rows[10:]]
    else:
        rows[10] = replace(rows[10], quality=("steam_flow:missing",))
    predictions = list(score(rows, model))
    assert all(row["status"] == "unscored" for row in predictions[10:14])
    if alteration == "mode":
        assert all(row["reason"].startswith("unsupported") for row in predictions[10:])
    else:
        assert predictions[14 if alteration == "gap" else 15]["score"] is not None


def test_flatline_unscored_and_recovers(example):
    rows = read_csv(generate("demo"), PROFILE)[:40]
    for i in range(10, 25):
        values = list(rows[i].values)
        values[2] = 100
        rows[i] = replace(rows[i], values=tuple(values))
    result = list(score(rows, example[0]))
    assert result[19]["reason"] == "flatline: column_pressure"
    assert result[24]["status"] == "unscored"
    assert result[28]["status"] == "unscored"
    assert result[29]["score"] is not None


@pytest.mark.parametrize("mutation", ["duplicate", "timezone", "bad_shape", "invalid_label", "missing_tag"])
def test_reject_structural_errors(mutation):
    lines = list(csv.reader(io.StringIO(generate("demo").decode())))[:7]
    if mutation == "duplicate":
        lines[2][0] = lines[1][0]
    elif mutation == "timezone":
        lines[1][0] = lines[1][0][:-6]
    elif mutation == "bad_shape":
        lines[1].pop()
    elif mutation == "invalid_label":
        lines[1][4] = ""
    else:
        for row in lines:
            row.pop()
    stream = io.StringIO()
    csv.writer(stream).writerows(lines)
    with pytest.raises(InputError):
        read_csv(stream.getvalue().encode(), PROFILE, labeled=True)


def test_bad_measurement_is_not_scored(example):
    raw = generate("demo")
    lines = raw.splitlines()[:15]
    values = lines[9].split(b",")
    values[5] = b"nan"
    lines[9] = b",".join(values)
    rows = read_csv(b"\n".join(lines), PROFILE)
    assert list(score(rows, example[0]))[8]["reason"] == "feed_flow:invalid"


@pytest.mark.parametrize("violation", ["same_episode", "reversed_time"])
def test_split_guard(example, violation):
    _, training, cal, _ = example
    past = read_csv(training, PROFILE)
    future = read_csv(cal, PROFILE)
    candidates = past if violation == "same_episode" else [
        replace(row, episode="shifted-" + row.episode) for row in past
    ]
    with pytest.raises(InputError):
        split_guard(future, candidates) if violation == "reversed_time" else split_guard(past, candidates)


def test_insufficient_support_cannot_train(example):
    _, training, cal, _ = example
    # Both fragments contain a single independent episode.
    with pytest.raises(InputError, match="No unit/mode"):
        train(PROFILE, b"\n".join(training.splitlines()[:25]), b"\n".join(cal.splitlines()[:25]), "synthetic")


def test_corrupt_model_rejected(example):
    model = example[0].model_dump()
    model["baselines"][0]["precision"][0][0] = -1
    with pytest.raises(ValueError, match="positive definite"):
        Artifact.model_validate(model)


def test_numeric_gate_reports_failures(example):
    criteria = Criteria(
        minimum_coverage=1, minimum_incident_recall=1, minimum_first_named_diagnosis_accuracy=1,
        maximum_false_alert_events_per_24_hours=0, maximum_detected_latency_seconds=150,
        maximum_named_diagnosis_latency_seconds=180, minimum_normal_hours_per_mode=24,
        minimum_unknown_incidents_per_mode=5, minimum_unknown_abstention=1,
        minimum_incidents_per_fault_per_mode=5, required_faults=["reduced_heat_input"],
        required_modes={"SWS-DEMO": ["standard", "high_load", "absent"]},
    )
    report = evaluate(read_csv(example[3], PROFILE, labeled=True), example[0], criteria)
    assert report["acceptance"]["status"] == "failed"
    assert "SWS-DEMO/absent: no evaluation data" in report["acceptance"]["failures"]


def test_cli_roundtrip_and_lineage(tmp_path):
    target = tmp_path / "generated"
    assert main(["demo", "--output", str(target)]) == 0
    assert main(["score", "--model", str(target / "model.json"),
                 "--input", str(target / "demo.csv"), "--output", str(target / "pred.json")]) == 0
    args = ["evaluate", "--model", str(target / "model.json"), "--train", str(target / "train.csv"),
            "--calibration", str(target / "calibration.csv"), "--test", str(target / "test.csv"),
            "--output", str(target / "result.json")]
    assert main(args) == 0
    (target / "train.csv").write_bytes(b"\n")
    assert main(args) == 1


def test_api_demo_and_synthetic_gate():
    app = create_app(allowed_hosts=["testserver"])
    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"status": "ready"}
        assert client.get("/").status_code == 200
        report = client.get("/api/v1/demo")
        assert report.status_code == 200 and report.json()["counts"]["alert"] > 0
        assert report.headers["cache-control"] == "no-store"
        assert client.get("/api/v1/demo/evaluation").json()["source"] == "synthetic"
        assert client.post("/api/v1/replay", content=generate("demo"),
                           headers={"content-type": "text/csv"}).status_code == 409
        assert client.post("/api/v1/replay?synthetic_replay=true", content=b"bad",
                           headers={"content-type": "text/csv"}).status_code == 422


def test_api_site_candidate_with_auth(example, tmp_path):
    path = tmp_path / "model.json"
    candidate = example[0].model_copy(update={"source": "site_candidate"})
    json_output(path, candidate.model_dump())
    password = "example-long-secret"
    app = create_app(model_path=path, password=password, allowed_hosts=["testserver"])
    with TestClient(app) as client:
        assert client.get("/api/v1/model").status_code == 401
        token = base64.b64encode(("review:" + password).encode()).decode()
        headers = {"authorization": "Basic " + token, "content-type": "text/csv"}
        assert client.get("/api/v1/demo", headers=headers).status_code == 404
        assert client.get("/api/v1/model", headers=headers).json()["source"] == "site_candidate"
        response = client.post("/api/v1/replay", content=generate("demo"), headers=headers)
        assert response.status_code == 200
        assert response.json()["model_version"] == digest(path.read_bytes())
        assert len(response.json()["rows"]) == 340
        assert client.post("/api/v1/replay", content=b"bad",
                           headers=headers | {"content-type": "application/json"}).status_code == 415


def test_reject_public_host_without_password():
    with pytest.raises(RuntimeError, match="Nonlocal"):
        create_app(password="", allowed_hosts=["example.org"])


def test_historian_mapping_uses_units_and_quality():
    profile = PROFILE.model_copy(update={"tags": PROFILE.tags[:2]})
    mapping = HistorianMapping(
        timestamp="UTC", unit="Asset", mode="Regime", episode="Campaign", label="Truth",
        tags={
            "feed_flow": {"column": "FT1", "source_unit": "m3/h", "quality_column": "FT1 status",
                          "accepted_quality": ["Good"]},
            "steam_flow": {"column": "FT2", "source_unit": "kg/h", "scale": .001},
        },
    )
    source = b"UTC,Asset,Regime,Campaign,Truth,FT1,FT2,FT1 status,ignored\n2026-01-01T03:00:00Z,A,base,episode-1,normal,82,13000,Bad,42\n"
    output, report = prepare(source, profile, mapping)
    row = read_csv(output, profile, labeled=True)[0]
    assert row.quality == ("feed_flow:missing",)
    assert row.values[1] == 13
    assert report["measurements_rejected_by_historian_quality"] == 1
    mapping.tags["steam_flow"].scale = 1
    with pytest.raises(InputError, match="units"):
        prepare(source, profile, mapping)
