"""Cloud-only classifier experiment on Nogueira's published SWTU split."""
from __future__ import annotations

from io import BytesIO
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

REVISION = "587fc83a856e1100fe4e13da6e9ab8cab168bd2e"
REPO = "https://github.com/nogueira-ju/SWTU_FDD"
RAW = f"https://raw.githubusercontent.com/nogueira-ju/SWTU_FDD/{REVISION}"
LABELS = list(range(7))


def read_split(split, expected):
    with urlopen(f"{RAW}/SWTU_FDD_standardized_{split}_data.txt", timeout=120) as response:
        payload = response.read(30_000_000)
    frame = pd.read_csv(BytesIO(payload), sep=r"\s+")
    if frame.shape != (expected, 27) or frame.columns[-1] != "CLASS":
        raise ValueError(f"Unexpected schema for {split}")
    if not np.isfinite(frame.to_numpy()).all() or sorted(frame.CLASS.unique()) != LABELS:
        raise ValueError(f"Invalid values or incomplete classes in {split}")
    return frame, hashlib.sha256(payload).hexdigest()


def compact(tree):
    t = tree.tree_
    result = []
    for i, left in enumerate(t.children_left):
        if left < 0:
            count = t.value[i, 0].astype(float)
            result.append([round(float(p), 6) for p in count / count.sum()])
        else:
            result.append([int(t.feature[i]), float(t.threshold[i]), int(left), int(t.children_right[i])])
    return result


def run(output):
    train, train_digest = read_split("train", 37_519)
    test, test_digest = read_split("test", 22_525)
    columns = list(train.columns[:-1])
    if list(test.columns[:-1]) != columns:
        raise ValueError("Train and test columns differ")
    y = test.CLASS.astype(int).to_numpy()
    model = ExtraTreesClassifier(
        n_estimators=40, max_depth=10, min_samples_leaf=7, class_weight="balanced",
        random_state=425, n_jobs=2,
    )
    model.fit(train[columns], train.CLASS.astype(int))
    predictions = model.predict(test[columns])
    trees = [compact(tree) for tree in model.estimators_]
    report = {
        "source": REPO, "commit": REVISION, "license": "CC0-1.0", "dataset_kind": "Aspen simulation",
        "train_rows": len(train), "test_rows": len(test),
        "train_sha256": train_digest, "test_sha256": test_digest,
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, labels=LABELS, average="macro")),
        "classes": classification_report(y, predictions, labels=LABELS, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y, predictions, labels=LABELS).tolist(),
    }
    output.mkdir(parents=True, exist_ok=True)
    artifact = dict(format=1, columns=columns, labels=LABELS, trees=trees, benchmark=report)
    (output / "swtu-classifier.json").write_text(json.dumps(artifact, separators=(",", ":"), allow_nan=False))
    (output / "swtu-benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Held-out simulation rows: {len(test):,}")
    print(f"Accuracy: {report['accuracy']:.2%} · Macro F1: {report['macro_f1']:.3f}")


if __name__ == "__main__":
    run(Path("/kaggle/working/swtu-results"))
