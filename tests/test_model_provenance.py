from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model_provenance import (
    build_model_provenance,
    sha256_file,
    write_model_provenance,
)


def test_sha256_file_matches_standard_digest(tmp_path):
    target = tmp_path / "artifact.bin"
    target.write_bytes(b"model-bytes")
    assert sha256_file(target) == hashlib.sha256(b"model-bytes").hexdigest()


def test_committed_model_provenance_does_not_invent_training_history(tmp_path, monkeypatch):
    model = tmp_path / "gesture.pkl"
    dataset = tmp_path / "features.csv"
    model.write_bytes(b"historical-model")
    dataset.write_text("x,label\n0,fist\n", encoding="utf-8")

    monkeypatch.setenv("GITHUB_SHA", "test-evaluation-sha")
    record = build_model_provenance(
        model_path=model,
        dataset_paths={"engineered_features": dataset},
        artifact_role="committed_model",
        training_status="historical_training_provenance_unavailable",
        training_script="do-not-use-this",
        training_parameters={"n_estimators": 999},
    )

    assert record["training"]["script"] is None
    assert record["training"]["parameters"] is None
    assert record["training"]["code_revision"] is None
    assert record["evaluation_code_revision"] == "test-evaluation-sha"
    assert record["model_artifact"]["sha256"] == hashlib.sha256(b"historical-model").hexdigest()
    assert record["datasets"]["engineered_features"]["sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()


def test_retrained_model_provenance_requires_and_records_training_details(tmp_path):
    model = tmp_path / "gesture.pkl"
    dataset = tmp_path / "features.csv"
    output = tmp_path / "metadata" / "model_provenance.json"
    model.write_bytes(b"new-model")
    dataset.write_text("x,label\n0,fist\n", encoding="utf-8")

    record = write_model_provenance(
        output,
        model_path=model,
        dataset_paths={"engineered_features": dataset},
        artifact_role="retrained_model",
        training_status="trained_in_this_run",
        training_script="src/save_model.py",
        training_parameters={"n_estimators": 200, "random_state": 42},
        code_revision="abc123",
    )

    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved == record
    assert saved["training"]["script"] == "src/save_model.py"
    assert saved["training"]["parameters"] == {"n_estimators": 200, "random_state": 42}
    assert saved["training"]["code_revision"] == "abc123"


@pytest.mark.parametrize(
    "role,status,script",
    [
        ("unknown_role", "trained_in_this_run", "train.py"),
        ("committed_model", "unknown_status", None),
        ("retrained_model", "trained_in_this_run", None),
    ],
)
def test_provenance_rejects_incomplete_or_invalid_training_fields(tmp_path, role, status, script):
    model = tmp_path / "model.pkl"
    dataset = tmp_path / "features.csv"
    model.write_bytes(b"x")
    dataset.write_text("x\n1\n", encoding="utf-8")

    with pytest.raises(ValueError):
        build_model_provenance(
            model_path=model,
            dataset_paths={"features": dataset},
            artifact_role=role,
            training_status=status,
            training_script=script,
        )


def test_provenance_rejects_missing_model_or_dataset(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_model_provenance(
            model_path=tmp_path / "missing.pkl",
            dataset_paths={},
            artifact_role="committed_model",
            training_status="historical_training_provenance_unavailable",
        )
