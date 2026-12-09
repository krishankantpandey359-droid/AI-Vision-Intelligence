"""Model and dataset artifact fingerprints for reproducible AI Vision runs."""
from __future__ import annotations

import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy
import pandas
import sklearn


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of the exact file bytes."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_model_provenance(
    *,
    model_path: str | Path,
    dataset_paths: dict[str, str | Path],
    artifact_role: str,
    training_status: str,
    training_script: str | None = None,
    training_parameters: dict[str, Any] | None = None,
    code_revision: str | None = None,
) -> dict[str, Any]:
    """Build evidence for a model artifact without inferring missing history."""
    model_file = Path(model_path)
    if not model_file.is_file():
        raise FileNotFoundError(f"Model artifact not found: {model_file}")
    if artifact_role not in {"committed_model", "retrained_model"}:
        raise ValueError("artifact_role must be committed_model or retrained_model")
    if training_status not in {
        "historical_training_provenance_unavailable",
        "trained_in_this_run",
    }:
        raise ValueError("Unsupported training_status")
    if training_status == "trained_in_this_run" and not training_script:
        raise ValueError("training_script is required for a model trained in this run")
    if training_status == "historical_training_provenance_unavailable":
        training_script = None
        training_parameters = None
        training_code_revision = None
    else:
        training_code_revision = code_revision or os.getenv("GITHUB_SHA")

    datasets: dict[str, dict[str, Any]] = {}
    for label, dataset_path in sorted(dataset_paths.items()):
        path = Path(dataset_path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        datasets[label] = {
            "file_name": path.name,
            "file_size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }

    now = datetime.now(timezone.utc).isoformat()
    return {
        "artifact_role": artifact_role,
        "recorded_at_utc": now,
        "evaluation_code_revision": os.getenv("GITHUB_SHA"),
        "model_artifact": {
            "file_name": model_file.name,
            "file_size_bytes": model_file.stat().st_size,
            "sha256": sha256_file(model_file),
            "integrity_checked_at_utc": now,
        },
        "training": {
            "status": training_status,
            "script": training_script,
            "parameters": training_parameters,
            "code_revision": training_code_revision,
        },
        "datasets": datasets,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "limitations": (
            "SHA-256 fingerprints identify exact file bytes. They do not reconstruct "
            "historical training events, participant identity, dataset ownership, "
            "licence, or real-world model performance."
        ),
    }


def write_model_provenance(output_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Write a machine-readable provenance sidecar next to evaluation outputs."""
    record = build_model_provenance(**kwargs)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return record
