from pathlib import Path
import sys

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dashboard.prediction_log import REQUIRED_COLUMNS, load_prediction_log
from prediction_logging import ensure_prediction_log


def test_missing_log_returns_empty_state(tmp_path: Path):
    records, status = load_prediction_log(tmp_path / "predictions.csv")

    assert status == "missing"
    assert records.empty
    assert tuple(records.columns) == REQUIRED_COLUMNS


def test_zero_byte_log_returns_empty_state(tmp_path: Path):
    path = tmp_path / "predictions.csv"
    path.write_text("", encoding="utf-8")

    records, status = load_prediction_log(path)

    assert status == "empty"
    assert records.empty
    assert tuple(records.columns) == REQUIRED_COLUMNS


def test_header_only_log_returns_empty_state(tmp_path: Path):
    path = tmp_path / "predictions.csv"
    path.write_text("timestamp,gesture,confidence\n", encoding="utf-8")

    records, status = load_prediction_log(path)

    assert status == "empty"
    assert records.empty
    assert tuple(records.columns) == REQUIRED_COLUMNS


def test_populated_log_is_loaded(tmp_path: Path):
    path = tmp_path / "predictions.csv"
    path.write_text(
        "timestamp,gesture,confidence\n"
        "2026-12-05T10:00:00,fist,92.5\n",
        encoding="utf-8",
    )

    records, status = load_prediction_log(path)

    assert status == "loaded"
    assert len(records) == 1
    assert records.loc[0, "gesture"] == "fist"
    assert records.loc[0, "confidence"] == pytest.approx(92.5)


def test_malformed_schema_is_rejected(tmp_path: Path):
    path = tmp_path / "predictions.csv"
    path.write_text("timestamp,gesture\n2026-12-05,fist\n", encoding="utf-8")

    with pytest.raises(ValueError, match="confidence"):
        load_prediction_log(path)



def test_live_prediction_log_creates_missing_parent_directory(tmp_path: Path):
    path = tmp_path / "fresh" / "logs" / "predictions.csv"

    created_path = ensure_prediction_log(path)

    assert created_path == path
    assert path.is_file()
    assert path.read_text(encoding="utf-8").splitlines() == [
        "timestamp,gesture,confidence"
    ]


def test_live_prediction_log_preserves_existing_records(tmp_path: Path):
    path = tmp_path / "logs" / "predictions.csv"
    path.parent.mkdir(parents=True)
    original = (
        "timestamp,gesture,confidence\n"
        "2026-12-05T10:00:00,fist,92.5\n"
    )
    path.write_text(original, encoding="utf-8")

    ensure_prediction_log(path)

    assert path.read_text(encoding="utf-8") == original
