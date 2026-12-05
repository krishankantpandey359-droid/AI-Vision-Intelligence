"""Create the live-prediction CSV log without overwriting existing records."""

import csv
from pathlib import Path

PREDICTION_LOG_COLUMNS = ("timestamp", "gesture", "confidence")


def ensure_prediction_log(log_path: str | Path) -> Path:
    """Create parent directories and initialize a missing prediction log."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists():
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(PREDICTION_LOG_COLUMNS)

    return path
