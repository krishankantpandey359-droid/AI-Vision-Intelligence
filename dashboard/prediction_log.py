"""Load and validate the dashboard's generated prediction log."""

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ("timestamp", "gesture", "confidence")


def load_prediction_log(path: str | Path) -> tuple[pd.DataFrame, str]:
    """Return (records, status) without requiring a generated log to exist.

    Status is one of: missing, empty, loaded. A malformed schema raises
    ValueError so the dashboard can display an actionable validation message.
    """
    log_path = Path(path)

    if not log_path.is_file():
        return pd.DataFrame(columns=REQUIRED_COLUMNS), "missing"

    try:
        records = pd.read_csv(log_path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=REQUIRED_COLUMNS), "empty"

    missing = sorted(set(REQUIRED_COLUMNS).difference(records.columns))
    if missing:
        raise ValueError(
            "Prediction log is missing required columns: "
            + ", ".join(missing)
        )

    if records.empty:
        return records, "empty"

    return records, "loaded"
