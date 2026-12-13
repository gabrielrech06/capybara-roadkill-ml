# save experiment configurations and numerical results as JSON and CSV.

from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np


def ensure_dir(path: str | Path) -> Path:
    """create an output directory when needed and return its Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def to_python_value(value):
    """convert paths and NumPy values recursively into JSON-compatible Python values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): to_python_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_python_value(v) for v in value]
    return value


def save_json(path: str | Path, payload: dict[str, Any], *, sort_keys: bool = False) -> Path:
    """replace a JSON document atomically after converting supported non-native values."""
    path = Path(path)
    ensure_dir(path.parent)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(to_python_value(payload), indent=2, sort_keys=sort_keys) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def save_dataframe(path: str | Path, df, *, float_format: str | None = None) -> Path:
    """replace a CSV atomically without its index, using the requested numeric precision."""
    path = Path(path)
    ensure_dir(path.parent)
    temporary = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temporary, index=False, float_format=float_format)
    temporary.replace(path)
    return path


def save_metrics_table(report_dir: str | Path, metrics_rows: list[dict[str, Any]], filename: str = "metrics.csv"):
    """build a dataframe from metric rows and save it under the result directory."""
    import pandas as pd

    report_dir = ensure_dir(report_dir)
    df = pd.DataFrame(metrics_rows)
    save_dataframe(report_dir / filename, df)
    return df
