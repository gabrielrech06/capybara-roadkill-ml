#!/usr/bin/env python3
#check the two spectral tables against the existing consolidated dataset.

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from roadkill_ml.config import DATASET_PATH, RS500, RS1000, resolve_project_path


KEY_COLUMNS = ["Year", "Month", "Km"]


def read_spectral_columns(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    """read the keys and requested descriptors and validate them before joining."""
    required = [*KEY_COLUMNS, *columns]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])

    if len(header) != len(set(header)):
        raise ValueError(f"{path.name} contains duplicate column names.")
    missing = [column for column in required if column not in header]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}.")

    frame = pd.read_csv(path, usecols=required, float_precision="round_trip")
    if frame.empty:
        raise ValueError(f"{path.name} contains no records.")
    frame = frame.loc[:, required].apply(pd.to_numeric, errors="coerce")
    invalid = ~np.isfinite(frame)
    if invalid.to_numpy().any():
        columns_with_errors = ", ".join(invalid.columns[invalid.any()])
        raise ValueError(f"{path.name} contains missing, nonnumeric, or non-finite values in {columns_with_errors}.")

    keys = frame[KEY_COLUMNS]
    if (keys != np.floor(keys)).to_numpy().any() or not frame["Month"].between(1, 12).all():
        raise ValueError(f"{path.name} requires integer Year, Month, and Km with Month between 1 and 12.")
    if frame.duplicated(KEY_COLUMNS).any():
        raise ValueError(f"{path.name} contains duplicate Year-Month-Km keys.")
    return frame.set_index(KEY_COLUMNS)


def validate_spectral_integration(dataset_path: Path, spectral_500m: Path, spectral_1km: Path) -> int:
    """compare all 16 descriptors by key, using the consolidated row order."""
    dataset = read_spectral_columns(dataset_path, (*RS500, *RS1000))

    for path, columns in ((spectral_500m, RS500), (spectral_1km, RS1000)):
        spectral = read_spectral_columns(path, columns)
        missing = dataset.index.difference(spectral.index, sort=False)
        extra = spectral.index.difference(dataset.index, sort=False)
        if len(missing) or len(extra):
            raise ValueError(f"{path.name} keys differ from {dataset_path.name}: {len(missing)} missing and {len(extra)} extra.")

        mismatches = spectral.reindex(dataset.index).ne(dataset.loc[:, list(columns)])
        if mismatches.to_numpy().any():
            counts = mismatches.sum()
            details = ", ".join(f"{column}: {count}" for column, count in counts.items() if count)
            raise ValueError(f"{path.name} spectral values differ from {dataset_path.name} ({details}).")

    return len(dataset)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate spectral descriptors by Year-Month-Km without writing any files.")
    parser.add_argument("--dataset", type=resolve_project_path, default=DATASET_PATH, help="Consolidated dataset CSV.")
    parser.add_argument("--spectral-500m", type=resolve_project_path, default="data/DataCapybaraSpectral_500m.csv")
    parser.add_argument("--spectral-1km", type=resolve_project_path, default="data/DataCapybaraSpectral_1km.csv")
    args = parser.parse_args()

    try:
        n_records = validate_spectral_integration(args.dataset, args.spectral_500m, args.spectral_1km)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Spectral integration validation failed: {exc}\n")

    n_descriptors = len(RS500) + len(RS1000)
    print(f"Validated {n_records:,} records and {n_records * n_descriptors:,} spectral values across both scales.")


if __name__ == "__main__":
    main()