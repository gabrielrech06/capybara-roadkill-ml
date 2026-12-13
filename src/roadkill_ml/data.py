# load article records, select predictors and create the internal holdout.

from __future__ import annotations
import csv
import json
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .config import BASE, DATASET_PATH, KM, RS500, RS1000, SPLIT_PATH, SPLIT_RANDOM_STATE, get_feature_columns, resolve_project_path


PERIOD_START = (2002, 6)
PERIOD_END = (2024, 5)


@dataclass
class SplitData:
    """store predictors, raw counts, identities and sizes for the three holdout partitions."""

    X_train: object
    X_val: object
    X_test: object
    y_train_raw: object
    y_val_raw: object
    y_test_raw: object
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    index_train: np.ndarray
    index_val: np.ndarray
    index_test: np.ndarray
    km_train: np.ndarray
    km_val: np.ndarray
    km_test: np.ndarray
    key_train: np.ndarray
    key_val: np.ndarray
    key_test: np.ndarray
    split_info: dict[str, float]


def load_dataset(path=DATASET_PATH):
    """load the dataset and reject invalid data."""
    with open(path, encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))

    if len(header) != len(set(header)):
        raise ValueError("Dataset contains duplicate column names.")

    frame = pd.read_csv(path, float_precision="round_trip")
    required = ["Year", "Month", "Count", *BASE, *KM, *RS500, *RS1000]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Main dataset is missing columns: {sorted(missing)}")

    invalid = ~np.isfinite(frame[required].to_numpy(dtype=float))
    if invalid.any():
        counts = {name: int(n) for name, n in zip(required, invalid.sum(axis=0)) if n}
        raise ValueError(f"Main dataset contains missing or non-finite values: {counts}; no rows were removed.")
    if frame.duplicated(["Year", "Month", "Km"]).any():
        raise ValueError("Main dataset contains duplicate Year-Month-Km observations.")

    return frame


def select_feature_frame(df, feature_set: str):
    """check required predictors and return a copy in the configured model order."""
    features = get_feature_columns(feature_set, df.columns)
    return df.loc[:, features].copy()


def _validate_split_dataset(df):
    """check the observation count and the keys and counts used by the split."""
    keys = ["Year", "Month", "Km"]
    if len(df) != 1215 or not df.columns.is_unique:
        raise ValueError("The fixed split requires 1,215 observations and unique columns.")

    values = df[[*keys, "Count"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values != np.floor(values)).any():
        raise ValueError("Observation keys and Count must contain finite integers.")
    if df.duplicated(keys).any():
        raise ValueError("The fixed split requires unique Year-Month-Km keys.")


def _validate_fixed_split(df, document):
    """reject incompatible data, protocol settings or partition assignments."""
    _validate_split_dataset(df)
    if document.get("random_state") != SPLIT_RANDOM_STATE or document.get("target") != "Count > 2":
        raise ValueError("Saved split uses an incompatible protocol.")
    if document.get("fractions") != {"train": .70, "validation": .15, "test": .15}:
        raise ValueError("Saved split uses incompatible partition fractions.")
    partitions = document.get("partitions", {})
    expected_sizes = {"train": 850, "validation": 182, "test": 183}
    if set(partitions) != set(expected_sizes):
        raise ValueError("Saved split must contain train, validation and test.")

    keys = df[["Year", "Month", "Km"]].to_numpy(dtype=int)
    labels = df["Count"].gt(2).astype(int).to_numpy()
    indices = {}

    for name, size in expected_sizes.items():
        records = partitions[name]
        if not isinstance(records, list) or len(records) != size:
            raise ValueError(f"Saved {name} partition must contain {size} records.")

        positions = [row["index"] for row in records]
        if any(type(i) is not int or i < 0 or i >= len(df) for i in positions):
            raise ValueError(f"Saved {name} indices must be valid zero-based row positions.")
        if positions != sorted(set(positions)):
            raise ValueError(f"Saved {name} indices must be unique and in source order.")

        expected = [{"index": i, "Year": int(keys[i, 0]), "Month": int(keys[i, 1]), "Km": int(keys[i, 2]), "y": int(labels[i])} for i in positions]
        if records != expected:
            raise ValueError(f"Saved {name} keys or labels differ from the dataset.")

        indices[name] = np.asarray(positions, dtype=int)

    combined = np.concatenate(list(indices.values()))
    if not np.array_equal(np.sort(combined), np.arange(len(df))):
        raise ValueError("Saved partitions overlap or fail to cover every observation exactly once.")

    return indices


def load_fixed_split(df, split_path=SPLIT_PATH):
    """load validated positions without regenerating or changing partition membership."""
    path = resolve_project_path(split_path)
    if not path.exists():
        raise FileNotFoundError(f"Fixed split not found: {path}. Run scripts/create_data_split.py first.")
    document = json.loads(path.read_text(encoding="utf-8"))
    return _validate_fixed_split(df, document)


def create_fixed_split(df, split_path=SPLIT_PATH):
    """persist one stratified 70/15/15 split with seed 7, reusing a valid saved split."""
    path = resolve_project_path(split_path)
    if path.exists():
        return load_fixed_split(df, path)
    _validate_split_dataset(df)
    from sklearn.model_selection import train_test_split

    y = (df["Count"] > 2).astype(int)
    train, temporary = train_test_split(np.arange(len(df)), test_size=.30, stratify=y, random_state=SPLIT_RANDOM_STATE)
    validation, test = train_test_split(temporary, test_size=.50, stratify=y.iloc[temporary], random_state=SPLIT_RANDOM_STATE)
    keys = df[["Year", "Month", "Km"]].to_numpy(dtype=int)

    document = {
        "random_state": SPLIT_RANDOM_STATE, "target": "Count > 2",
        "fractions": {"train": .70, "validation": .15, "test": .15},
        "partitions": {name: [{"index": int(i), "Year": int(keys[i, 0]), "Month": int(keys[i, 1]), "Km": int(keys[i, 2]), "y": int(y.iloc[i])} for i in sorted(positions)]
                       for name, positions in (("train", train), ("validation", validation), ("test", test))},
    }

    indices = _validate_fixed_split(df, document)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    return indices


def split_train_val_test(df, feature_set: str, split_path=SPLIT_PATH) -> SplitData:
    """apply the persisted holdout, changing only predictor columns between experiments."""
    positions = load_fixed_split(df, split_path)
    X, counts, y, km = prepare_xy(df, feature_set)
    keys = np.asarray([f"{int(row.Year)}|{int(row.Month)}|{int(row.Km)}" for row in df.itertuples(index=False)], dtype=object)
    train, val, test = (positions[name] for name in ("train", "validation", "test"))

    return SplitData(
        X_train=X.iloc[train].copy(), X_val=X.iloc[val].copy(), X_test=X.iloc[test].copy(),
        y_train_raw=counts.iloc[train].copy(), y_val_raw=counts.iloc[val].copy(), y_test_raw=counts.iloc[test].copy(),
        y_train=y[train], y_val=y[val], y_test=y[test],
        index_train=train, index_val=val, index_test=test,
        km_train=km[train], km_val=km[val], km_test=km[test],
        key_train=keys[train], key_val=keys[val], key_test=keys[test],
        split_info={name: len(idx) / len(df) for name, idx in positions.items()},
    )


def ym_to_key(year: int, month: int) -> int:
    """encode a year and month as an integer YYYYMM comparison key."""
    return int(year) * 100 + int(month)


def filter_analysis_period(df):
    """select June 2002-May 2024 inclusively without changing row order."""
    ym = df["Year"].astype(int) * 100 + df["Month"].astype(int)
    mask = (ym >= ym_to_key(*PERIOD_START)) & (ym <= ym_to_key(*PERIOD_END))
    return df.loc[mask].copy()


def prepare_xy(df, feature_set: str):
    """select predictors, raw counts, fixed binary labels and kilometer identities."""
    X = select_feature_frame(df, feature_set)
    y_raw = df[["Count"]].copy()
    y = (df["Count"] > 2).astype(int).to_numpy()
    return X, y_raw, y, df["Km"].to_numpy()
