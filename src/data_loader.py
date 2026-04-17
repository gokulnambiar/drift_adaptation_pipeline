from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import logging

import pandas as pd
from sklearn.datasets import fetch_openml

from river import datasets


LOGGER = logging.getLogger(__name__)

POSITIVE_TOKENS = {"1", "true", "yes", "up", "delay", "delayed", "positive"}
NEGATIVE_TOKENS = {"0", "false", "no", "down", "on_time", "ontime", "negative"}


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    description: str
    source: str
    raw_filename: str


DATASET_SPECS: dict[str, DatasetSpec] = {
    "elec2": DatasetSpec(
        name="elec2",
        description="Electricity pricing stream from River",
        source="river.datasets.Elec2",
        raw_filename="elec2.csv",
    ),
    "airlines": DatasetSpec(
        name="airlines",
        description="Airlines delay stream from OpenML dataset 1169",
        source="sklearn.datasets.fetch_openml(data_id=1169)",
        raw_filename="airlines.csv",
    ),
}


def get_dataset_specs() -> dict[str, DatasetSpec]:
    return DATASET_SPECS.copy()


def ensure_local_datasets(project_dir: Path) -> dict[str, Path]:
    data_dir = project_dir / "data"
    raw_dir = data_dir / "raw"
    cache_dir = data_dir / "cache"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    elec2_path = raw_dir / DATASET_SPECS["elec2"].raw_filename
    airlines_path = raw_dir / DATASET_SPECS["airlines"].raw_filename

    if not elec2_path.exists():
        LOGGER.info("Downloading Elec2 and caching a local CSV copy at %s", elec2_path)
        elec2_frame = _fetch_elec2_frame()
        elec2_frame.to_csv(elec2_path, index=False)
    else:
        LOGGER.info("Using existing Elec2 CSV at %s", elec2_path)

    if not airlines_path.exists():
        LOGGER.info("Downloading Airlines and caching a local CSV copy at %s", airlines_path)
        airlines_frame = _fetch_airlines_frame(cache_dir=cache_dir)
        airlines_frame.to_csv(airlines_path, index=False)
    else:
        LOGGER.info("Using existing Airlines CSV at %s", airlines_path)

    manifest = {
        name: {
            "source": spec.source,
            "description": spec.description,
            "path": str(raw_dir / spec.raw_filename),
        }
        for name, spec in DATASET_SPECS.items()
    }
    manifest_path = data_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {"elec2": elec2_path, "airlines": airlines_path}


def load_dataset(
    name: str,
    project_dir: Path,
    max_samples: int | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    if name not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset: {name}")

    paths = ensure_local_datasets(project_dir)
    frame = pd.read_csv(paths[name])
    if max_samples is not None:
        frame = frame.iloc[:max_samples].copy()

    if "target" not in frame.columns:
        raise ValueError(f"Dataset {name} does not contain a 'target' column")

    features = frame.drop(columns=["target"])
    target = normalize_binary_target(frame["target"])
    return features, target


def normalize_binary_target(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="raise")
        unique_values = sorted(pd.unique(numeric))
        if len(unique_values) != 2:
            raise ValueError(f"Expected a binary target, found values {unique_values}")
        if set(unique_values) == {0, 1}:
            return numeric.astype(int)
        return numeric.map({unique_values[0]: 0, unique_values[1]: 1}).astype(int)

    cleaned = series.astype(str).str.strip()
    lowered = cleaned.str.lower()
    unique_values = list(pd.unique(lowered))
    if len(unique_values) != 2:
        raise ValueError(f"Expected a binary target, found values {unique_values}")

    if set(unique_values).issubset(POSITIVE_TOKENS | NEGATIVE_TOKENS):
        mapped = lowered.map(
            lambda value: 1 if value in POSITIVE_TOKENS else 0,
        )
        return mapped.astype(int)

    ordered = sorted(unique_values)
    mapping = {ordered[0]: 0, ordered[1]: 1}
    return lowered.map(mapping).astype(int)


def _fetch_elec2_frame() -> pd.DataFrame:
    dataset = datasets.Elec2()
    rows: list[dict[str, object]] = []

    for features, target in dataset:
        row = dict(features)
        row["target"] = _normalize_single_value(target)
        rows.append(row)

    return pd.DataFrame(rows)


def _fetch_airlines_frame(cache_dir: Path) -> pd.DataFrame:
    bunch = fetch_openml(
        data_id=1169,
        as_frame=True,
        parser="auto",
        data_home=str(cache_dir),
    )
    frame = bunch.data.copy()
    frame["target"] = normalize_binary_target(pd.Series(bunch.target)).to_numpy()
    return frame


def _normalize_single_value(value: object) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in {0, 1}:
        return int(value)

    string_value = str(value).strip().lower()
    if string_value in POSITIVE_TOKENS:
        return 1
    if string_value in NEGATIVE_TOKENS:
        return 0
    raise ValueError(f"Unsupported binary label value: {value}")
