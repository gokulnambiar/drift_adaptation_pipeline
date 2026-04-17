from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import logging

import pandas as pd

from .adaptive_models import build_adaptive_models
from .drift_monitor import DriftMonitor
from .evaluation import BinaryMetricTracker
from .static_model import train_static_logistic_regression


LOGGER = logging.getLogger(__name__)

POSITIVE_TOKENS = {"1", "true", "yes", "up", "delay", "delayed", "positive"}
NEGATIVE_TOKENS = {"0", "false", "no", "down", "on_time", "ontime", "negative"}


@dataclass
class StreamRunResult:
    metrics: pd.DataFrame
    summary: pd.DataFrame
    drift_events: pd.DataFrame


def choose_initial_train_size(n_samples: int) -> int:
    proposed = min(max(int(n_samples * 0.1), 2_000), 50_000)
    if proposed >= n_samples:
        return max(1, min(n_samples - 1, n_samples // 5))
    return proposed


def run_stream_benchmark(
    dataset_name: str,
    features: pd.DataFrame,
    target: pd.Series,
    output_dir: Path,
    rolling_window: int = 1_000,
    snapshot_interval: int = 250,
) -> StreamRunResult:
    n_samples = len(features)
    initial_train_size = choose_initial_train_size(n_samples)
    if initial_train_size >= n_samples:
        raise ValueError(
            f"Initial train size {initial_train_size} must be smaller than dataset size {n_samples}",
        )

    adaptive_models = build_adaptive_models()
    metric_trackers = {
        "static_logreg": BinaryMetricTracker(window_size=rolling_window),
        **{
            model_name: BinaryMetricTracker(window_size=rolling_window)
            for model_name in adaptive_models
        },
    }

    drift_monitor = DriftMonitor(min_gap=max(snapshot_interval, rolling_window // 2))
    numeric_columns = {
        column
        for column in features.columns
        if pd.api.types.is_numeric_dtype(features[column])
    }
    columns = list(features.columns)

    warmup_features = [
        _encode_row(columns, numeric_columns, row_values)
        for row_values in features.iloc[:initial_train_size].itertuples(index=False, name=None)
    ]
    warmup_target = target.iloc[:initial_train_size].astype(int).tolist()
    majority_class = int(round(sum(warmup_target) / len(warmup_target)))

    for feature_row, label in zip(warmup_features, warmup_target, strict=True):
        for model in adaptive_models.values():
            model.learn_one(feature_row, label)

    static_model = train_static_logistic_regression(warmup_features, warmup_target)
    metrics_rows: list[dict[str, float | int | str]] = []

    evaluation_frame = features.iloc[initial_train_size:]
    evaluation_target = target.iloc[initial_train_size:].astype(int).tolist()
    total_eval_samples = len(evaluation_frame)

    for step, (row_values, y_true) in enumerate(
        zip(evaluation_frame.itertuples(index=False, name=None), evaluation_target, strict=True),
        start=initial_train_size + 1,
    ):
        feature_row = _encode_row(columns, numeric_columns, row_values)

        static_prediction = static_model.predict_one(feature_row)
        metric_trackers["static_logreg"].update(y_true, static_prediction)
        static_error = int(static_prediction != y_true)
        triggered = drift_monitor.update(static_error, stream_index=step)

        adaptive_predictions: dict[str, int] = {}
        for model_name, model in adaptive_models.items():
            prediction = _coerce_prediction(model.predict_one(feature_row), fallback=majority_class)
            metric_trackers[model_name].update(y_true, prediction)
            adaptive_predictions[model_name] = prediction

        for model_name, model in adaptive_models.items():
            model.learn_one(feature_row, y_true)

        should_snapshot = (
            (step - initial_train_size) % snapshot_interval == 0
            or step == n_samples
            or bool(triggered)
        )
        if should_snapshot:
            metrics_rows.append(
                _build_metrics_row(
                    dataset_name=dataset_name,
                    model_name="static_logreg",
                    tracker=metric_trackers["static_logreg"],
                    stream_index=step,
                    warmup_size=initial_train_size,
                ),
            )
            for model_name in adaptive_models:
                metrics_rows.append(
                    _build_metrics_row(
                        dataset_name=dataset_name,
                        model_name=model_name,
                        tracker=metric_trackers[model_name],
                        stream_index=step,
                        warmup_size=initial_train_size,
                    ),
                )

        processed = step - initial_train_size
        if processed % max(snapshot_interval * 20, 5_000) == 0 or processed == total_eval_samples:
            LOGGER.info(
                "%s: processed %s/%s evaluation samples",
                dataset_name,
                processed,
                total_eval_samples,
            )

    metrics_df = pd.DataFrame(metrics_rows)
    drift_df = pd.DataFrame(drift_monitor.events)
    if drift_df.empty:
        drift_df = pd.DataFrame(columns=["stream_index", "detector"])
    drift_df.insert(0, "dataset", dataset_name)

    summary_df = _summarize_metrics(
        dataset_name=dataset_name,
        metrics_df=metrics_df,
        drift_df=drift_df,
        warmup_size=initial_train_size,
        evaluated_samples=total_eval_samples,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(output_dir / "metrics_timeseries.csv", index=False)
    summary_df.to_csv(output_dir / "summary_metrics.csv", index=False)
    drift_df.to_csv(output_dir / "drift_events.csv", index=False)

    return StreamRunResult(metrics=metrics_df, summary=summary_df, drift_events=drift_df)


def _encode_row(
    columns: list[str],
    numeric_columns: set[str],
    values: tuple[object, ...],
) -> dict[str, float]:
    encoded: dict[str, float] = {}
    for column, value in zip(columns, values, strict=True):
        if pd.isna(value):
            encoded[f"{column}=__missing__"] = 1.0
            continue

        if column in numeric_columns:
            encoded[column] = float(value)
        else:
            encoded[f"{column}={value}"] = 1.0
    return encoded


def _coerce_prediction(prediction: object, fallback: int) -> int:
    if prediction is None:
        return fallback
    if isinstance(prediction, bool):
        return int(prediction)
    if isinstance(prediction, (int, float)):
        return int(round(float(prediction)))

    string_value = str(prediction).strip().lower()
    if string_value in POSITIVE_TOKENS:
        return 1
    if string_value in NEGATIVE_TOKENS:
        return 0
    return fallback


def _build_metrics_row(
    dataset_name: str,
    model_name: str,
    tracker: BinaryMetricTracker,
    stream_index: int,
    warmup_size: int,
) -> dict[str, float | int | str]:
    row = tracker.snapshot(stream_index=stream_index)
    row["dataset"] = dataset_name
    row["model"] = model_name
    row["warmup_size"] = warmup_size
    return row


def _summarize_metrics(
    dataset_name: str,
    metrics_df: pd.DataFrame,
    drift_df: pd.DataFrame,
    warmup_size: int,
    evaluated_samples: int,
) -> pd.DataFrame:
    if metrics_df.empty:
        raise ValueError(f"No metrics were collected for {dataset_name}")

    drift_counts = drift_df["detector"].value_counts().to_dict()
    summary_rows: list[dict[str, float | int | str]] = []
    for model_name, group in metrics_df.groupby("model", sort=False):
        ordered = group.sort_values("stream_index")
        last_row = ordered.iloc[-1]
        summary_rows.append(
            {
                "dataset": dataset_name,
                "model": model_name,
                "warmup_size": warmup_size,
                "evaluated_samples": evaluated_samples,
                "final_cumulative_accuracy": float(last_row["cumulative_accuracy"]),
                "final_cumulative_f1": float(last_row["cumulative_f1"]),
                "final_rolling_accuracy": float(last_row["rolling_accuracy"]),
                "final_rolling_f1": float(last_row["rolling_f1"]),
                "mean_rolling_accuracy": float(ordered["rolling_accuracy"].mean()),
                "rolling_accuracy_std": float(ordered["rolling_accuracy"].std(ddof=0)),
                "adwin_drift_count": int(drift_counts.get("ADWIN", 0)),
                "ddm_drift_count": int(drift_counts.get("DDM", 0)),
            },
        )

    return pd.DataFrame(summary_rows)
