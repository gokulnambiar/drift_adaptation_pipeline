from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


MODEL_LABELS = {
    "static_logreg": "Static Logistic Regression",
    "online_logreg": "Online Logistic Regression",
    "hoeffding_tree": "Hoeffding Tree",
}

MODEL_COLORS = {
    "static_logreg": "#1f4e79",
    "online_logreg": "#2a9d8f",
    "hoeffding_tree": "#e76f51",
}

DETECTOR_COLORS = {
    "ADWIN": "#111111",
    "DDM": "#7f7f7f",
}


def plot_dataset_metrics(
    dataset_name: str,
    metrics_df: pd.DataFrame,
    drift_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _plot_accuracy_over_time(dataset_name, metrics_df, drift_df, output_dir / "accuracy_over_time.png")
    _plot_drift_timeline(dataset_name, metrics_df, drift_df, output_dir / "drift_timeline.png")


def plot_cross_dataset_comparison(summary_df: pd.DataFrame, output_path: Path) -> None:
    datasets = list(summary_df["dataset"].unique())
    models = list(summary_df["model"].unique())
    x_positions = range(len(datasets))
    bar_width = 0.22

    fig, ax = plt.subplots(figsize=(10, 5))
    for offset, model_name in enumerate(models):
        model_rows = (
            summary_df.loc[summary_df["model"] == model_name]
            .set_index("dataset")
            .reindex(datasets)
        )
        positions = [index + (offset - (len(models) - 1) / 2) * bar_width for index in x_positions]
        ax.bar(
            positions,
            model_rows["final_cumulative_accuracy"],
            width=bar_width,
            label=MODEL_LABELS.get(model_name, model_name),
            color=MODEL_COLORS.get(model_name, "#4c78a8"),
        )

    ax.set_xticks(list(x_positions))
    ax.set_xticklabels([dataset.upper() for dataset in datasets])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Final cumulative accuracy")
    ax.set_title("Static vs adaptive accuracy across datasets")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _plot_accuracy_over_time(
    dataset_name: str,
    metrics_df: pd.DataFrame,
    drift_df: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    for model_name, group in metrics_df.groupby("model", sort=False):
        ordered = group.sort_values("stream_index")
        label = MODEL_LABELS.get(model_name, model_name)
        color = MODEL_COLORS.get(model_name, "#4c78a8")
        axes[0].plot(
            ordered["stream_index"],
            ordered["rolling_accuracy"],
            label=label,
            color=color,
            linewidth=2,
        )
        axes[1].plot(
            ordered["stream_index"],
            ordered["cumulative_accuracy"],
            label=label,
            color=color,
            linewidth=2,
        )

    for detector_name, detector_group in drift_df.groupby("detector", sort=False):
        color = DETECTOR_COLORS.get(detector_name, "#333333")
        for _, row in detector_group.iterrows():
            for axis in axes:
                axis.axvline(
                    row["stream_index"],
                    color=color,
                    linestyle="--",
                    linewidth=1,
                    alpha=0.45,
                )

    axes[0].set_title(f"{dataset_name.upper()} rolling accuracy with drift markers")
    axes[0].set_ylabel("Rolling accuracy")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].grid(alpha=0.25)

    axes[1].set_title(f"{dataset_name.upper()} cumulative accuracy")
    axes[1].set_xlabel("Stream index")
    axes[1].set_ylabel("Cumulative accuracy")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, ncol=3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _plot_drift_timeline(
    dataset_name: str,
    metrics_df: pd.DataFrame,
    drift_df: pd.DataFrame,
    output_path: Path,
) -> None:
    static_rows = metrics_df.loc[metrics_df["model"] == "static_logreg"].sort_values("stream_index")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(
        static_rows["stream_index"],
        1.0 - static_rows["rolling_accuracy"],
        color=MODEL_COLORS["static_logreg"],
        linewidth=2,
        label="Static rolling error",
    )

    for detector_name, detector_group in drift_df.groupby("detector", sort=False):
        color = DETECTOR_COLORS.get(detector_name, "#333333")
        for index, (_, row) in enumerate(detector_group.iterrows()):
            ax.axvline(
                row["stream_index"],
                color=color,
                linestyle="--",
                linewidth=1.25,
                alpha=0.6,
                label=detector_name if index == 0 else None,
            )

    ax.set_title(f"{dataset_name.upper()} drift timeline from static-model errors")
    ax.set_xlabel("Stream index")
    ax.set_ylabel("Rolling error")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
