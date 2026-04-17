from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import logging

import pandas as pd

from src.data_loader import ensure_local_datasets, load_dataset
from src.stream_runner import run_stream_benchmark
from src.visualization import plot_cross_dataset_comparison, plot_dataset_metrics


PROJECT_DIR = Path(__file__).resolve().parent


def parse_args() -> ArgumentParser:
    parser = ArgumentParser(description="Run the streaming drift adaptation benchmark.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["elec2", "airlines"],
        choices=["elec2", "airlines"],
        help="Datasets to benchmark in sequence.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap applied to each dataset for faster smoke runs.",
    )
    parser.add_argument(
        "--rolling-window",
        type=int,
        default=1_000,
        help="Window size used for rolling accuracy and rolling F1.",
    )
    parser.add_argument(
        "--snapshot-interval",
        type=int,
        default=250,
        help="How often to save time-series metric snapshots.",
    )
    return parser


def configure_logging(outputs_dir: Path) -> None:
    outputs_dir.mkdir(parents=True, exist_ok=True)
    log_path = outputs_dir / "run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def write_text_report(summary_df: pd.DataFrame, output_path: Path) -> None:
    lines = ["Streaming Drift Adaptation Benchmark", ""]
    for dataset_name, group in summary_df.groupby("dataset", sort=False):
        lines.append(dataset_name.upper())
        for _, row in group.iterrows():
            lines.append(
                (
                    f"- {row['model']}: cumulative_accuracy={row['final_cumulative_accuracy']:.4f}, "
                    f"rolling_accuracy={row['final_rolling_accuracy']:.4f}, "
                    f"cumulative_f1={row['final_cumulative_f1']:.4f}, "
                    f"ADWIN={row['adwin_drift_count']}, DDM={row['ddm_drift_count']}"
                ),
            )
        lines.append("")
    output_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main() -> None:
    parser = parse_args()
    args = parser.parse_args()

    outputs_dir = PROJECT_DIR / "outputs"
    configure_logging(outputs_dir)
    logger = logging.getLogger(__name__)

    logger.info("Preparing dataset cache")
    ensure_local_datasets(PROJECT_DIR)

    summary_frames: list[pd.DataFrame] = []
    for dataset_name in args.datasets:
        logger.info("Running benchmark for %s", dataset_name)
        features, target = load_dataset(
            dataset_name,
            project_dir=PROJECT_DIR,
            max_samples=args.max_samples,
        )

        dataset_output_dir = outputs_dir / dataset_name
        result = run_stream_benchmark(
            dataset_name=dataset_name,
            features=features,
            target=target,
            output_dir=dataset_output_dir,
            rolling_window=args.rolling_window,
            snapshot_interval=args.snapshot_interval,
        )
        plot_dataset_metrics(
            dataset_name=dataset_name,
            metrics_df=result.metrics,
            drift_df=result.drift_events,
            output_dir=dataset_output_dir,
        )
        summary_frames.append(result.summary)

    combined_summary = pd.concat(summary_frames, ignore_index=True)
    combined_summary.to_csv(outputs_dir / "final_summary.csv", index=False)
    plot_cross_dataset_comparison(combined_summary, outputs_dir / "cross_dataset_comparison.png")
    write_text_report(combined_summary, outputs_dir / "benchmark_report.txt")
    logger.info("Benchmark completed")


if __name__ == "__main__":
    main()
