# Drift Adaptation Pipeline

This project benchmarks a frozen baseline against lightweight online classifiers on two classic streaming datasets: Elec2 and Airlines. The setup is intentionally local and simple: cache the datasets into `data/`, train a static sklearn model on an initial chunk, and then run test-then-train evaluation on the rest of each stream while logging drift signals from the static model's error stream.

## Problem

Batch validation can hide what happens after the data distribution moves. The benchmark focuses on a more realistic question: once a model is deployed into a stream, how quickly does a frozen classifier fall behind, and how much better do online learners hold up when the stream evolves?

## Datasets

- `Elec2`: New South Wales electricity pricing data exposed through River.
- `Airlines`: airline delay classification stream from OpenML dataset `1169`.

The first run downloads both datasets automatically and writes local CSV copies into `data/raw/`.

## Evaluation Setup

- Sequential test-then-train evaluation after a warm-up chunk.
- The initial chunk trains the frozen baseline and also warms up the online models.
- The static model stays fixed after warm-up.
- The online models update after each prediction.
- Metrics are tracked over time rather than through a random train-test split.

## Models Compared

- Static logistic regression trained with scikit-learn on the warm-up chunk.
- Online logistic regression from River.
- Hoeffding Tree from River.

## Drift-Aware Monitoring

ADWIN and DDM watch the frozen model's prediction errors. They do not trigger an automated retraining flow here. The point is to mark periods where the static model starts missing more often so the time-series plots are easier to interpret.

## Outputs

Each run writes the benchmark artifacts into `outputs/`:

- `outputs/<dataset>/metrics_timeseries.csv`
- `outputs/<dataset>/summary_metrics.csv`
- `outputs/<dataset>/drift_events.csv`
- `outputs/<dataset>/accuracy_over_time.png`
- `outputs/<dataset>/drift_timeline.png`
- `outputs/final_summary.csv`
- `outputs/cross_dataset_comparison.png`
- `outputs/benchmark_report.txt`

The main reading pattern is straightforward: look for where the frozen baseline's rolling accuracy drops, compare how quickly the online models recover, and then line that up with the ADWIN and DDM markers.

## Run

```bash
cd /Users/gokulnambiar/Codex/drift_adaptation_pipeline
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python data/download_datasets.py
python main.py
```

For a quicker smoke run:

```bash
python main.py --max-samples 50000 --snapshot-interval 100
```
