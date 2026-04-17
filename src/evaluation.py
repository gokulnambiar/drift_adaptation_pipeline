from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


def compute_f1(tp: int, fp: int, fn: int) -> float:
    precision_denominator = tp + fp
    recall_denominator = tp + fn
    if precision_denominator == 0 or recall_denominator == 0:
        return 0.0

    precision = tp / precision_denominator
    recall = tp / recall_denominator
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


@dataclass
class BinaryMetricTracker:
    window_size: int
    seen: int = 0
    correct_total: int = 0
    tp_total: int = 0
    fp_total: int = 0
    fn_total: int = 0
    correct_window: deque[int] = field(default_factory=deque)
    tp_window: deque[int] = field(default_factory=deque)
    fp_window: deque[int] = field(default_factory=deque)
    fn_window: deque[int] = field(default_factory=deque)

    def update(self, y_true: int, y_pred: int) -> None:
        correct = int(y_true == y_pred)
        tp = int(y_true == 1 and y_pred == 1)
        fp = int(y_true == 0 and y_pred == 1)
        fn = int(y_true == 1 and y_pred == 0)

        self.seen += 1
        self.correct_total += correct
        self.tp_total += tp
        self.fp_total += fp
        self.fn_total += fn

        self.correct_window.append(correct)
        self.tp_window.append(tp)
        self.fp_window.append(fp)
        self.fn_window.append(fn)

        if len(self.correct_window) > self.window_size:
            self.correct_window.popleft()
            self.tp_total_window_adjust()

    def tp_total_window_adjust(self) -> None:
        self.tp_window.popleft()
        self.fp_window.popleft()
        self.fn_window.popleft()

    def snapshot(self, stream_index: int) -> dict[str, float | int]:
        rolling_count = len(self.correct_window)
        rolling_accuracy = sum(self.correct_window) / rolling_count if rolling_count else 0.0
        rolling_tp = sum(self.tp_window)
        rolling_fp = sum(self.fp_window)
        rolling_fn = sum(self.fn_window)

        return {
            "stream_index": stream_index,
            "observations": self.seen,
            "rolling_accuracy": rolling_accuracy,
            "cumulative_accuracy": self.correct_total / self.seen if self.seen else 0.0,
            "rolling_f1": compute_f1(rolling_tp, rolling_fp, rolling_fn),
            "cumulative_f1": compute_f1(self.tp_total, self.fp_total, self.fn_total),
        }
