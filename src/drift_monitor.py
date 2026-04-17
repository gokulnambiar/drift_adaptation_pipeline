from __future__ import annotations

from dataclasses import dataclass, field

from river import drift


@dataclass
class DriftMonitor:
    min_gap: int = 250
    events: list[dict[str, int | str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.detectors = {
            "ADWIN": drift.ADWIN(),
            "DDM": drift.binary.DDM(),
        }
        self.last_detection_index = {name: -self.min_gap for name in self.detectors}

    def update(self, error_value: int, stream_index: int) -> list[str]:
        detected: list[str] = []
        for name, detector in self.detectors.items():
            detector.update(error_value)
            if getattr(detector, "drift_detected", False):
                if stream_index - self.last_detection_index[name] >= self.min_gap:
                    self.events.append({"stream_index": stream_index, "detector": name})
                    self.last_detection_index[name] = stream_index
                    detected.append(name)
        return detected
