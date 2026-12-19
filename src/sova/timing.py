"""Stage timing, rolling latency statistics, and FPS metering."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class TimingStats:
    """Summary statistics (in milliseconds) over a rolling window."""

    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean_ms": self.mean_ms,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
        }


class RollingStats:
    """Fixed-size rolling window computing mean, p50, p95, min, and max (ms)."""

    def __init__(self, window_size: int = 120) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.window_size = window_size
        self._samples: deque[float] = deque(maxlen=window_size)

    def add(self, value_ms: float) -> None:
        self._samples.append(float(value_ms))

    def clear(self) -> None:
        self._samples.clear()

    @property
    def count(self) -> int:
        return len(self._samples)

    def stats(self) -> TimingStats:
        if not self._samples:
            return TimingStats(
                count=0,
                mean_ms=0.0,
                p50_ms=0.0,
                p95_ms=0.0,
                min_ms=0.0,
                max_ms=0.0,
            )
        arr = np.asarray(self._samples, dtype=np.float64)
        return TimingStats(
            count=int(arr.size),
            mean_ms=float(np.mean(arr)),
            p50_ms=float(np.percentile(arr, 50)),
            p95_ms=float(np.percentile(arr, 95)),
            min_ms=float(np.min(arr)),
            max_ms=float(np.max(arr)),
        )

    @property
    def mean_ms(self) -> float:
        return self.stats().mean_ms

    @property
    def p50_ms(self) -> float:
        return self.stats().p50_ms

    @property
    def p95_ms(self) -> float:
        return self.stats().p95_ms


class StageTimer:
    """Context manager measuring wall-clock duration of a processing stage."""

    def __init__(
        self,
        name: str = "",
        stats: RollingStats | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.name = name
        self._stats = stats
        self._clock = clock
        self._start: float = 0.0
        self.elapsed_s: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> StageTimer:
        self._start = self._clock()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.elapsed_s = max(0.0, self._clock() - self._start)
        self.elapsed_ms = self.elapsed_s * 1000.0
        if self._stats is not None:
            self._stats.add(self.elapsed_ms)


class StageTimers:
    """Named collection of RollingStats objects for multi-stage profiling."""

    def __init__(
        self,
        window_size: int = 120,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.window_size = window_size
        self._clock = clock
        self._stages: dict[str, RollingStats] = {}

    def get(self, name: str) -> RollingStats:
        if name not in self._stages:
            self._stages[name] = RollingStats(window_size=self.window_size)
        return self._stages[name]

    def time(self, name: str) -> StageTimer:
        return StageTimer(name=name, stats=self.get(name), clock=self._clock)

    def record(self, name: str, elapsed_ms: float) -> None:
        self.get(name).add(elapsed_ms)

    def summary(self) -> dict[str, TimingStats]:
        return {name: rs.stats() for name, rs in self._stages.items()}

    def clear(self) -> None:
        for rs in self._stages.values():
            rs.clear()


class FpsMeter:
    """Rolling FPS estimator using monotonic timestamps."""

    def __init__(
        self,
        window_size: int = 60,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if window_size < 2:
            raise ValueError(f"window_size must be >= 2, got {window_size}")
        self.window_size = window_size
        self._clock = clock
        self._timestamps: deque[float] = deque(maxlen=window_size)
        self._fps: float = 0.0

    def tick(self, timestamp: float | None = None) -> float:
        now = self._clock() if timestamp is None else float(timestamp)
        self._timestamps.append(now)
        if len(self._timestamps) < 2:
            self._fps = 0.0
            return self._fps
        span = self._timestamps[-1] - self._timestamps[0]
        if span <= 0.0:
            return self._fps
        self._fps = (len(self._timestamps) - 1) / span
        return self._fps

    @property
    def fps(self) -> float:
        return self._fps

    def reset(self) -> None:
        self._timestamps.clear()
        self._fps = 0.0
