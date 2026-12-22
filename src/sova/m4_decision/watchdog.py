"""Freshness watchdog and ``safe_stage`` exception-guard decorator (Day 12)."""

from __future__ import annotations

import functools
import logging
import math
from typing import Any, Callable, ParamSpec, TypeVar

logger = logging.getLogger(__name__)

P = ParamSpec("P")
T = TypeVar("T")


class Watchdog:
    """Tracks freshness of the most recent valid input against ``stale_s``."""

    def __init__(self, stale_s: float) -> None:
        if not math.isfinite(stale_s) or stale_s <= 0.0:
            raise ValueError(f"stale_s must be finite and > 0, got {stale_s}")
        self._stale_s = float(stale_s)
        self._last_feed_t: float | None = None

    @property
    def stale_s(self) -> float:
        return self._stale_s

    @property
    def last_feed_t(self) -> float | None:
        return self._last_feed_t

    def feed(self, t: float) -> None:
        """Record arrival of a fresh input at monotonic time ``t``."""
        if not math.isfinite(t):
            return
        self._last_feed_t = float(t)

    def age(self, now_t: float) -> float | None:
        """Return input age in seconds at ``now_t``, or ``None`` if never fed."""
        if self._last_feed_t is None or not math.isfinite(now_t):
            return None
        return float(now_t) - self._last_feed_t

    def is_stale(self, now_t: float) -> bool:
        """Return ``True`` when no fresh input arrived within ``stale_s``."""
        age_s = self.age(now_t)
        if age_s is None:
            return True
        if age_s < 0.0:
            return True
        return age_s > self._stale_s

    def reset(self) -> None:
        """Forget the previous feed timestamp."""
        self._last_feed_t = None


def safe_stage(
    stage_name: str,
    fallback: Callable[..., T] | T | None = None,
    *,
    on_error: Callable[[Exception], None] | None = None,
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Decorator that converts any stage exception into a logged fallback output.

    Intended for pipeline stages (Day 13) so any unexpected failure yields an
    ``ok=False`` output that M4 turns into ``UNCERTAIN`` (WHITE).
    """

    def decorator(fn: Callable[P, T]) -> Callable[P, T]:
        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                logger.exception("Stage '%s' failed; returning fail-safe fallback", stage_name)
                if on_error is not None:
                    try:
                        on_error(exc)
                    except Exception:
                        logger.exception("on_error hook for stage '%s' raised", stage_name)
                if callable(fallback):
                    return fallback(*args, **kwargs)
                return fallback

        return wrapper  # type: ignore[return-value]

    return decorator
