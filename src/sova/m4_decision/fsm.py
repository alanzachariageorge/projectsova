"""Asymmetric finite state machine with hysteresis for M4 (Day 12).

States: ``SAFE``, ``UNSAFE``, ``UNCERTAIN``. Initial state: ``UNCERTAIN``.

Safety properties enforced by design:
- Leaving ``SAFE`` for ``UNCERTAIN`` or ``UNSAFE`` happens immediately on the
  first non-``SAFE`` raw decision or when ``d_available / d_required`` drops
  below ``stay_safe_ratio`` (no stale GREEN hold).
- Entering ``SAFE`` requires ``n_to_safe`` consecutive raw ``SAFE`` frames,
  at least ``min_dwell_safe_s`` seconds of continuous qualifying evidence, AND
  the stricter entry margin ``d_available / d_required >= enter_safe_ratio``.
- Entering ``UNSAFE`` occurs after ``n_to_unsafe`` consecutive raw ``UNSAFE``
  frames. If currently ``SAFE``, frame 1 of a raw ``UNSAFE`` hazard drops
  immediately to ``UNCERTAIN`` (WHITE) rather than holding GREEN.
- ``UNSAFE`` is held for at least ``min_dwell_unsafe_s`` seconds (unless the
  watchdog calls ``force_uncertain()`` on stale/lost input).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from sova.config import FsmConfig
from sova.types import Decision


def _gap_ratio(d_available_m: float | None, d_required_m: float | None) -> float | None:
    """Return ``d_available / d_required`` or ``None`` when unavailable."""
    if (
        d_available_m is None
        or d_required_m is None
        or not math.isfinite(d_available_m)
        or not math.isfinite(d_required_m)
    ):
        return None
    if d_available_m < 0.0:
        return 0.0
    if d_required_m <= 0.0:
        return math.inf if d_available_m > 0.0 else 0.0
    return float(d_available_m) / float(d_required_m)


@dataclass(frozen=True)
class FsmStatus:
    """Snapshot of the FSM state and transition counters."""

    state: Decision
    state_changes: int
    unsafe_streak: int
    safe_streak: int
    state_entered_t: float | None


class OvertakingFSM:
    """Stateful asymmetric decision filter with hysteresis and dwell times."""

    def __init__(self, fsm_cfg: FsmConfig) -> None:
        self._cfg = fsm_cfg
        self._state: Decision = Decision.UNCERTAIN
        self._state_entered_t: float | None = None
        self._last_t: float | None = None
        self._unsafe_streak: int = 0
        self._safe_streak: int = 0
        self._safe_since_t: float | None = None
        self._state_changes: int = 0

    @property
    def state(self) -> Decision:
        return self._state

    @property
    def state_changes(self) -> int:
        return self._state_changes

    def status(self) -> FsmStatus:
        return FsmStatus(
            state=self._state,
            state_changes=self._state_changes,
            unsafe_streak=self._unsafe_streak,
            safe_streak=self._safe_streak,
            state_entered_t=self._state_entered_t,
        )

    def changes_per_min(self, duration_s: float) -> float:
        """Return state changes per minute over ``duration_s`` seconds."""
        if not math.isfinite(duration_s) or duration_s <= 0.0:
            return 0.0
        return float(self._state_changes) * (60.0 / float(duration_s))

    def reset(self) -> None:
        """Reset back to initial ``UNCERTAIN`` state and zero counters."""
        self._state = Decision.UNCERTAIN
        self._state_entered_t = None
        self._last_t = None
        self._unsafe_streak = 0
        self._safe_streak = 0
        self._safe_since_t = None
        self._state_changes = 0

    def _transition(self, target: Decision, t: float) -> None:
        if target != self._state:
            self._state = target
            self._state_entered_t = t
            self._state_changes += 1

    def force_uncertain(self, t: float) -> Decision:
        """Immediately revert to ``UNCERTAIN`` (used by watchdog / clock fault)."""
        if math.isfinite(t):
            self._transition(Decision.UNCERTAIN, float(t))
            self._last_t = float(t)
        else:
            if self._state != Decision.UNCERTAIN:
                self._state = Decision.UNCERTAIN
                self._state_changes += 1
            self._state_entered_t = None
            self._last_t = None
        self._unsafe_streak = 0
        self._safe_streak = 0
        self._safe_since_t = None
        return self._state

    def update(
        self,
        raw: Decision,
        t: float,
        *,
        d_available_m: float | None = None,
        d_required_m: float | None = None,
    ) -> Decision:
        """Advance the FSM by one raw decision frame at monotonic time ``t``."""
        if not math.isfinite(t):
            return self.force_uncertain(t)
        now = float(t)

        # Non-monotonic timestamp: fail safe to UNCERTAIN and reset streaks.
        if self._last_t is not None and now < self._last_t:
            return self.force_uncertain(now)
        self._last_t = now

        if self._state_entered_t is None:
            self._state_entered_t = now

        ratio = _gap_ratio(d_available_m, d_required_m)
        enter_ok = (
            raw == Decision.SAFE
            and ratio is not None
            and ratio >= float(self._cfg.enter_safe_ratio)
        )
        stay_ok = (
            raw == Decision.SAFE
            and ratio is not None
            and ratio >= float(self._cfg.stay_safe_ratio)
        )

        # Update consecutive streaks.
        if raw == Decision.UNSAFE:
            self._unsafe_streak += 1
        else:
            self._unsafe_streak = 0

        if enter_ok:
            if self._safe_streak == 0 or self._safe_since_t is None:
                self._safe_since_t = now
            self._safe_streak += 1
        else:
            self._safe_streak = 0
            self._safe_since_t = None

        safe_ready = (
            enter_ok
            and self._safe_streak >= int(self._cfg.n_to_safe)
            and self._safe_since_t is not None
            and (now - self._safe_since_t) >= float(self._cfg.min_dwell_safe_s)
        )
        unsafe_ready = self._unsafe_streak >= int(self._cfg.n_to_unsafe)
        dwell_s = now - self._state_entered_t

        if self._state == Decision.UNCERTAIN:
            if unsafe_ready:
                self._transition(Decision.UNSAFE, now)
            elif safe_ready:
                self._transition(Decision.SAFE, now)
            return self._state

        if self._state == Decision.SAFE:
            # Leaving SAFE must be immediate (never hold GREEN on doubt/hazard).
            if raw == Decision.UNSAFE:
                target = Decision.UNSAFE if unsafe_ready else Decision.UNCERTAIN
                self._transition(target, now)
            elif not stay_ok:
                self._transition(Decision.UNCERTAIN, now)
            return self._state

        # Current state is UNSAFE: enforce minimum dwell time.
        if raw == Decision.UNSAFE:
            return self._state

        if dwell_s < float(self._cfg.min_dwell_unsafe_s):
            return self._state

        if safe_ready:
            self._transition(Decision.SAFE, now)
        else:
            self._transition(Decision.UNCERTAIN, now)
        return self._state
