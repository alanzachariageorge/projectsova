"""2-state constant-velocity Kalman filter (distance, relative velocity) per track.

NumPy-only implementation for Day 10 M3 temporal filtering:
- State vector ``x = [d, v]^T`` (metres, m/s; negative ``v`` = closing).
- Variable ``dt`` from monotonic frame timestamps.
- Process noise driven by acceleration std dev ``config.m3.kf.q_acc``.
- Measurement noise driven by ``sigma_m * config.m3.kf.r_scale``.
- Innovation gating via Normalized Innovation Squared (NIS = y^2 / S) against
  ``config.m3.kf.gate_chi2``, counting total and consecutive rejections.
- Automatic reset when the track is lost longer than
  ``config.m3.kf.reset_lost_frames`` or after repeated gated large jumps
  (``reset_jump_m``, ``reset_max_rejects``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from sova.config import KalmanConfig


@dataclass(frozen=True)
class KalmanResult:
    """Output snapshot of a single track's 2-state distance/velocity filter."""

    dist_m: float
    vel_mps: float
    d_var: float
    v_var: float
    dv_cov: float
    last_nis: float | None
    rejected_last: bool
    total_rejections: int
    consecutive_rejects: int
    was_reset: bool
    update_count: int


class DistanceVelocityKF:
    """2-state constant-velocity Kalman filter for one tracked vehicle."""

    def __init__(self, kf_cfg: KalmanConfig) -> None:
        self.cfg = kf_cfg
        self._x: np.ndarray | None = None  # shape (2,): [d, v]
        self._P: np.ndarray | None = None  # shape (2, 2)
        self._last_t: float | None = None
        self._lost_frames: int = 0
        self._last_nis: float | None = None
        self._total_rejections: int = 0
        self._consecutive_rejects: int = 0
        self._update_count: int = 0

    @property
    def initialized(self) -> bool:
        return self._x is not None and self._P is not None

    @property
    def total_rejections(self) -> int:
        return self._total_rejections

    @property
    def consecutive_rejects(self) -> int:
        return self._consecutive_rejects

    @property
    def lost_frames(self) -> int:
        return self._lost_frames

    @property
    def last_nis(self) -> float | None:
        return self._last_nis

    def reset(self) -> None:
        """Clear filter state completely."""
        self._x = None
        self._P = None
        self._last_t = None
        self._lost_frames = 0
        self._last_nis = None
        self._consecutive_rejects = 0
        self._update_count = 0

    def _init_state(self, t: float, z_m: float, sigma_m: float) -> KalmanResult:
        r_std = max(1e-3, float(sigma_m) * float(self.cfg.r_scale))
        v_std = float(self.cfg.init_vel_sigma_mps)
        self._x = np.array([max(0.0, float(z_m)), 0.0], dtype=np.float64)
        self._P = np.array([[r_std * r_std, 0.0], [0.0, v_std * v_std]], dtype=np.float64)
        self._last_t = float(t)
        self._lost_frames = 0
        self._last_nis = None
        self._consecutive_rejects = 0
        self._update_count = 1
        return self._snapshot(rejected_last=False, was_reset=False)

    def _predict_in_place(self, dt: float) -> None:
        assert self._x is not None and self._P is not None
        if dt <= 0.0:
            return
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        a_var = float(self.cfg.q_acc) * float(self.cfg.q_acc)
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        Q = a_var * np.array(
            [[0.25 * dt4, 0.5 * dt3], [0.5 * dt3, dt2]],
            dtype=np.float64,
        )
        self._x = F @ self._x
        self._x[0] = max(0.0, float(self._x[0]))
        self._P = F @ self._P @ F.T + Q
        self._P = 0.5 * (self._P + self._P.T)

    def _snapshot(self, *, rejected_last: bool, was_reset: bool) -> KalmanResult:
        assert self._x is not None and self._P is not None
        return KalmanResult(
            dist_m=max(0.0, float(self._x[0])),
            vel_mps=float(self._x[1]),
            d_var=max(0.0, float(self._P[0, 0])),
            v_var=max(0.0, float(self._P[1, 1])),
            dv_cov=float(self._P[0, 1]),
            last_nis=self._last_nis,
            rejected_last=rejected_last,
            total_rejections=self._total_rejections,
            consecutive_rejects=self._consecutive_rejects,
            was_reset=was_reset,
            update_count=self._update_count,
        )

    def predict(self, t: float, *, mark_lost: bool = False) -> KalmanResult | None:
        """Advance state to time ``t`` without a measurement."""
        if not self.initialized or self._last_t is None:
            if mark_lost:
                self._lost_frames += 1
            return None

        if mark_lost:
            self._lost_frames += 1
            if self._lost_frames > int(self.cfg.reset_lost_frames):
                self.reset()
                return None

        dt = max(0.0, float(t) - self._last_t)
        if not math.isfinite(dt):
            return None
        self._predict_in_place(dt)
        self._last_t = float(t)
        return self._snapshot(rejected_last=False, was_reset=False)

    def update(
        self,
        t: float,
        z_m: float | None,
        sigma_m: float | None,
        *,
        lost_frames: int = 0,
    ) -> KalmanResult | None:
        """Predict to ``t`` and optionally assimilate measurement ``(z_m, sigma_m)``."""
        t_f = float(t)
        if not math.isfinite(t_f):
            return None

        has_meas = (
            z_m is not None
            and sigma_m is not None
            and math.isfinite(z_m)
            and math.isfinite(sigma_m)
            and z_m >= 0.0
            and sigma_m >= 0.0
        )

        # Reset if the track has been lost longer than allowed.
        was_reset = False
        if self.initialized and lost_frames > int(self.cfg.reset_lost_frames):
            self.reset()
            was_reset = True

        if not has_meas:
            if lost_frames > 0:
                self._lost_frames = max(self._lost_frames + 1, int(lost_frames))
                if self._lost_frames > int(self.cfg.reset_lost_frames):
                    self.reset()
                    return None
            return self.predict(t_f, mark_lost=False)

        assert z_m is not None and sigma_m is not None
        z_val = float(z_m)
        sig_val = float(sigma_m)

        if not self.initialized or self._last_t is None:
            res = self._init_state(t_f, z_val, sig_val)
            return KalmanResult(**{**res.__dict__, "was_reset": was_reset})

        # Predict step using variable dt.
        dt = float(t_f - self._last_t)
        if dt < 0.0 or not math.isfinite(dt):
            self.reset()
            res = self._init_state(t_f, z_val, sig_val)
            return KalmanResult(**{**res.__dict__, "was_reset": True})
        if dt > 0.0:
            self._predict_in_place(dt)
        self._last_t = t_f

        assert self._x is not None and self._P is not None
        r_std = max(1e-3, sig_val * float(self.cfg.r_scale))
        R = r_std * r_std

        # Innovation (H = [1, 0]).
        y = z_val - float(self._x[0])
        S = float(self._P[0, 0]) + R
        if S <= 1e-12 or not math.isfinite(S):
            self.reset()
            res = self._init_state(t_f, z_val, sig_val)
            return KalmanResult(**{**res.__dict__, "was_reset": True})

        nis = (y * y) / S
        self._last_nis = float(nis) if math.isfinite(nis) else None

        # Chi-squared innovation gating.
        if not math.isfinite(nis) or nis > float(self.cfg.gate_chi2):
            self._total_rejections += 1
            self._consecutive_rejects += 1
            # Recover after repeated gated rejections or a confirmed large jump.
            if self._consecutive_rejects >= int(self.cfg.reset_max_rejects) or (
                abs(y) >= float(self.cfg.reset_jump_m) and self._consecutive_rejects >= 2
            ):
                self.reset()
                res = self._init_state(t_f, z_val, sig_val)
                return KalmanResult(**{**res.__dict__, "was_reset": True})
            return self._snapshot(rejected_last=True, was_reset=False)

        # Measurement update (Joseph form for numerical symmetry/PSD).
        K = self._P[:, 0] / S  # shape (2,)
        self._x = self._x + K * y
        self._x[0] = max(0.0, float(self._x[0]))

        I_KH = np.array([[1.0 - K[0], 0.0], [-K[1], 1.0]], dtype=np.float64)
        self._P = I_KH @ self._P @ I_KH.T + np.outer(K, K) * R
        self._P = 0.5 * (self._P + self._P.T)

        self._lost_frames = 0
        self._consecutive_rejects = 0
        self._update_count += 1
        return self._snapshot(rejected_last=False, was_reset=was_reset)


class TrackKalmanBank:
    """Manages one :class:`DistanceVelocityKF` instance per ``track_id``."""

    def __init__(self, kf_cfg: KalmanConfig) -> None:
        self.cfg = kf_cfg
        self._filters: dict[int, DistanceVelocityKF] = {}

    def reset(self) -> None:
        self._filters.clear()

    def prune(self, active_track_ids: Iterable[int]) -> None:
        keep = set(int(tid) for tid in active_track_ids)
        for tid in list(self._filters.keys()):
            if tid not in keep:
                del self._filters[tid]

    def get(self, track_id: int) -> DistanceVelocityKF | None:
        return self._filters.get(int(track_id))

    def update(
        self,
        track_id: int,
        t: float,
        z_m: float | None,
        sigma_m: float | None,
        *,
        lost_frames: int = 0,
    ) -> KalmanResult | None:
        tid = int(track_id)
        kf = self._filters.get(tid)
        if kf is None:
            kf = DistanceVelocityKF(self.cfg)
            self._filters[tid] = kf
        res = kf.update(t, z_m, sigma_m, lost_frames=lost_frames)
        if not kf.initialized:
            del self._filters[tid]
        return res
