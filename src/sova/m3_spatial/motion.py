"""Relative speed, TTC with uncertainty propagation, and finite-difference cross-check.

Sign convention (matching AGENTS.md and docs/INTERFACES.md):
- ``v_rel = (d_t - d_{t-dt}) / dt``. NEGATIVE means closing.
- ``TTC = -d / v_rel`` ONLY when ``v_rel < -eps_v_closing_mps`` and ``d > 0``;
  otherwise ``ttc_s = None`` and ``ttc_valid = False``.
- Never outputs a negative or non-finite (NaN / Inf) TTC.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Iterable

from sova.m3_spatial.kalman import KalmanResult


@dataclass(frozen=True)
class MotionEstimate:
    """Filtered distance, relative speed, finite-difference check, and TTC."""

    dist_filtered_m: float | None
    v_rel_mps: float | None
    v_rel_fd_mps: float | None
    ttc_s: float | None
    ttc_sigma_s: float | None
    ttc_valid: bool


def compute_ttc(
    dist_m: float | None,
    v_rel_mps: float | None,
    *,
    eps_v_closing_mps: float,
    d_var: float = 0.0,
    v_var: float = 0.0,
    dv_cov: float = 0.0,
) -> tuple[float | None, float | None, bool]:
    """Compute ``(ttc_s, ttc_sigma_s, ttc_valid)`` with first-order uncertainty.

    For ``TTC(d, v) = -d / v`` (valid only when ``v < -eps_v_closing_mps``):
        d(TTC)/dd = -1 / v
        d(TTC)/dv =  d / v^2
        var_TTC   = var_d / v^2 + d^2 * var_v / v^4 - 2 * d * cov_dv / v^3
    """
    if dist_m is None or v_rel_mps is None:
        return (None, None, False)
    d = float(dist_m)
    v = float(v_rel_mps)
    if not (math.isfinite(d) and math.isfinite(v)):
        return (None, None, False)
    if d <= 0.0:
        return (None, None, False)
    if v >= -max(0.0, float(eps_v_closing_mps)):
        return (None, None, False)

    ttc = -d / v
    if not (math.isfinite(ttc) and ttc > 0.0):
        return (None, None, False)

    v2 = v * v
    v3 = v2 * v
    v4 = v2 * v2
    var_ttc = (float(d_var) / v2) + ((d * d) * float(v_var) / v4) - (2.0 * d * float(dv_cov) / v3)
    if math.isfinite(var_ttc) and var_ttc >= 0.0:
        sigma_ttc: float | None = math.sqrt(var_ttc)
    else:
        sigma_ttc = None
    return (float(ttc), sigma_ttc, True)


class MotionEstimator:
    """Computes KF-based ``v_rel``, finite-difference cross-check, and TTC per track."""

    def __init__(self, *, eps_v_closing_mps: float, fd_window_s: float) -> None:
        self.eps_v_closing_mps = float(eps_v_closing_mps)
        self.fd_window_s = max(0.05, float(fd_window_s))
        self._history: dict[int, deque[tuple[float, float]]] = {}

    def reset(self) -> None:
        self._history.clear()

    def prune(self, active_track_ids: Iterable[int]) -> None:
        keep = set(int(tid) for tid in active_track_ids)
        for tid in list(self._history.keys()):
            if tid not in keep:
                del self._history[tid]

    def _update_fd(self, track_id: int, t: float, d_meas_or_filt: float | None) -> float | None:
        buf = self._history.get(track_id)
        if buf is None:
            buf = deque()
            self._history[track_id] = buf

        if d_meas_or_filt is not None and math.isfinite(d_meas_or_filt):
            if not buf or t > buf[-1][0] + 1e-9:
                buf.append((float(t), float(d_meas_or_filt)))
            elif t < buf[-1][0] - 1e-9:
                buf.clear()
                buf.append((float(t), float(d_meas_or_filt)))

        cutoff = float(t) - self.fd_window_s
        while len(buf) > 2 and buf[0][0] < cutoff:
            buf.popleft()

        if len(buf) < 2:
            return None
        t0, d0 = buf[0]
        t1, d1 = buf[-1]
        dt = t1 - t0
        if dt <= 1e-3:
            return None
        v_fd = (d1 - d0) / dt
        return float(v_fd) if math.isfinite(v_fd) else None

    def estimate(
        self,
        track_id: int,
        t: float,
        kf_res: KalmanResult | None,
        *,
        raw_dist_m: float | None = None,
    ) -> MotionEstimate:
        """Compute motion state from a Kalman snapshot and raw distance history."""
        if kf_res is None:
            v_fd = self._update_fd(track_id, t, raw_dist_m)
            return MotionEstimate(
                dist_filtered_m=None,
                v_rel_mps=None,
                v_rel_fd_mps=v_fd,
                ttc_s=None,
                ttc_sigma_s=None,
                ttc_valid=False,
            )

        d_filt = kf_res.dist_m
        v_rel: float | None = kf_res.vel_mps if kf_res.update_count >= 2 else None
        v_fd = self._update_fd(track_id, t, raw_dist_m if raw_dist_m is not None else d_filt)

        if v_rel is None:
            return MotionEstimate(
                dist_filtered_m=d_filt,
                v_rel_mps=None,
                v_rel_fd_mps=v_fd,
                ttc_s=None,
                ttc_sigma_s=None,
                ttc_valid=False,
            )

        ttc_s, ttc_sigma_s, ttc_valid = compute_ttc(
            d_filt,
            v_rel,
            eps_v_closing_mps=self.eps_v_closing_mps,
            d_var=kf_res.d_var,
            v_var=kf_res.v_var,
            dv_cov=kf_res.dv_cov,
        )
        return MotionEstimate(
            dist_filtered_m=d_filt,
            v_rel_mps=v_rel,
            v_rel_fd_mps=v_fd,
            ttc_s=ttc_s,
            ttc_sigma_s=ttc_sigma_s,
            ttc_valid=ttc_valid,
        )
