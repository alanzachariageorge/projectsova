"""Public entry point for M4 Overtaking Decision (Day 12).

Combines the pure Day 11 rule engine (``rules.py``) with the asymmetric
hysteresis FSM (``fsm.py``) and freshness watchdog (``watchdog.py``).
Any exception, missing/stale input, or invalid state yields ``UNCERTAIN``.
"""

from __future__ import annotations

import logging
import math
from typing import Collection

from sova.config import SovaConfig
from sova.m4_decision.fsm import OvertakingFSM
from sova.m4_decision.reasons import ReasonCode
from sova.m4_decision.rules import evaluate_rules
from sova.m4_decision.watchdog import Watchdog
from sova.types import Decision, M3Output, M4Output

logger = logging.getLogger(__name__)


class OvertakingDecision:
    """Stateful M4 decision engine: rules -> FSM -> watchdog -> ``M4Output``."""

    def __init__(self, cfg: SovaConfig) -> None:
        self._cfg = cfg
        self._fsm = OvertakingFSM(cfg.m4.fsm)
        self._watchdog = Watchdog(cfg.m4.stale_s)
        self._last_frame_id: int = 0
        self._last_t: float = 0.0

    @property
    def fsm(self) -> OvertakingFSM:
        return self._fsm

    @property
    def watchdog(self) -> Watchdog:
        return self._watchdog

    @property
    def state_changes(self) -> int:
        return self._fsm.state_changes

    def reset(self) -> None:
        """Reset FSM and watchdog to startup ``UNCERTAIN`` state."""
        self._fsm.reset()
        self._watchdog.reset()
        self._last_frame_id = 0
        self._last_t = 0.0

    def _safe_uncertain_output(
        self,
        *,
        frame_id: int,
        t: float,
        reason: str,
        ok: bool,
    ) -> M4Output:
        safe_t = float(t) if math.isfinite(t) else 0.0
        final = self._fsm.force_uncertain(safe_t)
        return M4Output(
            frame_id=max(0, int(frame_id)),
            t=safe_t,
            raw=Decision.UNCERTAIN,
            final=final,
            risk=0.0,
            confidence=0.0,
            d_required_m=None,
            d_available_m=None,
            reasons=(reason,),
            fsm_state=self._fsm.state.value,
            ok=ok,
        )

    def check_watchdog(self, now_t: float) -> M4Output | None:
        """Return fail-safe ``UNCERTAIN`` output if no fresh M3 input arrived.

        Returns ``None`` when input is still fresh within ``config.m4.stale_s``.
        """
        if not self._watchdog.is_stale(now_t):
            return None
        return self._safe_uncertain_output(
            frame_id=self._last_frame_id,
            t=now_t,
            reason=ReasonCode.STALE_INPUT.value,
            ok=True,
        )

    def process(
        self,
        m3: M3Output,
        *,
        now_t: float | None = None,
        lane_conf: float | None = None,
        lane_synthetic: bool = False,
        m1_ok: bool = True,
        m2_ok: bool = True,
        confirmed_track_ids: Collection[int] | None = None,
    ) -> M4Output:
        """Process one ``M3Output`` snapshot into a filtered ``M4Output``.

        Never raises; any internal error returns ``ok=False`` and ``UNCERTAIN``.
        """
        frame_id = 0
        t_val = 0.0
        try:
            frame_id = int(m3.frame_id)
            t_val = float(m3.t)
            if not math.isfinite(t_val):
                return self._safe_uncertain_output(
                    frame_id=frame_id,
                    t=0.0,
                    reason=ReasonCode.MODULE_FAILED.value,
                    ok=False,
                )

            ref_now = t_val if now_t is None else float(now_t)
            if not math.isfinite(ref_now):
                return self._safe_uncertain_output(
                    frame_id=frame_id,
                    t=t_val,
                    reason=ReasonCode.STALE_INPUT.value,
                    ok=False,
                )

            # Check freshness of this packet relative to caller clock (if supplied).
            if now_t is not None:
                age_s = ref_now - t_val
                if age_s < 0.0 or age_s > float(self._cfg.m4.stale_s):
                    self._last_frame_id = frame_id
                    self._last_t = ref_now
                    return self._safe_uncertain_output(
                        frame_id=frame_id,
                        t=t_val,
                        reason=ReasonCode.STALE_INPUT.value,
                        ok=True,
                    )

            # Evaluate pure safety-first rules.
            rule_result = evaluate_rules(
                m3,
                self._cfg,
                now_t=now_t,
                lane_conf=lane_conf,
                lane_synthetic=lane_synthetic,
                m1_ok=m1_ok,
                m2_ok=m2_ok,
                confirmed_track_ids=confirmed_track_ids,
            )

            # Feed watchdog only on fresh, valid module input.
            if m3.ok and m1_ok and m2_ok:
                self._watchdog.feed(t_val)
            self._last_frame_id = frame_id
            self._last_t = t_val

            # Advance FSM (asymmetric hysteresis + dwell times).
            final_decision = self._fsm.update(
                rule_result.decision,
                t_val,
                d_available_m=rule_result.d_available_m,
                d_required_m=rule_result.d_required_m,
            )

            return M4Output(
                frame_id=frame_id,
                t=t_val,
                raw=rule_result.decision,
                final=final_decision,
                risk=rule_result.risk,
                confidence=rule_result.confidence,
                d_required_m=rule_result.d_required_m,
                d_available_m=rule_result.d_available_m,
                reasons=rule_result.reason_codes,
                fsm_state=self._fsm.state.value,
                ok=True,
            )
        except Exception:
            logger.exception("OvertakingDecision.process failed; reverting to UNCERTAIN")
            return self._safe_uncertain_output(
                frame_id=frame_id,
                t=t_val,
                reason=ReasonCode.MODULE_FAILED.value,
                ok=False,
            )
