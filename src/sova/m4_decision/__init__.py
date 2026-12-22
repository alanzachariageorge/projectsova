"""M4 Overtaking Decision package (Day 11 rule engine)."""

from sova.m4_decision.confidence import ConfidenceBreakdown, compute_overall_confidence
from sova.m4_decision.reasons import REASON_MESSAGES, ReasonCode, format_reason_summary
from sova.m4_decision.risk import RiskBreakdown, compute_risk
from sova.m4_decision.rules import (
    OncomingEvaluation,
    RuleResult,
    SituationAssessment,
    assess_situation,
    assumed_closing_speed,
    compute_d_required,
    compute_t_total,
    effective_closing_speed,
    evaluate_rules,
)

__all__ = [
    "ConfidenceBreakdown",
    "OncomingEvaluation",
    "REASON_MESSAGES",
    "ReasonCode",
    "RiskBreakdown",
    "RuleResult",
    "SituationAssessment",
    "assess_situation",
    "assumed_closing_speed",
    "compute_d_required",
    "compute_overall_confidence",
    "compute_risk",
    "compute_t_total",
    "effective_closing_speed",
    "evaluate_rules",
    "format_reason_summary",
]
