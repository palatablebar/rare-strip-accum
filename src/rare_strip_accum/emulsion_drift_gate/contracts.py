"""Public contracts for third-phase emulsion drift detection and stage gating."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EmulsionGateRule:
    """Versioned thresholds and sensitivity weights for third-phase emulsion fencing."""

    rule_version: str = "v1"
    phase_sep_baseline_sec: float = 30.0
    max_phase_sep_sec: float = 95.0
    turbidity_baseline_ntu: float = 15.0
    max_turbidity_ntu: float = 80.0
    target_oa_ratio: float = 1.25
    emulsion_logit_threshold: float = 4.5
    temperature: float = 1.0
    sep_weight: float = 0.08
    turbidity_weight: float = 0.06
    acidity_residual_weight: float = 0.85
    oa_deviation_weight: float = 1.20

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "phase_sep_baseline_sec": self.phase_sep_baseline_sec,
            "max_phase_sep_sec": self.max_phase_sep_sec,
            "turbidity_baseline_ntu": self.turbidity_baseline_ntu,
            "max_turbidity_ntu": self.max_turbidity_ntu,
            "target_oa_ratio": self.target_oa_ratio,
            "emulsion_logit_threshold": self.emulsion_logit_threshold,
            "temperature": self.temperature,
            "sep_weight": self.sep_weight,
            "turbidity_weight": self.turbidity_weight,
            "acidity_residual_weight": self.acidity_residual_weight,
            "oa_deviation_weight": self.oa_deviation_weight,
        }


@dataclass(frozen=True)
class StageRiskAssessment:
    """Emulsion severity logit, normalized risk weight, and gate status for one stage."""

    stage_id: int
    active_count: int
    mean_phase_sep_sec: float
    mean_turbidity_ntu: float
    mean_oa_ratio: float
    severity_logit: float
    risk_attention_weight: float
    healthy_update_weight: float
    is_quarantined: bool
    quarantine_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "active_count": self.active_count,
            "mean_phase_sep_sec": self.mean_phase_sep_sec,
            "mean_turbidity_ntu": self.mean_turbidity_ntu,
            "mean_oa_ratio": self.mean_oa_ratio,
            "severity_logit": self.severity_logit,
            "risk_attention_weight": self.risk_attention_weight,
            "healthy_update_weight": self.healthy_update_weight,
            "is_quarantined": self.is_quarantined,
            "quarantine_reason": self.quarantine_reason,
        }


@dataclass(frozen=True)
class EmulsionGateDecision:
    """Cascade-wide emulsion fence verdict propagating safe per-stage update weights."""

    rule_version: str
    assessments: dict[int, StageRiskAssessment]
    healthy_stage_ids: tuple[int, ...]
    quarantined_stage_ids: tuple[int, ...]
    healthy_stage_weights: dict[int, float]
    max_severity_logit: float
    risk_entropy: float

    def summary(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "evaluated_stages": len(self.assessments),
            "healthy_stage_ids": list(self.healthy_stage_ids),
            "quarantined_stage_ids": list(self.quarantined_stage_ids),
            "max_severity_logit": self.max_severity_logit,
            "risk_entropy": self.risk_entropy,
        }
