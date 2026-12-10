"""Overflow/underflow-safe emulsion drift detection and stage quarantine service."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from ..cascade_shard_sum.contracts import CascadeReduceSnapshot, StageFixedAccumulator
from .contracts import (
    EmulsionGateDecision,
    EmulsionGateRule,
    StageRiskAssessment,
)


class EmulsionDriftGateService:
    """Evaluates third-phase emulsion drift and isolates outlier mixer-settler stages."""

    def __init__(self, rule: EmulsionGateRule | None = None) -> None:
        self._rule = rule or EmulsionGateRule()
        self._validate_rule(self._rule)

    @property
    def rule(self) -> EmulsionGateRule:
        return self._rule

    def update_rule(self, rule: EmulsionGateRule) -> None:
        if rule.temperature <= 0.0:
            raise ValueError("EmulsionGateRule.temperature must be strictly positive")
        self._validate_rule(rule)
        self._rule = rule

    @staticmethod
    def smooth_attenuation(
        value: float,
        onset: float,
        extreme: float,
        curve: str = "smoothstep",
    ) -> float:
        """Monotone bounded warning weight in ``[0, 1]``.

        Returns ``1`` at/below ``onset`` (full correction authority), ``0`` at/above
        ``extreme`` (hard fence), and a continuous smooth/linear fade in between.
        Pure arithmetic on finite scalars, so it is immune to exponential overflow.
        """
        if not (math.isfinite(value) and math.isfinite(onset) and math.isfinite(extreme)):
            raise ValueError("warning band thresholds and value must be finite")
        if onset < 0.0 or extreme < 0.0:
            raise ValueError("warning band thresholds must be non-negative")
        if extreme < onset:
            raise ValueError("extreme endpoint must be >= warning onset")
        if extreme == onset:
            # Degenerate step band: at/below the onset keeps full authority.
            return 1.0 if value <= onset else 0.0
        if value <= onset:
            return 1.0
        if value >= extreme:
            return 0.0
        x = (value - onset) / (extreme - onset)
        if curve == "linear":
            fade = x
        elif curve == "smoothstep":
            fade = x * x * (3.0 - 2.0 * x)
        else:
            raise ValueError(f"Unknown warning curve: {curve!r}")
        return max(0.0, min(1.0, 1.0 - fade))

    def control_weight_for_assessment(
        self,
        assessment: StageRiskAssessment,
        rule: EmulsionGateRule | None = None,
    ) -> float:
        """Absolute per-stage warning scale for O/A and acid-flow updates.

        The weight is computed only from this stage's own readings and rule band, so
        an extreme emulsion stage can never suppress its next stage's independent
        adjustment. A hard-quarantined stage always receives exactly ``0.0``.
        """
        active_rule = rule or self._rule
        if assessment.is_quarantined:
            return 0.0
        turb_weight = self.smooth_attenuation(
            assessment.mean_turbidity_ntu,
            active_rule.warning_turbidity_ntu,
            active_rule.extreme_turbidity_ntu,
            active_rule.warning_curve,
        )
        sep_weight = self.smooth_attenuation(
            assessment.mean_phase_sep_sec,
            active_rule.warning_phase_sep_sec,
            active_rule.extreme_phase_sep_sec,
            active_rule.warning_curve,
        )
        logit_weight = self.smooth_attenuation(
            assessment.severity_logit,
            active_rule.warning_logit_threshold,
            active_rule.emulsion_logit_threshold,
            active_rule.warning_curve,
        )
        return min(turb_weight, sep_weight, logit_weight)

    def warning_control_weights(
        self,
        decision: EmulsionGateDecision,
        rule: EmulsionGateRule | None = None,
    ) -> dict[int, float]:
        """Resolve the absolute ``[0, 1]`` control weight for every assessed stage."""
        active_rule = rule or self._rule
        if decision.control_weights:
            return {sid: float(w) for sid, w in decision.control_weights.items()}
        return {
            sid: self.control_weight_for_assessment(assessment, active_rule)
            for sid, assessment in decision.assessments.items()
        }

    def warning_weight(
        self,
        decision: EmulsionGateDecision,
        stage_id: int,
        rule: EmulsionGateRule | None = None,
    ) -> float:
        """Return the independent warning control weight for one stage."""
        weights = self.warning_control_weights(decision, rule)
        return float(weights.get(stage_id, 1.0))

    def apply_warning_control(
        self,
        stage_gradients: Mapping[int, float],
        decision: EmulsionGateDecision,
    ) -> dict[int, float]:
        """Scale each stage gradient by its own absolute warning control weight."""
        weights = self.warning_control_weights(decision)
        return {
            sid: float(stage_gradients[sid]) * weights.get(sid, 1.0)
            for sid in sorted(stage_gradients)
        }

    def normalize_extreme_logits(
        self,
        logits: Sequence[float],
        temperature: float = 1.0,
    ) -> tuple[float, ...]:
        """Compute shifted-max normalized exponential weights immune to overflow/underflow."""
        if temperature <= 0.0:
            raise ValueError("temperature must be strictly positive")
        if not logits:
            return ()

        scaled = [float(val) / temperature for val in logits]
        if any(not math.isfinite(val) for val in scaled):
            raise ValueError("All severity logits must be finite numbers")

        max_val = max(scaled)
        # Subtracting max_val ensures every exponent <= 0.0 and at least one equals 1.0.
        exps = [math.exp(val - max_val) for val in scaled]
        denom = math.fsum(exps)
        return tuple(val / denom for val in exps)

    def evaluate_snapshot(
        self,
        snapshot: CascadeReduceSnapshot,
        rule: EmulsionGateRule | None = None,
    ) -> EmulsionGateDecision:
        """Score every active stage, normalize risk weights, and quarantine outliers."""
        active_rule = rule or self._rule
        if active_rule.temperature <= 0.0:
            raise ValueError("temperature must be strictly positive")
        self._validate_rule(active_rule)

        active_stages = [
            (sid, acc)
            for sid, acc in sorted(snapshot.stage_accumulators.items())
            if acc.active_count > 0
        ]
        if not active_stages:
            return EmulsionGateDecision(
                rule_version=active_rule.rule_version,
                assessments={},
                healthy_stage_ids=(),
                quarantined_stage_ids=(),
                healthy_stage_weights={},
                max_severity_logit=0.0,
                risk_entropy=0.0,
                control_weights={},
            )

        raw_logits: list[float] = []
        stage_reasons: dict[int, str] = {}

        for sid, acc in active_stages:
            logit = self._score_stage_logit(acc, active_rule)
            raw_logits.append(logit)
            stage_reasons[sid] = self._check_quarantine_reason(acc, logit, active_rule)

        risk_weights = self.normalize_extreme_logits(raw_logits, active_rule.temperature)
        risk_entropy = self._compute_entropy(risk_weights)

        healthy_pairs: list[tuple[int, float]] = []
        quarantined_ids: list[int] = []
        for idx, (sid, _) in enumerate(active_stages):
            if stage_reasons[sid]:
                quarantined_ids.append(sid)
            else:
                # Lower severity logit receives higher healthy stability weight.
                healthy_pairs.append((sid, -raw_logits[idx]))

        healthy_weights: dict[int, float] = {}
        if healthy_pairs:
            norm_healthy = self.normalize_extreme_logits(
                [score for _, score in healthy_pairs],
                temperature=active_rule.temperature,
            )
            for (sid, _), weight in zip(healthy_pairs, norm_healthy):
                healthy_weights[sid] = weight

        assessments: dict[int, StageRiskAssessment] = {}
        control_weights: dict[int, float] = {}
        for idx, (sid, acc) in enumerate(active_stages):
            reason = stage_reasons[sid]
            is_quarantined = bool(reason)
            # Build a provisional assessment first so the curve sees its final fields.
            assessment_kwargs = dict(
                stage_id=sid,
                active_count=acc.active_count,
                mean_phase_sep_sec=acc.mean_phase_sep_sec(),
                mean_turbidity_ntu=acc.mean_turbidity_ntu(),
                mean_oa_ratio=acc.mean_oa_ratio(),
                severity_logit=raw_logits[idx],
                risk_attention_weight=risk_weights[idx],
                healthy_update_weight=healthy_weights.get(sid, 0.0),
                is_quarantined=is_quarantined,
                quarantine_reason=reason,
            )
            provisional = StageRiskAssessment(**assessment_kwargs)
            control_weight = self.control_weight_for_assessment(provisional, active_rule)
            control_weights[sid] = control_weight
            assessments[sid] = StageRiskAssessment(
                **assessment_kwargs, control_weight=control_weight
            )

        return EmulsionGateDecision(
            rule_version=active_rule.rule_version,
            assessments=assessments,
            healthy_stage_ids=tuple(sid for sid, _ in healthy_pairs),
            quarantined_stage_ids=tuple(quarantined_ids),
            healthy_stage_weights=healthy_weights,
            max_severity_logit=max(raw_logits),
            risk_entropy=risk_entropy,
            control_weights=control_weights,
        )

    def filter_healthy_gradients(
        self,
        stage_gradients: Mapping[int, float],
        decision: EmulsionGateDecision,
    ) -> dict[int, float]:
        """Zero out quarantined stage gradients and weight healthy stages."""
        filtered: dict[int, float] = {}
        for sid in sorted(stage_gradients):
            weight = decision.healthy_stage_weights.get(sid, 0.0)
            filtered[sid] = stage_gradients[sid] * weight if weight > 0.0 else 0.0
        return filtered

    def _score_stage_logit(
        self,
        acc: StageFixedAccumulator,
        rule: EmulsionGateRule,
    ) -> float:
        sep_excess = acc.mean_phase_sep_sec() - rule.phase_sep_baseline_sec
        turb_excess = acc.mean_turbidity_ntu() - rule.turbidity_baseline_ntu
        oa_dev = abs(acc.mean_oa_ratio() - rule.target_oa_ratio)
        acid_abs = abs(acc.mean_acidity_centered())
        return (
            rule.sep_weight * sep_excess
            + rule.turbidity_weight * turb_excess
            + rule.oa_deviation_weight * oa_dev
            + rule.acidity_residual_weight * acid_abs
        )

    def _check_quarantine_reason(
        self,
        acc: StageFixedAccumulator,
        logit: float,
        rule: EmulsionGateRule,
    ) -> str:
        reasons: list[str] = []
        if acc.mean_phase_sep_sec() >= rule.max_phase_sep_sec:
            reasons.append("phase_sep_timeout")
        if acc.mean_turbidity_ntu() >= rule.max_turbidity_ntu:
            reasons.append("turbidity_spike")
        if logit >= rule.emulsion_logit_threshold:
            reasons.append("emulsion_logit_breach")
        return ",".join(reasons)

    def _compute_entropy(self, weights: Sequence[float]) -> float:
        terms = [-w * math.log(w) for w in weights if w > 0.0]
        return math.fsum(terms) if terms else 0.0

    def _validate_rule(self, rule: EmulsionGateRule) -> None:
        if rule.temperature <= 0.0:
            raise ValueError("EmulsionGateRule.temperature must be strictly positive")
        if rule.warning_curve not in {"linear", "smoothstep"}:
            raise ValueError("warning_curve must be 'linear' or 'smoothstep'")
        if rule.warning_turbidity_ntu < 0.0 or rule.extreme_turbidity_ntu < 0.0:
            raise ValueError("turbidity warning band thresholds must be non-negative")
        if rule.warning_phase_sep_sec < 0.0 or rule.extreme_phase_sep_sec < 0.0:
            raise ValueError("phase-sep warning band thresholds must be non-negative")
        if rule.extreme_turbidity_ntu < rule.warning_turbidity_ntu:
            raise ValueError("extreme_turbidity_ntu must be >= warning_turbidity_ntu")
        if rule.extreme_phase_sep_sec < rule.warning_phase_sep_sec:
            raise ValueError("extreme_phase_sep_sec must be >= warning_phase_sep_sec")
        if rule.warning_logit_threshold > rule.emulsion_logit_threshold:
            raise ValueError(
                "warning_logit_threshold must be <= emulsion_logit_threshold"
            )
        for name in (
            "phase_sep_baseline_sec", "max_phase_sep_sec", "turbidity_baseline_ntu",
            "max_turbidity_ntu", "target_oa_ratio",
        ):
            if not math.isfinite(float(getattr(rule, name))):
                raise ValueError(f"{name} must be finite")
