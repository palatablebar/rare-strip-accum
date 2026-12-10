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

    @property
    def rule(self) -> EmulsionGateRule:
        return self._rule

    def update_rule(self, rule: EmulsionGateRule) -> None:
        if rule.temperature <= 0.0:
            raise ValueError("EmulsionGateRule.temperature must be strictly positive")
        self._rule = rule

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
        for idx, (sid, acc) in enumerate(active_stages):
            reason = stage_reasons[sid]
            assessments[sid] = StageRiskAssessment(
                stage_id=sid,
                active_count=acc.active_count,
                mean_phase_sep_sec=acc.mean_phase_sep_sec(),
                mean_turbidity_ntu=acc.mean_turbidity_ntu(),
                mean_oa_ratio=acc.mean_oa_ratio(),
                severity_logit=raw_logits[idx],
                risk_attention_weight=risk_weights[idx],
                healthy_update_weight=healthy_weights.get(sid, 0.0),
                is_quarantined=bool(reason),
                quarantine_reason=reason,
            )

        return EmulsionGateDecision(
            rule_version=active_rule.rule_version,
            assessments=assessments,
            healthy_stage_ids=tuple(sid for sid, _ in healthy_pairs),
            quarantined_stage_ids=tuple(quarantined_ids),
            healthy_stage_weights=healthy_weights,
            max_severity_logit=max(raw_logits),
            risk_entropy=risk_entropy,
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
