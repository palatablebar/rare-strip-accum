"""Micro-batch gradient accumulation service with norm clipping and version isolation."""

from __future__ import annotations

import math
from typing import Mapping

from ..cascade_shard_sum.contracts import BatchFixedDelta, from_fixed_point
from ..emulsion_drift_gate.contracts import EmulsionGateDecision
from .contracts import (
    PendingAccumState,
    RatioStepRule,
    RatioUpdateResult,
    StageControlParams,
)


class OrganicRatioStepService:
    """Accumulates fixed-point stage gradients across micro-batches and updates O/A ratios."""

    def __init__(self, rule: RatioStepRule | None = None) -> None:
        self._rule = rule or RatioStepRule()
        self._validate_rule(self._rule)
        self._step_index: int = 0
        self._params: dict[int, StageControlParams] = {}
        self._pending_grad_fp: dict[int, int] = {}
        self._pending_counts: dict[int, int] = {}
        self._pending_batches: int = 0
        self._discarded_stale_batches: int = 0
        self._last_quarantined: tuple[int, ...] = ()

    @property
    def rule(self) -> RatioStepRule:
        return self._rule

    @property
    def step_index(self) -> int:
        return self._step_index

    def current_params(self) -> dict[int, StageControlParams]:
        return {sid: self._params[sid] for sid in sorted(self._params)}

    def pending_state(self) -> PendingAccumState:
        return PendingAccumState(
            rule_version=self._rule.rule_version,
            micro_batches_pending=self._pending_batches,
            stage_grad_sum_fp=dict(self._pending_grad_fp),
            stage_sample_counts=dict(self._pending_counts),
            discarded_stale_batches=self._discarded_stale_batches,
        )

    def switch_rule_version(
        self,
        new_rule: RatioStepRule,
        preserve_params: bool = True,
    ) -> int:
        """Switch active rule version and discard any pending stale-version gradients."""
        self._validate_rule(new_rule)
        discarded = self._pending_batches
        self._discarded_stale_batches += discarded
        self._pending_grad_fp.clear()
        self._pending_counts.clear()
        self._pending_batches = 0
        self._last_quarantined = ()
        self._rule = new_rule
        if not preserve_params:
            self._params.clear()
            self._step_index = 0
        return discarded

    def restore_state(
        self,
        rule: RatioStepRule,
        step_index: int,
        params: Mapping[int, StageControlParams],
    ) -> int:
        """Restore committed stage parameters on rollback and isolate dirty buffers."""
        self._validate_rule(rule)
        discarded = self._pending_batches
        self._discarded_stale_batches += discarded
        self._pending_grad_fp.clear()
        self._pending_counts.clear()
        self._pending_batches = 0
        self._last_quarantined = ()
        self._rule = rule
        self._step_index = max(0, int(step_index))
        self._params = {int(sid): val for sid, val in params.items()}
        return discarded

    def accumulate_delta(
        self,
        delta: BatchFixedDelta,
        gate_decision: EmulsionGateDecision | None = None,
    ) -> PendingAccumState:
        """Fold one fixed-point batch delta into version-bound pending gradient buffers."""
        if delta.rule_version != self._rule.rule_version:
            raise ValueError(
                f"Version mismatch: optimizer={self._rule.rule_version}, delta={delta.rule_version}"
            )
        if gate_decision is not None and gate_decision.rule_version != self._rule.rule_version:
            raise ValueError(
                f"Gate version mismatch: optimizer={self._rule.rule_version}, "
                f"gate={gate_decision.rule_version}"
            )

        quarantined = set(gate_decision.quarantined_stage_ids) if gate_decision else set()
        self._last_quarantined = tuple(sorted(quarantined))

        for sid, acc in sorted(delta.stage_deltas.items()):
            if acc.active_count <= 0 or sid in quarantined:
                continue
            self._pending_grad_fp[sid] = self._pending_grad_fp.get(sid, 0) + acc.gradient_sum_fp
            self._pending_counts[sid] = self._pending_counts.get(sid, 0) + acc.active_count
            if sid not in self._params:
                self._params[sid] = StageControlParams(
                    stage_id=sid,
                    oa_ratio=self._rule.default_oa_ratio,
                    acid_flow_lpm=self._rule.default_acid_flow,
                )

        self._pending_batches += 1
        return self.pending_state()

    def apply_if_ready(self, force: bool = False) -> RatioUpdateResult:
        """Flush accumulated micro-batch gradients once accum_steps is reached or forced."""
        if not force and self._pending_batches < self._rule.accum_steps:
            return RatioUpdateResult(
                rule_version=self._rule.rule_version,
                step_index=self._step_index,
                applied=False,
                effective_lr=self._current_lr(),
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                clip_factor=1.0,
                updated_stages=self.current_params(),
                skipped_quarantined_stages=self._last_quarantined,
                mean_gradients={},
            )
        return self.flush_step()

    def flush_step(self) -> RatioUpdateResult:
        """Apply exact mean gradient step with L2 norm clipping and lr decay schedule."""
        mean_grads: dict[int, float] = {}
        for sid in sorted(self._pending_counts):
            cnt = self._pending_counts[sid]
            if cnt > 0:
                mean_grads[sid] = from_fixed_point(self._pending_grad_fp[sid]) / cnt

        effective_lr = self._current_lr()
        if not mean_grads:
            self._pending_grad_fp.clear()
            self._pending_counts.clear()
            self._pending_batches = 0
            return RatioUpdateResult(
                rule_version=self._rule.rule_version,
                step_index=self._step_index,
                applied=False,
                effective_lr=effective_lr,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                clip_factor=1.0,
                updated_stages=self.current_params(),
                skipped_quarantined_stages=self._last_quarantined,
                mean_gradients={},
            )

        raw_norm = math.sqrt(math.fsum(g * g for g in mean_grads.values()))
        clip_factor = 1.0
        if raw_norm > self._rule.max_grad_norm and raw_norm > 0.0:
            clip_factor = self._rule.max_grad_norm / raw_norm
        clipped_norm = raw_norm * clip_factor

        for sid, grad in mean_grads.items():
            clipped_grad = grad * clip_factor
            prev = self._params.get(
                sid,
                StageControlParams(
                    stage_id=sid,
                    oa_ratio=self._rule.default_oa_ratio,
                    acid_flow_lpm=self._rule.default_acid_flow,
                ),
            )
            next_oa = self._clamp(
                prev.oa_ratio - effective_lr * clipped_grad,
                self._rule.min_oa_ratio,
                self._rule.max_oa_ratio,
            )
            next_flow = self._clamp(
                prev.acid_flow_lpm + effective_lr * 0.5 * clipped_grad,
                self._rule.min_acid_flow,
                self._rule.max_acid_flow,
            )
            self._params[sid] = StageControlParams(
                stage_id=sid,
                oa_ratio=next_oa,
                acid_flow_lpm=next_flow,
            )

        self._step_index += 1
        self._pending_grad_fp.clear()
        self._pending_counts.clear()
        self._pending_batches = 0

        return RatioUpdateResult(
            rule_version=self._rule.rule_version,
            step_index=self._step_index,
            applied=True,
            effective_lr=effective_lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            clip_factor=clip_factor,
            updated_stages=self.current_params(),
            skipped_quarantined_stages=self._last_quarantined,
            mean_gradients=mean_grads,
        )

    def _current_lr(self) -> float:
        return self._rule.base_lr / (1.0 + self._rule.lr_decay * self._step_index)

    def _clamp(self, value: float, low: float, high: float) -> float:
        return max(low, min(high, value))

    def _validate_rule(self, rule: RatioStepRule) -> None:
        if rule.accum_steps < 1:
            raise ValueError("accum_steps must be >= 1")
        if rule.base_lr <= 0.0 or rule.max_grad_norm <= 0.0:
            raise ValueError("base_lr and max_grad_norm must be strictly positive")
        if rule.min_oa_ratio > rule.max_oa_ratio:
            raise ValueError("min_oa_ratio cannot exceed max_oa_ratio")
        if rule.min_acid_flow > rule.max_acid_flow:
            raise ValueError("min_acid_flow cannot exceed max_acid_flow")
