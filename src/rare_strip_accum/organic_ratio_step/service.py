"""Micro-batch gradient accumulation service with norm clipping and version isolation."""

from __future__ import annotations

import math
import threading
from typing import Any, Mapping

from ..cascade_shard_sum.contracts import BatchFixedDelta, from_fixed_point
from ..emulsion_drift_gate.contracts import EmulsionGateDecision
from .contracts import (
    PendingAccumState,
    RatioStepRule,
    RatioUpdateResult,
    StageControlParams,
)


class OrganicRatioStepService:
    """Accumulates fixed-point stage gradients across micro-batches and updates O/A ratios.

    All public mutating calls are serialized by an internal re-entrant lock, so several
    sampler threads may concurrently fold split shard batches into the same window; the
    exact integer accumulators and the single deterministic flush make the resulting
    setpoints identical to one whole-batch submission.
    """

    def __init__(self, rule: RatioStepRule | None = None) -> None:
        self._rule = rule or RatioStepRule()
        self._validate_rule(self._rule)
        self._lock = threading.RLock()
        self._step_index: int = 0
        self._params: dict[int, StageControlParams] = {}
        self._pending_grad_fp: dict[int, int] = {}
        self._pending_counts: dict[int, int] = {}
        self._pending_batches: int = 0
        self._discarded_stale_batches: int = 0
        self._last_quarantined: tuple[int, ...] = ()
        self._last_control_weights: dict[int, float] = {}

    @property
    def rule(self) -> RatioStepRule:
        return self._rule

    @property
    def step_index(self) -> int:
        return self._step_index

    def current_params(self) -> dict[int, StageControlParams]:
        with self._lock:
            return {sid: self._params[sid] for sid in sorted(self._params)}

    def pending_state(self) -> PendingAccumState:
        with self._lock:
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
        with self._lock:
            self._validate_rule(new_rule)
            discarded = self._pending_batches
            self._discarded_stale_batches += discarded
            self._pending_grad_fp.clear()
            self._pending_counts.clear()
            self._pending_batches = 0
            self._last_quarantined = ()
            self._last_control_weights = {}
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
        with self._lock:
            self._validate_rule(rule)
            discarded = self._pending_batches
            self._discarded_stale_batches += discarded
            self._pending_grad_fp.clear()
            self._pending_counts.clear()
            self._pending_batches = 0
            self._last_quarantined = ()
            self._last_control_weights = {}
            self._rule = rule
            self._step_index = max(0, int(step_index))
            self._params = {int(sid): val for sid, val in params.items()}
            return discarded

    def restore_pending_state(self, raw: Mapping[str, Any] | None) -> int:
        """Restore an unflushed fixed-point window from a checkpoint after interruption.

        The pending integer accumulators are the exact commutative/associative state of
        the batches processed before the interruption, so resuming produces the same
        flush as an uninterrupted run. Returns the restored pending batch count.
        """
        if not raw:
            return 0
        with self._lock:
            embedded_version = raw.get("rule_version")
            if embedded_version is not None and str(embedded_version) != self._rule.rule_version:
                # Never resurrect a buffer bound to a different rule version.
                return 0
            grads = raw.get("stage_grad_sum_fp", {})
            counts = raw.get("stage_sample_counts", {})
            self._pending_grad_fp = {
                int(sid): int(value) for sid, value in dict(grads).items()
            }
            self._pending_counts = {
                int(sid): int(value) for sid, value in dict(counts).items()
            }
            restored_batches = max(0, int(raw.get("micro_batches_pending", 0)))
            self._pending_batches = restored_batches
            return restored_batches

    def accumulate_delta(
        self,
        delta: BatchFixedDelta,
        gate_decision: EmulsionGateDecision | None = None,
    ) -> PendingAccumState:
        """Fold one fixed-point batch delta into version-bound pending gradient buffers."""
        with self._lock:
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
            if gate_decision is not None:
                self._last_control_weights = {
                    int(sid): float(weight)
                    for sid, weight in gate_decision.control_weights.items()
                }
            else:
                self._last_control_weights = {}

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

    def apply_if_ready(
        self,
        force: bool = False,
        control_weights: Mapping[int, float] | None = None,
    ) -> RatioUpdateResult:
        """Flush accumulated micro-batch gradients once accum_steps is reached or forced."""
        with self._lock:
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
            return self.flush_step(control_weights)

    def flush_step(
        self,
        control_weights: Mapping[int, float] | None = None,
    ) -> RatioUpdateResult:
        """Apply exact mean gradient step with norm clipping, lr decay, and warning scale.

        When ``control_weights`` is omitted the weights attached to the most recent
        accumulated gate decision are used, so the classic
        ``accumulate_delta(delta, decision)`` -> ``flush_step()`` flow is warning-aware.
        """
        with self._lock:
            effective_weights = (
                control_weights if control_weights is not None else self._last_control_weights
            )
            return self._flush_locked(effective_weights)

    def _flush_locked(
        self,
        control_weights: Mapping[int, float] | None = None,
    ) -> RatioUpdateResult:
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
                warning_weights={},
                held_stages=(),
            )

        weights = self._resolve_weights(control_weights, mean_grads)

        raw_norm = math.sqrt(math.fsum(g * g for g in mean_grads.values()))
        clip_factor = 1.0
        if raw_norm > self._rule.max_grad_norm and raw_norm > 0.0:
            clip_factor = self._rule.max_grad_norm / raw_norm
        clipped_norm = raw_norm * clip_factor

        zero_weight_skipped: list[int] = []
        steady_held: list[int] = []
        for sid, grad in mean_grads.items():
            warning_weight = weights[sid]
            if warning_weight <= 0.0:
                # Extreme turbidity / hard fence for THIS stage only; neighboring
                # stages are processed independently below.
                zero_weight_skipped.append(sid)
                continue
            if grad == 0.0:
                # Flat steady-state reading at target: no control signal, keep setpoint.
                steady_held.append(sid)
                continue
            clipped_grad = grad * clip_factor
            scaled_grad = clipped_grad * warning_weight
            prev = self._params.get(
                sid,
                StageControlParams(
                    stage_id=sid,
                    oa_ratio=self._rule.default_oa_ratio,
                    acid_flow_lpm=self._rule.default_acid_flow,
                ),
            )
            next_oa = self._clamp(
                prev.oa_ratio - effective_lr * scaled_grad,
                self._rule.min_oa_ratio,
                self._rule.max_oa_ratio,
            )
            next_flow = self._clamp(
                prev.acid_flow_lpm + effective_lr * 0.5 * scaled_grad,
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

        skipped = tuple(sorted(set(self._last_quarantined) | set(zero_weight_skipped)))
        return RatioUpdateResult(
            rule_version=self._rule.rule_version,
            step_index=self._step_index,
            applied=True,
            effective_lr=effective_lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            clip_factor=clip_factor,
            updated_stages=self.current_params(),
            skipped_quarantined_stages=skipped,
            mean_gradients=mean_grads,
            warning_weights={sid: weights[sid] for sid in sorted(mean_grads)},
            held_stages=tuple(sorted(steady_held)),
        )

    @staticmethod
    def _resolve_weights(
        control_weights: Mapping[int, float] | None,
        mean_grads: Mapping[int, float],
    ) -> dict[int, float]:
        resolved: dict[int, float] = {}
        raw_weights = dict(control_weights or {})
        for sid in mean_grads:
            try:
                weight = float(raw_weights.get(sid, 1.0))
            except (TypeError, ValueError):
                weight = 1.0
            if not math.isfinite(weight):
                weight = 1.0
            resolved[sid] = max(0.0, min(1.0, weight))
        return resolved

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
