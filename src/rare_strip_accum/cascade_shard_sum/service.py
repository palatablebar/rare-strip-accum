"""Exact fixed-point shard reduction service with bounded retraction ring."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from typing import Iterable, Mapping, Sequence

from ..acid_molar_align.contracts import AcidAlignBatchResult, AlignedStageFeature
from .contracts import (
    BatchFixedDelta,
    CascadeReduceSnapshot,
    RetractionOutcome,
    StageFixedAccumulator,
    to_fixed_point,
)


class CascadeShardSumService:
    """Reduces aligned stage features using exact 10**9 scaled integer accumulators."""

    def __init__(self, rule_version: str = "v1", max_retract_history: int = 256) -> None:
        if max_retract_history < 1:
            raise ValueError("max_retract_history must be >= 1")
        self._rule_version = rule_version
        self._max_retract_history = max_retract_history
        self._stages: dict[int, StageFixedAccumulator] = {}
        self._delta_ring: deque[str] = deque()
        self._deltas: dict[str, BatchFixedDelta] = {}
        self._retracted_ids: set[str] = set()

    @property
    def rule_version(self) -> str:
        return self._rule_version

    def reduce_features(
        self,
        batch_id: str,
        features: Iterable[AlignedStageFeature],
        rule_version: str | None = None,
    ) -> BatchFixedDelta:
        """Pure stateless reduction of one batch or shard into fixed-point deltas."""
        active_ver = rule_version or self._rule_version
        local_acc: dict[int, StageFixedAccumulator] = {}
        total_active = 0
        for feat in features:
            if not feat.is_active:
                continue
            delta = StageFixedAccumulator(
                stage_id=feat.stage_id,
                active_count=1,
                acidity_centered_fp=to_fixed_point(feat.acidity_centered),
                acidity_sq_fp=to_fixed_point(feat.acidity_centered * feat.acidity_centered),
                strip_residual_fp=to_fixed_point(feat.strip_residual),
                partition_centered_fp=to_fixed_point(feat.partition_centered),
                gradient_sum_fp=to_fixed_point(feat.local_gradient),
                oa_ratio_sum_fp=to_fixed_point(feat.oa_ratio),
                phase_sep_sum_fp=to_fixed_point(feat.phase_sep_sec),
                turbidity_sum_fp=to_fixed_point(feat.turbidity_ntu),
            )
            prev = local_acc.get(feat.stage_id)
            local_acc[feat.stage_id] = delta if prev is None else prev.add(delta)
            total_active += 1
        return BatchFixedDelta(batch_id, active_ver, local_acc, total_active)

    def apply_aligned_batch(
        self, aligned: AcidAlignBatchResult
    ) -> tuple[BatchFixedDelta, CascadeReduceSnapshot]:
        """Reduce and fold an aligned batch into live cascade fixed-point state."""
        if aligned.rule_version != self._rule_version:
            raise ValueError(f"Rule version mismatch: {self._rule_version} != {aligned.rule_version}")
        delta = self.reduce_features(aligned.batch_id, aligned.features, aligned.rule_version)
        return delta, self.apply_delta(delta)

    def apply_delta(self, delta: BatchFixedDelta) -> CascadeReduceSnapshot:
        """Fold a pre-reduced shard delta into the live fixed-point state."""
        if delta.rule_version != self._rule_version:
            raise ValueError(f"Rule version mismatch: {self._rule_version} != {delta.rule_version}")
        for sid, stage_delta in delta.stage_deltas.items():
            prev = self._stages.get(sid)
            self._stages[sid] = stage_delta if prev is None else prev.add(stage_delta)
        self._record_delta_bounded(delta)
        return self.snapshot()

    def merge_shard_deltas(
        self,
        merged_batch_id: str,
        shard_deltas: Sequence[BatchFixedDelta],
        rule_version: str | None = None,
    ) -> BatchFixedDelta:
        """Associatively combine multiple independent shard deltas into one delta."""
        active_ver = rule_version or self._rule_version
        merged: dict[int, StageFixedAccumulator] = {}
        total_active = 0
        for delta in shard_deltas:
            if delta.rule_version != active_ver:
                raise ValueError(f"Shard rule mismatch: {active_ver} != {delta.rule_version}")
            total_active += delta.active_count
            for sid, acc in delta.stage_deltas.items():
                prev = merged.get(sid)
                merged[sid] = acc if prev is None else prev.add(acc)
        return BatchFixedDelta(merged_batch_id, active_ver, merged, total_active)

    def retract_batch(
        self, batch_id: str, external_delta: BatchFixedDelta | None = None
    ) -> RetractionOutcome:
        """Exact integer subtraction of a previously committed late shard batch."""
        if batch_id in self._retracted_ids:
            return RetractionOutcome(batch_id, False, "already_retracted", (), self.snapshot())
        delta = external_delta or self._deltas.pop(batch_id, None)
        if delta is None:
            return RetractionOutcome(batch_id, False, "delta_not_found", (), self.snapshot())
        if delta.rule_version != self._rule_version:
            return RetractionOutcome(batch_id, False, "rule_version_mismatch", (), self.snapshot())

        affected: list[int] = []
        for sid, stage_delta in sorted(delta.stage_deltas.items()):
            prev = self._stages.get(sid)
            if prev is None:
                continue
            updated = prev.subtract(stage_delta)
            if updated.active_count <= 0:
                self._stages.pop(sid, None)
            else:
                self._stages[sid] = updated
            affected.append(sid)
        self._retracted_ids.add(batch_id)
        return RetractionOutcome(batch_id, True, "retracted_ok", tuple(affected), self.snapshot())

    def restore_state(
        self, rule_version: str, stage_accumulators: Mapping[int, StageFixedAccumulator]
    ) -> CascadeReduceSnapshot:
        """Reset live fixed-point accumulators to an authoritative checkpoint."""
        self._rule_version = rule_version
        self._stages = {int(sid): acc for sid, acc in stage_accumulators.items() if acc.active_count > 0}
        self._delta_ring.clear()
        self._deltas.clear()
        self._retracted_ids.clear()
        return self.snapshot()

    def reset_for_version(self, rule_version: str) -> CascadeReduceSnapshot:
        """Isolate accumulators when switching active rule version."""
        return self.restore_state(rule_version=rule_version, stage_accumulators={})

    def snapshot(self) -> CascadeReduceSnapshot:
        ordered = {sid: self._stages[sid] for sid in sorted(self._stages)}
        total_active = sum(acc.active_count for acc in ordered.values())
        payload = {
            "rule_version": self._rule_version,
            "stages": {str(sid): acc.to_dict() for sid, acc in ordered.items()},
        }
        digest = hashlib.sha256(
            json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ).hexdigest()[:24]
        return CascadeReduceSnapshot(
            self._rule_version, total_active, ordered, digest, len(self._deltas)
        )

    def _record_delta_bounded(self, delta: BatchFixedDelta) -> None:
        if delta.batch_id in self._deltas:
            self._deltas[delta.batch_id] = delta
            return
        self._deltas[delta.batch_id] = delta
        self._delta_ring.append(delta.batch_id)
        while len(self._delta_ring) > self._max_retract_history:
            self._deltas.pop(self._delta_ring.popleft(), None)
