"""High-baseline molar acidity alignment service with cancellation protection."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence

from ..mixer_stage_intake.contracts import IntakeBatchResult, NormalizedStageRecord
from .contracts import (
    AcidAlignBatchResult,
    AlignRule,
    AlignedStageFeature,
    StageMomentStats,
)


class AcidMolarAlignService:
    """Centers high-baseline acidity readings and guards zero-variance/empty stages."""

    def __init__(self, rule: AlignRule | None = None) -> None:
        self._rule = rule or AlignRule()

    @property
    def rule(self) -> AlignRule:
        return self._rule

    def update_rule(self, rule: AlignRule) -> None:
        """Apply a new versioned alignment rule."""
        self._validate_rule(rule)
        self._rule = rule

    def align_batch(
        self,
        intake: IntakeBatchResult,
        rule: AlignRule | None = None,
    ) -> AcidAlignBatchResult:
        """Align all records from an intake batch and compute shifted stage moments."""
        active_rule = rule or self._rule
        self._validate_rule(active_rule)

        by_stage_active: dict[int, list[NormalizedStageRecord]] = defaultdict(list)
        by_stage_masked: dict[int, int] = defaultdict(int)
        stage_ids: set[int] = set()

        features: list[AlignedStageFeature] = []
        active_count = 0
        masked_count = 0

        for rec in intake.records:
            sid = rec.sample.stage_id
            stage_ids.add(sid)
            if not rec.is_active:
                by_stage_masked[sid] += 1
                masked_count += 1
                features.append(self._zero_feature(rec, active_rule.rule_version))
                continue

            by_stage_active[sid].append(rec)
            active_count += 1
            features.append(self._align_active_record(rec, active_rule))

        stage_stats: dict[int, StageMomentStats] = {}
        zero_var_stages: list[int] = []
        empty_stages: list[int] = []

        for sid in sorted(stage_ids):
            stats = self.compute_shifted_stage_stats(
                stage_id=sid,
                active_records=by_stage_active.get(sid, ()),
                masked_count=by_stage_masked.get(sid, 0),
                variance_floor=active_rule.variance_floor,
            )
            stage_stats[sid] = stats
            if stats.empty_bucket:
                empty_stages.append(sid)
            elif stats.zero_variance:
                zero_var_stages.append(sid)

        return AcidAlignBatchResult(
            batch_id=intake.batch_id,
            rule_version=active_rule.rule_version,
            features=tuple(features),
            stage_stats=stage_stats,
            active_feature_count=active_count,
            masked_feature_count=masked_count,
            zero_variance_stages=tuple(zero_var_stages),
            empty_stages=tuple(empty_stages),
        )

    def compute_shifted_stage_stats(
        self,
        stage_id: int,
        active_records: Sequence[NormalizedStageRecord],
        masked_count: int = 0,
        variance_floor: float = 1e-18,
    ) -> StageMomentStats:
        """Compute shifted-anchor mean and population variance free of cancellation."""
        count = len(active_records)
        if count == 0:
            return StageMomentStats(
                stage_id=stage_id,
                active_count=0,
                masked_count=masked_count,
                anchor_acidity=0.0,
                mean_acidity=0.0,
                variance_acidity=0.0,
                std_acidity=0.0,
                mean_strip_rate=0.0,
                mean_partition_ratio=0.0,
                zero_variance=True,
                empty_bucket=True,
            )

        # Anchor on the exact minimum active reading so shifts remain small and ordered.
        acidities = [rec.sample.molar_acidity for rec in active_records]
        anchor = min(acidities)
        shifted = [val - anchor for val in acidities]
        mean_shift = math.fsum(shifted) / count
        mean_acidity = anchor + mean_shift

        sq_diffs = [(delta - mean_shift) * (delta - mean_shift) for delta in shifted]
        raw_variance = math.fsum(sq_diffs) / count
        if raw_variance < 0.0:
            raw_variance = 0.0

        zero_variance = raw_variance <= variance_floor
        variance = 0.0 if zero_variance else raw_variance
        std_acidity = 0.0 if zero_variance else math.sqrt(variance)

        strip_anchor = min(rec.sample.strip_rate for rec in active_records)
        mean_strip = strip_anchor + (
            math.fsum(rec.sample.strip_rate - strip_anchor for rec in active_records)
            / count
        )
        part_anchor = min(rec.sample.partition_ratio for rec in active_records)
        mean_part = part_anchor + (
            math.fsum(rec.sample.partition_ratio - part_anchor for rec in active_records)
            / count
        )

        return StageMomentStats(
            stage_id=stage_id,
            active_count=count,
            masked_count=masked_count,
            anchor_acidity=anchor,
            mean_acidity=mean_acidity,
            variance_acidity=variance,
            std_acidity=std_acidity,
            mean_strip_rate=mean_strip,
            mean_partition_ratio=mean_part,
            zero_variance=zero_variance,
            empty_bucket=False,
        )

    def safe_standardize(self, value: float, stats: StageMomentStats) -> float:
        """Standardize a value against stage stats with zero-variance/empty guard."""
        if stats.empty_bucket or stats.zero_variance or stats.std_acidity <= 0.0:
            return 0.0
        return (value - stats.mean_acidity) / stats.std_acidity

    def _align_active_record(
        self,
        rec: NormalizedStageRecord,
        rule: AlignRule,
    ) -> AlignedStageFeature:
        sample = rec.sample
        acidity_centered = (sample.molar_acidity - rule.ref_acidity_anchor) / rule.ref_acidity_scale
        strip_residual = rule.target_strip_rate - sample.strip_rate
        partition_centered = (
            (sample.partition_ratio - rule.ref_partition_anchor) / rule.ref_partition_scale
        )
        local_gradient = (
            rule.acidity_grad_gain * acidity_centered
            + rule.strip_grad_gain * strip_residual
            - 0.20 * partition_centered
        )
        return AlignedStageFeature(
            sample_id=sample.sample_id,
            stage_id=sample.stage_id,
            shard_id=sample.shard_id,
            sample_ts_ms=sample.sample_ts_ms,
            is_active=True,
            is_late=rec.is_late,
            acidity_centered=acidity_centered,
            strip_residual=strip_residual,
            partition_centered=partition_centered,
            local_gradient=local_gradient,
            phase_sep_sec=sample.phase_sep_sec,
            turbidity_ntu=sample.turbidity_ntu,
            oa_ratio=sample.oa_ratio,
            rule_version=rule.rule_version,
        )

    def _zero_feature(
        self,
        rec: NormalizedStageRecord,
        rule_version: str,
    ) -> AlignedStageFeature:
        sample = rec.sample
        return AlignedStageFeature(
            sample_id=sample.sample_id,
            stage_id=sample.stage_id,
            shard_id=sample.shard_id,
            sample_ts_ms=sample.sample_ts_ms,
            is_active=False,
            is_late=rec.is_late,
            acidity_centered=0.0,
            strip_residual=0.0,
            partition_centered=0.0,
            local_gradient=0.0,
            phase_sep_sec=0.0,
            turbidity_ntu=0.0,
            oa_ratio=0.0,
            rule_version=rule_version,
        )

    def _validate_rule(self, rule: AlignRule) -> None:
        if rule.ref_acidity_scale <= 0.0 or rule.ref_partition_scale <= 0.0:
            raise ValueError("Reference alignment scales must be strictly positive")
        if rule.variance_floor < 0.0:
            raise ValueError("variance_floor must be non-negative")
