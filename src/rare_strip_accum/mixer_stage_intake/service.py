"""Service implementation for causal intake, wash masking, and canonical ordering."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Sequence

from .contracts import (
    IntakeBatchResult,
    IntakeRule,
    NormalizedStageRecord,
    StageSample,
    StageStatus,
)


class MixerStageIntakeService:
    """Validates, masks, fences, and deterministically orders stage telemetry."""

    def __init__(self, rule: IntakeRule | None = None) -> None:
        self._rule = rule or IntakeRule()

    @property
    def rule(self) -> IntakeRule:
        return self._rule

    def update_rule(self, rule: IntakeRule) -> None:
        """Switch active intake rule version without mutating prior snapshots."""
        self._rule = rule

    def ingest_batch(
        self,
        batch_id: str,
        samples: Iterable[StageSample],
        watermark_ms: int,
        rule: IntakeRule | None = None,
    ) -> IntakeBatchResult:
        """Run causal watermark fencing, deduplication, masking, and canonical sorting."""
        active_rule = rule or self._rule
        raw_list = list(samples)
        if not batch_id.strip():
            raise ValueError("batch_id must be a non-empty string")
        if watermark_ms < 0:
            raise ValueError("watermark_ms must be non-negative")

        deduped, duplicate_ids = self._deduplicate_canonical(raw_list)
        accepted: list[NormalizedStageRecord] = []
        active: list[NormalizedStageRecord] = []
        masked: list[NormalizedStageRecord] = []
        quarantined_future: list[StageSample] = []

        future_cutoff = watermark_ms + active_rule.max_future_skew_ms
        late_cutoff = watermark_ms - active_rule.late_horizon_ms

        for sample in self._canonical_order(deduped):
            if sample.sample_ts_ms > future_cutoff:
                quarantined_future.append(sample)
                continue

            mask_reason = self._evaluate_mask_reason(sample, active_rule)
            is_active = mask_reason == ""
            is_late = sample.sample_ts_ms < late_cutoff
            record = NormalizedStageRecord(
                sample=sample,
                is_active=is_active,
                is_late=is_late,
                mask_reason=mask_reason,
                rule_version=active_rule.rule_version,
            )
            accepted.append(record)
            if is_active:
                active.append(record)
            else:
                masked.append(record)

        digest = self._compute_digest(active, active_rule.rule_version)
        return IntakeBatchResult(
            batch_id=batch_id,
            rule_version=active_rule.rule_version,
            watermark_ms=watermark_ms,
            records=tuple(accepted),
            active_records=tuple(active),
            masked_records=tuple(masked),
            quarantined_future_records=tuple(quarantined_future),
            duplicate_sample_ids=tuple(sorted(duplicate_ids)),
            payload_digest=digest,
        )

    def advance_watermark(
        self,
        current_watermark_ms: int,
        observed_timestamps_ms: Sequence[int],
        max_advance_ms: int | None = None,
    ) -> int:
        """Advance watermark monotonically while respecting optional step ceiling."""
        if not observed_timestamps_ms:
            return current_watermark_ms
        highest = max(observed_timestamps_ms)
        if highest <= current_watermark_ms:
            return current_watermark_ms
        if max_advance_ms is not None and max_advance_ms >= 0:
            return min(highest, current_watermark_ms + max_advance_ms)
        return highest

    def _deduplicate_canonical(
        self,
        samples: Sequence[StageSample],
    ) -> tuple[list[StageSample], list[str]]:
        """Choose identical survivors for duplicate sample_ids regardless of arrival order."""
        ordered = sorted(
            samples,
            key=lambda s: (s.sample_id, s.sample_ts_ms, s.stage_id, s.shard_id),
        )
        unique: list[StageSample] = []
        dup_ids: list[str] = []
        seen: set[str] = set()
        for sample in ordered:
            if sample.sample_id in seen:
                dup_ids.append(sample.sample_id)
                continue
            seen.add(sample.sample_id)
            unique.append(sample)
        return unique, dup_ids

    def _canonical_order(self, samples: Sequence[StageSample]) -> list[StageSample]:
        return sorted(
            samples,
            key=lambda s: (s.stage_id, s.sample_ts_ms, s.sample_id, s.shard_id),
        )

    def _evaluate_mask_reason(self, sample: StageSample, rule: IntakeRule) -> str:
        if sample.stage_id < 0:
            return "invalid_stage_id"
        if sample.is_padding or sample.status == StageStatus.PADDING:
            return "padding_slot"
        if sample.status == StageStatus.WASHING:
            return "stage_washing"
        if sample.status == StageStatus.IDLE:
            return "stage_idle"
        if sample.status == StageStatus.SENSOR_FAULT:
            return "sensor_fault"

        numeric_fields = (
            sample.molar_acidity,
            sample.strip_rate,
            sample.partition_ratio,
            sample.oa_ratio,
            sample.phase_sep_sec,
            sample.turbidity_ntu,
        )
        if any(not math.isfinite(val) for val in numeric_fields):
            return "non_finite_value"
        if (
            sample.molar_acidity <= rule.missing_sentinel
            or sample.strip_rate <= rule.missing_sentinel
            or sample.partition_ratio <= rule.missing_sentinel
        ):
            return "missing_sentinel"
        if not (rule.min_valid_acidity <= sample.molar_acidity <= rule.max_valid_acidity):
            return "acidity_out_of_range"
        if not (rule.min_valid_strip <= sample.strip_rate <= rule.max_valid_strip):
            return "strip_rate_out_of_range"
        return ""

    def _compute_digest(
        self,
        active_records: Sequence[NormalizedStageRecord],
        rule_version: str,
    ) -> str:
        canonical_payload = [
            (
                rec.sample.stage_id,
                rec.sample.sample_ts_ms,
                rec.sample.sample_id,
                f"{rec.sample.molar_acidity:.9f}",
                f"{rec.sample.strip_rate:.9f}",
                f"{rec.sample.partition_ratio:.9f}",
            )
            for rec in active_records
        ]
        blob = json.dumps(
            {"rule_version": rule_version, "active": canonical_payload},
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:24]
