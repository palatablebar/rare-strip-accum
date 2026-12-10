"""Public contracts for mixer-settler stage sampling intake."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class StageStatus(str, Enum):
    """Operational state of an individual rare-earth mixer-settler stage."""

    ACTIVE = "active"
    WASHING = "washing"
    IDLE = "idle"
    PADDING = "padding"
    SENSOR_FAULT = "sensor_fault"


@dataclass(frozen=True)
class StageSample:
    """Raw stage telemetry measurement emitted by an extraction bank PLC."""

    sample_id: str
    stage_id: int
    shard_id: str
    sample_ts_ms: int
    molar_acidity: float
    strip_rate: float
    partition_ratio: float
    oa_ratio: float
    phase_sep_sec: float = 28.0
    turbidity_ntu: float = 12.0
    status: StageStatus = StageStatus.ACTIVE
    is_padding: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "stage_id": self.stage_id,
            "shard_id": self.shard_id,
            "sample_ts_ms": self.sample_ts_ms,
            "molar_acidity": self.molar_acidity,
            "strip_rate": self.strip_rate,
            "partition_ratio": self.partition_ratio,
            "oa_ratio": self.oa_ratio,
            "phase_sep_sec": self.phase_sep_sec,
            "turbidity_ntu": self.turbidity_ntu,
            "status": self.status.value,
            "is_padding": self.is_padding,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "StageSample":
        raw_status = raw.get("status", StageStatus.ACTIVE.value)
        status = (
            raw_status
            if isinstance(raw_status, StageStatus)
            else StageStatus(str(raw_status).lower())
        )
        return cls(
            sample_id=str(raw["sample_id"]),
            stage_id=int(raw["stage_id"]),
            shard_id=str(raw.get("shard_id", "shard-0")),
            sample_ts_ms=int(raw["sample_ts_ms"]),
            molar_acidity=float(raw["molar_acidity"]),
            strip_rate=float(raw["strip_rate"]),
            partition_ratio=float(raw.get("partition_ratio", 1.0)),
            oa_ratio=float(raw.get("oa_ratio", 1.2)),
            phase_sep_sec=float(raw.get("phase_sep_sec", 28.0)),
            turbidity_ntu=float(raw.get("turbidity_ntu", 12.0)),
            status=status,
            is_padding=bool(raw.get("is_padding", False)),
        )


@dataclass(frozen=True)
class IntakeRule:
    """Version-controlled intake fence and masking parameters."""

    rule_version: str = "v1"
    max_future_skew_ms: int = 0
    late_horizon_ms: int = 30_000
    missing_sentinel: float = -999.0
    min_valid_acidity: float = -1e12
    max_valid_acidity: float = 1e12
    min_valid_strip: float = 0.0
    max_valid_strip: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "max_future_skew_ms": self.max_future_skew_ms,
            "late_horizon_ms": self.late_horizon_ms,
            "missing_sentinel": self.missing_sentinel,
            "min_valid_acidity": self.min_valid_acidity,
            "max_valid_acidity": self.max_valid_acidity,
            "min_valid_strip": self.min_valid_strip,
            "max_valid_strip": self.max_valid_strip,
        }


@dataclass(frozen=True)
class NormalizedStageRecord:
    """Canonicalized stage sample annotated with activity mask and latency flags."""

    sample: StageSample
    is_active: bool
    is_late: bool
    mask_reason: str
    rule_version: str


@dataclass(frozen=True)
class IntakeBatchResult:
    """Structured output of stage intake filtering and canonical ordering."""

    batch_id: str
    rule_version: str
    watermark_ms: int
    records: tuple[NormalizedStageRecord, ...]
    active_records: tuple[NormalizedStageRecord, ...]
    masked_records: tuple[NormalizedStageRecord, ...]
    quarantined_future_records: tuple[StageSample, ...]
    duplicate_sample_ids: tuple[str, ...] = field(default_factory=tuple)
    payload_digest: str = ""

    def summary(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "rule_version": self.rule_version,
            "watermark_ms": self.watermark_ms,
            "total_accepted": len(self.records),
            "active_count": len(self.active_records),
            "masked_count": len(self.masked_records),
            "quarantined_future_count": len(self.quarantined_future_records),
            "duplicate_count": len(self.duplicate_sample_ids),
            "payload_digest": self.payload_digest,
        }
