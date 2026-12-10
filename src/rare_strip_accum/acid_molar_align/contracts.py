"""Public contracts for high-baseline molar acidity centering and moment statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AlignRule:
    """Versioned reference anchors and stability floors for molar acidity scaling."""

    rule_version: str = "v1"
    ref_acidity_anchor: float = 2.5
    ref_acidity_scale: float = 0.5
    target_strip_rate: float = 0.92
    ref_partition_anchor: float = 1.65
    ref_partition_scale: float = 0.25
    variance_floor: float = 1e-18
    acidity_grad_gain: float = 0.65
    strip_grad_gain: float = 1.35

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "ref_acidity_anchor": self.ref_acidity_anchor,
            "ref_acidity_scale": self.ref_acidity_scale,
            "target_strip_rate": self.target_strip_rate,
            "ref_partition_anchor": self.ref_partition_anchor,
            "ref_partition_scale": self.ref_partition_scale,
            "variance_floor": self.variance_floor,
            "acidity_grad_gain": self.acidity_grad_gain,
            "strip_grad_gain": self.strip_grad_gain,
        }


@dataclass(frozen=True)
class StageMomentStats:
    """Shifted-center moment summary for one mixer-settler stage bucket."""

    stage_id: int
    active_count: int
    masked_count: int
    anchor_acidity: float
    mean_acidity: float
    variance_acidity: float
    std_acidity: float
    mean_strip_rate: float
    mean_partition_ratio: float
    zero_variance: bool
    empty_bucket: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "anchor_acidity": self.anchor_acidity,
            "mean_acidity": self.mean_acidity,
            "variance_acidity": self.variance_acidity,
            "std_acidity": self.std_acidity,
            "mean_strip_rate": self.mean_strip_rate,
            "mean_partition_ratio": self.mean_partition_ratio,
            "zero_variance": self.zero_variance,
            "empty_bucket": self.empty_bucket,
        }


@dataclass(frozen=True)
class AlignedStageFeature:
    """Per-record batch-invariant aligned feature vector and local gradient."""

    sample_id: str
    stage_id: int
    shard_id: str
    sample_ts_ms: int
    is_active: bool
    is_late: bool
    acidity_centered: float
    strip_residual: float
    partition_centered: float
    local_gradient: float
    phase_sep_sec: float
    turbidity_ntu: float
    oa_ratio: float
    rule_version: str


@dataclass(frozen=True)
class AcidAlignBatchResult:
    """Output bundle containing per-record aligned features and per-stage moments."""

    batch_id: str
    rule_version: str
    features: tuple[AlignedStageFeature, ...]
    stage_stats: dict[int, StageMomentStats]
    active_feature_count: int
    masked_feature_count: int
    zero_variance_stages: tuple[int, ...]
    empty_stages: tuple[int, ...]

    def summary(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "rule_version": self.rule_version,
            "active_feature_count": self.active_feature_count,
            "masked_feature_count": self.masked_feature_count,
            "stage_count": len(self.stage_stats),
            "zero_variance_stages": list(self.zero_variance_stages),
            "empty_stages": list(self.empty_stages),
        }
