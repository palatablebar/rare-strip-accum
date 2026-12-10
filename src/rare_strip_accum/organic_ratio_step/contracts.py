"""Public contracts for micro-batch gradient accumulation and O/A ratio updates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RatioStepRule:
    """Versioned optimizer hyperparameters and physical safety clamps for O/A control."""

    rule_version: str = "v1"
    accum_steps: int = 4
    base_lr: float = 0.08
    lr_decay: float = 0.05
    max_grad_norm: float = 2.5
    default_oa_ratio: float = 1.25
    min_oa_ratio: float = 0.60
    max_oa_ratio: float = 2.40
    default_acid_flow: float = 12.0
    min_acid_flow: float = 4.0
    max_acid_flow: float = 28.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "accum_steps": self.accum_steps,
            "base_lr": self.base_lr,
            "lr_decay": self.lr_decay,
            "max_grad_norm": self.max_grad_norm,
            "default_oa_ratio": self.default_oa_ratio,
            "min_oa_ratio": self.min_oa_ratio,
            "max_oa_ratio": self.max_oa_ratio,
            "default_acid_flow": self.default_acid_flow,
            "min_acid_flow": self.min_acid_flow,
            "max_acid_flow": self.max_acid_flow,
        }


@dataclass(frozen=True)
class StageControlParams:
    """Current organic-to-aqueous ratio and stripping acid flow setpoint for one stage."""

    stage_id: int
    oa_ratio: float
    acid_flow_lpm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "oa_ratio": self.oa_ratio,
            "acid_flow_lpm": self.acid_flow_lpm,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "StageControlParams":
        return cls(
            stage_id=int(raw["stage_id"]),
            oa_ratio=float(raw["oa_ratio"]),
            acid_flow_lpm=float(raw["acid_flow_lpm"]),
        )


@dataclass(frozen=True)
class PendingAccumState:
    """Snapshot of pending fixed-point micro-batch gradient buffers."""

    rule_version: str
    micro_batches_pending: int
    stage_grad_sum_fp: dict[int, int]
    stage_sample_counts: dict[int, int]
    discarded_stale_batches: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "micro_batches_pending": self.micro_batches_pending,
            "stage_grad_sum_fp": {str(k): v for k, v in sorted(self.stage_grad_sum_fp.items())},
            "stage_sample_counts": {str(k): v for k, v in sorted(self.stage_sample_counts.items())},
            "discarded_stale_batches": self.discarded_stale_batches,
        }


@dataclass(frozen=True)
class RatioUpdateResult:
    """Result emitted when accumulated micro-batch gradients are flushed into setpoints."""

    rule_version: str
    step_index: int
    applied: bool
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    clip_factor: float
    updated_stages: dict[int, StageControlParams]
    skipped_quarantined_stages: tuple[int, ...]
    mean_gradients: dict[int, float]
    # Per-stage absolute emulsion-warning scale actually applied to this step
    # (1.0 = full correction authority, 0.0 = fence closed). Both O/A and acid
    # flow increments are multiplied by the same stage-local weight.
    warning_weights: dict[int, float] = field(default_factory=dict)
    # Stages whose reading carried no control signal (zero mean gradient, e.g. a
    # flat steady-state tank at target) or whose warning weight closed the fence;
    # their previous setpoints are preserved exactly.
    held_stages: tuple[int, ...] = ()

    def summary(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "step_index": self.step_index,
            "applied": self.applied,
            "effective_lr": self.effective_lr,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "clip_factor": self.clip_factor,
            "updated_stage_count": len(self.updated_stages),
            "skipped_quarantined_stages": list(self.skipped_quarantined_stages),
            "warning_weights": {
                str(sid): round(float(weight), 12)
                for sid, weight in sorted(self.warning_weights.items())
            },
            "held_stages": list(self.held_stages),
        }
