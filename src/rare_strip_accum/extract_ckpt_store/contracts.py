"""Public contracts for SQLite WAL rule bundles, commits, and checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..acid_molar_align.contracts import AlignRule
from ..cascade_shard_sum.contracts import BatchFixedDelta, StageFixedAccumulator
from ..emulsion_drift_gate.contracts import EmulsionGateRule
from ..mixer_stage_intake.contracts import IntakeRule
from ..organic_ratio_step.contracts import RatioStepRule, StageControlParams


class OptimisticLockError(RuntimeError):
    """Raised when a checkpoint write observes a stale revision under BEGIN IMMEDIATE."""


@dataclass(frozen=True)
class ExtractRuleBundle:
    """Cohesive rule version propagated across intake, align, drift gate, and step."""

    rule_version: str
    intake_rule: IntakeRule
    align_rule: AlignRule
    gate_rule: EmulsionGateRule
    step_rule: RatioStepRule
    is_active: bool = True

    @classmethod
    def default_v1(cls) -> "ExtractRuleBundle":
        return cls("v1", IntakeRule("v1"), AlignRule("v1"), EmulsionGateRule("v1"), RatioStepRule("v1"), True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "is_active": self.is_active,
            "intake_rule": self.intake_rule.to_dict(),
            "align_rule": self.align_rule.to_dict(),
            "gate_rule": self.gate_rule.to_dict(),
            "step_rule": self.step_rule.to_dict(),
        }


@dataclass(frozen=True)
class StageCommitRecord:
    """Auditable idempotent batch commit stored in stage_commits."""

    batch_key: str
    rule_version: str
    revision: int
    status: str
    payload_digest: str
    active_count: int
    masked_count: int
    quarantined_count: int
    watermark_ms: int
    delta: BatchFixedDelta
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key, "rule_version": self.rule_version, "revision": self.revision,
            "status": self.status, "payload_digest": self.payload_digest,
            "active_count": self.active_count, "masked_count": self.masked_count,
            "quarantined_count": self.quarantined_count, "watermark_ms": self.watermark_ms,
            "created_at_ms": self.created_at_ms,
        }


@dataclass(frozen=True)
class CascadeCheckpointRecord:
    """Authoritative persisted snapshot stored in cascade_checkpoints."""

    revision: int
    rule_version: str
    watermark_ms: int
    step_index: int
    state_digest: str
    stage_accumulators: dict[int, StageFixedAccumulator]
    stage_params: dict[int, StageControlParams]
    created_at_ms: int
    # Unflushed micro-batch control window (fixed-point gradient sums/counts and
    # pending batch count). Restored after an interruption so resume reproduces the
    # exact same flush as a continuous run. Empty dict when the window was flushed.
    pending_state: dict[str, Any] | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "revision": self.revision, "rule_version": self.rule_version,
            "watermark_ms": self.watermark_ms, "step_index": self.step_index,
            "state_digest": self.state_digest, "stage_count": len(self.stage_accumulators),
            "param_count": len(self.stage_params), "created_at_ms": self.created_at_ms,
            "pending_batches": int((self.pending_state or {}).get("micro_batches_pending", 0)),
        }


@dataclass(frozen=True)
class CommitReceipt:
    """Outcome of an idempotent optimistic-locked batch commit."""

    batch_key: str
    revision: int
    is_duplicate_replay: bool
    rule_version: str
    state_digest: str


@dataclass(frozen=True)
class RollbackReceipt:
    """Outcome of rolling back active rule version and restoring its checkpoint."""

    previous_version: str
    restored_version: str
    new_revision: int
    restored_checkpoint: CascadeCheckpointRecord
