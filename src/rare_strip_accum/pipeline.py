"""End-to-end orchestration pipeline unifying all seven rare-earth extraction modules."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Sequence

from .acid_molar_align.contracts import AlignRule
from .acid_molar_align.service import AcidMolarAlignService
from .cascade_shard_sum.service import CascadeShardSumService
from .emulsion_drift_gate.contracts import EmulsionGateDecision, EmulsionGateRule
from .emulsion_drift_gate.service import EmulsionDriftGateService
from .extract_ckpt_store.contracts import ExtractRuleBundle
from .extract_ckpt_store.service import ExtractCkptStoreService
from .mixer_stage_intake.contracts import IntakeRule, StageSample
from .mixer_stage_intake.service import MixerStageIntakeService
from .organic_ratio_step.contracts import RatioStepRule
from .organic_ratio_step.service import OrganicRatioStepService
from .strip_order_probe.contracts import SyntheticCascadeConfig
from .strip_order_probe.service import StripOrderProbeService


class RareStripPipeline:
    """Thread-safe coordinator propagating rule versions and checkpoints across modules."""

    def __init__(self, db_path: str | Path = ":memory:", max_retract_history: int = 256) -> None:
        self._lock = threading.RLock()
        self._store = ExtractCkptStoreService(db_path=db_path)
        active = self._store.get_active_rule_bundle()
        ckpt = self._store.get_latest_checkpoint()

        self._intake = MixerStageIntakeService(active.intake_rule)
        self._align = AcidMolarAlignService(active.align_rule)
        self._shard_sum = CascadeShardSumService(active.rule_version, max_retract_history)
        self._gate = EmulsionDriftGateService(active.gate_rule)
        self._step = OrganicRatioStepService(active.step_rule)
        self._probe = StripOrderProbeService()

        self._watermark_ms = ckpt.watermark_ms
        self._revision = ckpt.revision
        if ckpt.stage_accumulators:
            self._shard_sum.restore_state(ckpt.rule_version, ckpt.stage_accumulators)
        if ckpt.stage_params:
            self._step.restore_state(active.step_rule, ckpt.step_index, ckpt.stage_params)
        self._last_gate: EmulsionGateDecision = self._gate.evaluate_snapshot(self._shard_sum.snapshot())

    @property
    def store(self) -> ExtractCkptStoreService:
        return self._store

    @property
    def probe(self) -> StripOrderProbeService:
        return self._probe

    def close(self) -> None:
        with self._lock:
            self._store.close()

    def activate_rule_bundle(
        self, bundle: ExtractRuleBundle, preserve_params: bool = True
    ) -> dict[str, Any]:
        """Persist and propagate a new rule version across all downstream services."""
        with self._lock:
            stored = self._store.register_rule_bundle(bundle, activate=True)
            self._intake.update_rule(stored.intake_rule)
            self._align.update_rule(stored.align_rule)
            self._gate.update_rule(stored.gate_rule)
            discarded = self._step.switch_rule_version(stored.step_rule, preserve_params=preserve_params)
            self._shard_sum.reset_for_version(stored.rule_version)
            self._last_gate = self._gate.evaluate_snapshot(self._shard_sum.snapshot())
            return {
                "active_rule_version": stored.rule_version,
                "discarded_stale_micro_batches": discarded,
                "revision": self._revision,
            }

    def submit_stage_batch(
        self,
        batch_key: str,
        samples: Sequence[StageSample],
        watermark_ms: int | None = None,
        force_flush: bool = False,
    ) -> dict[str, Any]:
        """Run full intake->align->fixed-sum->gate->step->SQLite checkpoint commit."""
        with self._lock:
            existing = self._store.get_commit(batch_key)
            if existing is not None:
                return {
                    "batch_key": batch_key, "is_duplicate_replay": True, "revision": existing.revision,
                    "rule_version": existing.rule_version, "status": existing.status,
                    "watermark_ms": self._watermark_ms,
                }

            effective_wm = watermark_ms if watermark_ms is not None else self._watermark_ms
            if effective_wm == 0 and samples:
                effective_wm = max(s.sample_ts_ms for s in samples)
            effective_wm = max(self._watermark_ms, effective_wm)

            intake_res = self._intake.ingest_batch(batch_key, samples, effective_wm)
            aligned_res = self._align.align_batch(intake_res)
            delta, snapshot = self._shard_sum.apply_aligned_batch(aligned_res)
            gate_decision = self._gate.evaluate_snapshot(snapshot)
            self._step.accumulate_delta(delta, gate_decision)
            step_res = self._step.apply_if_ready(force=force_flush)

            receipt = self._store.commit_batch_atomic(
                batch_key, self._revision, intake_res.payload_digest, delta, snapshot,
                self._step.current_params(), self._step.step_index, effective_wm,
                len(intake_res.active_records), len(intake_res.masked_records),
                len(intake_res.quarantined_future_records),
            )
            self._revision = receipt.revision
            self._watermark_ms = effective_wm
            self._last_gate = gate_decision
            return {
                "batch_key": batch_key, "is_duplicate_replay": receipt.is_duplicate_replay,
                "revision": receipt.revision, "rule_version": receipt.rule_version,
                "watermark_ms": effective_wm, "state_digest": receipt.state_digest,
                "intake": intake_res.summary(), "align": aligned_res.summary(),
                "emulsion_gate": gate_decision.summary(), "ratio_step": step_res.summary(),
            }

    def retract_stage_batch(self, batch_key: str) -> dict[str, Any]:
        """Retract a previously committed late shard batch with exact integer rollback."""
        with self._lock:
            commit_rec = self._store.get_commit(batch_key)
            if commit_rec is None:
                raise LookupError(f"Unknown batch_key: {batch_key}")
            if commit_rec.status == "RETRACTED":
                return {"batch_key": batch_key, "retracted": False, "reason": "already_retracted", "revision": self._revision}

            outcome = self._shard_sum.retract_batch(batch_key, external_delta=commit_rec.delta)
            if not outcome.retracted:
                return {"batch_key": batch_key, "retracted": False, "reason": outcome.reason, "revision": self._revision}

            new_rev = self._store.mark_batch_retracted(
                batch_key, self._revision, outcome.snapshot, self._step.current_params(),
                self._step.step_index, self._watermark_ms,
            )
            self._revision = new_rev
            self._last_gate = self._gate.evaluate_snapshot(outcome.snapshot)
            return {
                "batch_key": batch_key, "retracted": True,
                "affected_stages": list(outcome.affected_stages),
                "revision": new_rev, "state_digest": outcome.snapshot.state_digest,
            }

    def rollback_version(self, target_rule_version: str) -> dict[str, Any]:
        """Roll back active rule version, restore checkpoint, and isolate dirty buffers."""
        with self._lock:
            receipt = self._store.rollback_to_version(target_rule_version)
            restored = self._store.get_rule_bundle(target_rule_version)
            ckpt = receipt.restored_checkpoint

            self._intake.update_rule(restored.intake_rule)
            self._align.update_rule(restored.align_rule)
            self._gate.update_rule(restored.gate_rule)
            snap = self._shard_sum.restore_state(restored.rule_version, ckpt.stage_accumulators)
            discarded = self._step.restore_state(restored.step_rule, ckpt.step_index, ckpt.stage_params)
            self._revision = receipt.new_revision
            self._watermark_ms = ckpt.watermark_ms
            self._last_gate = self._gate.evaluate_snapshot(snap)
            return {
                "previous_version": receipt.previous_version, "restored_version": receipt.restored_version,
                "revision": receipt.new_revision, "state_digest": snap.state_digest,
                "watermark_ms": self._watermark_ms, "discarded_stale_micro_batches": discarded,
            }

    def get_state_summary(self) -> dict[str, Any]:
        with self._lock:
            snap = self._shard_sum.snapshot()
            return {
                "rule_version": snap.rule_version, "revision": self._revision,
                "watermark_ms": self._watermark_ms, "step_index": self._step.step_index,
                "checkpoint_digest": snap.state_digest, "total_active_count": snap.total_active_count,
                "emulsion_gate": self._last_gate.summary(),
                "pending_accum": self._step.pending_state().to_dict(),
                "stage_params": {str(sid): p.to_dict() for sid, p in self._step.current_params().items()},
            }

    def get_audit_log(self, limit: int = 50) -> dict[str, Any]:
        with self._lock:
            return {
                "active_rule_version": self._store.get_active_rule_bundle().rule_version,
                "available_rule_versions": self._store.list_rule_versions(),
                "latest_checkpoint": self._store.get_latest_checkpoint().summary(),
                "commits": [c.to_dict() for c in self._store.list_audit_commits(limit=limit)],
            }

    def run_fault_replay(self) -> dict[str, Any]:
        """Run parity probe, late retraction, duplicate replay, and rollback isolation."""
        cfg = SyntheticCascadeConfig(
            stage_count=6, samples_per_stage=10, seed=9916,
            include_masked_slots=True, emulsion_spike_stage=5, include_future_outliers=True,
        )
        samples, wm = self._probe.generate_cascade_samples(cfg)
        parity = self._probe.run_five_way_parity_probe(samples, watermark_ms=wm)

        replay = RareStripPipeline(":memory:")
        try:
            half = len(samples) // 2
            r1 = replay.submit_stage_batch("replay-b1", samples[:half], watermark_ms=wm)
            dup = replay.submit_stage_batch("replay-b1", samples[:half], watermark_ms=wm)
            r2 = replay.submit_stage_batch("replay-b2", samples[half:], watermark_ms=wm, force_flush=True)
            retract = replay.retract_stage_batch("replay-b2")
            retract_exact = retract["state_digest"] == r1["state_digest"]

            v2 = ExtractRuleBundle(
                "v2", IntakeRule("v2"), AlignRule("v2", ref_acidity_anchor=2.8),
                EmulsionGateRule("v2", emulsion_logit_threshold=3.5), RatioStepRule("v2", accum_steps=4, base_lr=0.05),
            )
            replay.activate_rule_bundle(v2)
            replay.submit_stage_batch("replay-v2-pending", samples[:8], watermark_ms=wm)
            rb = replay.rollback_version("v1")
            rollback_isolated = (
                rb["restored_version"] == "v1"
                and rb["discarded_stale_micro_batches"] == 1
                and rb["state_digest"] == r1["state_digest"]
            )
        finally:
            replay.close()

        return {
            "parity": parity.to_dict(),
            "duplicate_replay_idempotent": bool(dup["is_duplicate_replay"]),
            "late_retraction_exact": retract_exact,
            "rollback_buffer_isolated": rollback_isolated,
            "second_batch_revision": r2["revision"],
            "all_checks_passed": parity.passed and bool(dup["is_duplicate_replay"]) and retract_exact and rollback_isolated,
        }
