"""End-to-end orchestration pipeline unifying all seven rare-earth extraction modules."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

from .acid_molar_align.contracts import AlignRule
from .acid_molar_align.service import AcidMolarAlignService
from .cascade_shard_sum.service import CascadeShardSumService
from .emulsion_drift_gate.contracts import EmulsionGateDecision, EmulsionGateRule
from .emulsion_drift_gate.service import EmulsionDriftGateService
from .extract_ckpt_store.contracts import ExtractRuleBundle
from .extract_ckpt_store.service import ExtractCkptStoreService
from .mixer_stage_intake.contracts import IntakeRule, StageSample, StageStatus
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
        # Restore an unflushed warning-period micro-batch window so an interrupted
        # run resumes with byte-identical control results to a continuous run.
        # Only when the checkpoint belongs to the currently active rule version;
        # a version switch without a subsequent commit must not resurrect an old
        # version's isolated buffer (SPEC invariant 7).
        if ckpt.pending_state and ckpt.rule_version == active.rule_version:
            self._step.restore_pending_state(ckpt.pending_state)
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

            effective_wm = self._resolve_watermark(samples, watermark_ms)

            intake_res = self._intake.ingest_batch(batch_key, samples, effective_wm)
            aligned_res = self._align.align_batch(intake_res)
            delta, snapshot = self._shard_sum.apply_aligned_batch(aligned_res)
            gate_decision = self._gate.evaluate_snapshot(snapshot)
            control_weights = dict(gate_decision.control_weights)
            self._step.accumulate_delta(delta, gate_decision)
            step_res = self._step.apply_if_ready(
                force=force_flush, control_weights=control_weights
            )

            receipt = self._store.commit_batch_atomic(
                batch_key, self._revision, intake_res.payload_digest, delta, snapshot,
                self._step.current_params(), self._step.step_index, effective_wm,
                len(intake_res.active_records), len(intake_res.masked_records),
                len(intake_res.quarantined_future_records),
                pending_state=self._step.pending_state().to_dict(),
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

    def _resolve_watermark(
        self, samples: Sequence[StageSample], watermark_ms: int | None
    ) -> int:
        """Resolve the causal watermark with the same monotonic floor for every path."""
        effective_wm = watermark_ms if watermark_ms is not None else self._watermark_ms
        if effective_wm == 0 and samples:
            effective_wm = max(s.sample_ts_ms for s in samples)
        return max(self._watermark_ms, int(effective_wm))

    def submit_segment(
        self,
        segment_key: str,
        samples: Sequence[StageSample],
        watermark_ms: int | None = None,
        shard_count: int = 1,
        concurrent: bool = False,
        force_flush: bool = True,
    ) -> dict[str, Any]:
        """Submit one sampling segment with a single canonical control verdict.

        The segment is reduced to exact ``10**9`` fixed-point state and the emulsion
        gate is evaluated once on the merged aggregate; the O/A and acid-flow step is
        flushed once with per-stage warning weights. When ``shard_count > 1`` the same
        segment is partitioned into disjoint shards and reduced either sequentially or
        by a thread pool; integer addition is commutative/associative and the merged
        delta is bit-identical to the whole-batch reduction, so both shapes produce
        identical adjustment results.
        """
        with self._lock:
            existing = self._store.get_commit(segment_key)
            if existing is not None:
                return {
                    "batch_key": segment_key, "is_duplicate_replay": True,
                    "revision": existing.revision,
                    "rule_version": existing.rule_version, "status": existing.status,
                    "watermark_ms": self._watermark_ms,
                }

            effective_wm = self._resolve_watermark(samples, watermark_ms)
            shard_count = max(1, int(shard_count))
            if shard_count <= 1:
                return self.submit_stage_batch(
                    segment_key, samples, watermark_ms=effective_wm, force_flush=force_flush
                )

            # Canonical whole-segment intake supplies the audited digest/counts and
            # proves the sharded path observes exactly the same masked/future set.
            whole_intake = self._intake.ingest_batch(segment_key, samples, effective_wm)

            chunks = [list(samples[i::shard_count]) for i in range(shard_count)]

            def _reduce_shard(index_chunk: tuple[int, list[StageSample]]) -> Any:
                idx, chunk = index_chunk
                intake_res = self._intake.ingest_batch(
                    f"{segment_key}-shard-{idx}", chunk, effective_wm
                )
                aligned_res = self._align.align_batch(intake_res)
                delta = self._shard_sum.reduce_features(
                    f"{segment_key}-shard-{idx}",
                    aligned_res.features,
                    aligned_res.rule_version,
                )
                return delta

            if concurrent:
                with ThreadPoolExecutor(
                    max_workers=shard_count, thread_name_prefix="segment-shard"
                ) as pool:
                    shard_deltas = list(pool.map(_reduce_shard, enumerate(chunks)))
            else:
                shard_deltas = [
                    _reduce_shard((idx, chunk)) for idx, chunk in enumerate(chunks)
                ]

            merged = self._shard_sum.merge_shard_deltas(segment_key, shard_deltas)
            snapshot = self._shard_sum.apply_delta(merged)
            gate_decision = self._gate.evaluate_snapshot(snapshot)
            control_weights = dict(gate_decision.control_weights)
            self._step.accumulate_delta(merged, gate_decision)
            step_res = self._step.apply_if_ready(
                force=force_flush, control_weights=control_weights
            )

            receipt = self._store.commit_batch_atomic(
                segment_key, self._revision, whole_intake.payload_digest, merged, snapshot,
                self._step.current_params(), self._step.step_index, effective_wm,
                len(whole_intake.active_records), len(whole_intake.masked_records),
                len(whole_intake.quarantined_future_records),
                pending_state=self._step.pending_state().to_dict(),
            )
            self._revision = receipt.revision
            self._watermark_ms = effective_wm
            self._last_gate = gate_decision
            return {
                "batch_key": segment_key, "is_duplicate_replay": receipt.is_duplicate_replay,
                "revision": receipt.revision, "rule_version": receipt.rule_version,
                "watermark_ms": effective_wm, "state_digest": receipt.state_digest,
                "intake": whole_intake.summary(),
                "emulsion_gate": gate_decision.summary(),
                "ratio_step": step_res.summary(),
                "segment": {
                    "shard_count": shard_count,
                    "concurrent": bool(concurrent),
                    "shard_active_counts": [d.active_count for d in shard_deltas],
                },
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
                pending_state=self._step.pending_state().to_dict(),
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
            if ckpt.pending_state:
                self._step.restore_pending_state(ckpt.pending_state)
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

    def run_warning_replay(self) -> dict[str, Any]:
        """End-to-end self-check for warning-modulated control and equivalence guarantees.

        Verifies four task clauses on a deterministic synthetic segment containing a
        warning stage, healthy deviating stages, an extreme-turbidity stage with its
        independent healthy next stage, a washing slot, and a flat steady stage:

        * whole-batch vs concurrent 4-shard segment produce identical setpoints/digest;
        * warning weights modulate both O/A and acid flow while extreme stage is fenced
          and the next stage keeps full authority;
        * washing/steady stages retain their setpoints;
        * interrupt after two micro-batches and reopen from disk reproduces the continuous
          run exactly.
        """
        import tempfile

        samples, watermark_ms = build_warning_replay_segment()

        gate_rule = EmulsionGateRule(
            rule_version="v1",
            warning_turbidity_ntu=40.0,
            extreme_turbidity_ntu=100.0,
            warning_phase_sep_sec=10_000.0,
            extreme_phase_sep_sec=20_000.0,
            warning_logit_threshold=10**9,
            emulsion_logit_threshold=10**9,
        )

        def bundle(accum_steps: int) -> ExtractRuleBundle:
            return ExtractRuleBundle(
                "v1",
                IntakeRule("v1"),
                AlignRule("v1"),
                gate_rule,
                RatioStepRule(
                    "v1", accum_steps=accum_steps, base_lr=0.1, max_grad_norm=100.0
                ),
            )

        def params_of(pipe: RareStripPipeline) -> dict[int, tuple[float, float]]:
            return {
                int(sid): (item["oa_ratio"], item["acid_flow_lpm"])
                for sid, item in pipe.get_state_summary()["stage_params"].items()
            }

        # Clause: whole segment vs concurrently split shards -> identical adjustment.
        whole_pipe = RareStripPipeline(":memory:")
        concurrent_pipe = RareStripPipeline(":memory:")
        try:
            whole_pipe.activate_rule_bundle(bundle(4))
            concurrent_pipe.activate_rule_bundle(bundle(4))
            whole_result = whole_pipe.submit_segment(
                "wr-whole", samples, watermark_ms=watermark_ms, shard_count=1
            )
            concurrent_result = concurrent_pipe.submit_segment(
                "wr-concurrent", samples, watermark_ms=watermark_ms,
                shard_count=4, concurrent=True,
            )
            whole_params = params_of(whole_pipe)
            concurrent_params = params_of(concurrent_pipe)
            whole_concurrent_equivalent = (
                whole_params == concurrent_params
                and whole_pipe.get_state_summary()["checkpoint_digest"]
                == concurrent_pipe.get_state_summary()["checkpoint_digest"]
                and whole_result["ratio_step"]["warning_weights"]
                == concurrent_result["ratio_step"]["warning_weights"]
            )
        finally:
            whole_pipe.close()
            concurrent_pipe.close()

        # Clauses: graded warning influence + extreme isolation + next-stage independence
        # + washing/steady setpoint retention.
        control_pipe = RareStripPipeline(":memory:")
        try:
            control_pipe.activate_rule_bundle(bundle(1))
            control_result = control_pipe.submit_stage_batch(
                "wr-control", samples, watermark_ms=watermark_ms, force_flush=True
            )
            weights = control_result["emulsion_gate"]["control_weights"]
            control_params = params_of(control_pipe)
            extreme_next_independent = (
                weights.get("3") == 0.0
                and weights.get("4") == 1.0
                and weights.get("2") == 1.0
                and 0.0 < float(weights.get("1", 0.0)) < 1.0
                and 3 not in control_params
                and control_params.get(4) != (1.25, 12.0)
                and control_params.get(2) != (1.25, 12.0)
            )
            steady_washing_hold = (
                control_params.get(6) == (1.25, 12.0)
                and 5 not in control_params
                and 6 in control_result["ratio_step"]["held_stages"]
            )
        finally:
            control_pipe.close()

        # Clause: interrupt during the warning window and resume from the SQLite file.
        batches = [samples[i::5] for i in range(5)]
        with tempfile.TemporaryDirectory() as tmpdir:
            continuous_db = str(Path(tmpdir) / "wr-continuous.db")
            resume_db = str(Path(tmpdir) / "wr-resume.db")

            continuous_pipe = RareStripPipeline(continuous_db)
            try:
                continuous_pipe.activate_rule_bundle(bundle(3))
                for idx, batch in enumerate(batches):
                    continuous_pipe.submit_stage_batch(
                        f"wr-cont-{idx}", batch, watermark_ms=watermark_ms
                    )
                continuous_params = params_of(continuous_pipe)
                continuous_digest = continuous_pipe.get_state_summary()["checkpoint_digest"]
                continuous_step = continuous_pipe.get_state_summary()["step_index"]
            finally:
                continuous_pipe.close()

            interrupted_pipe = RareStripPipeline(resume_db)
            try:
                interrupted_pipe.activate_rule_bundle(bundle(3))
                for idx in range(2):
                    interrupted_pipe.submit_stage_batch(
                        f"wr-int-{idx}", batches[idx], watermark_ms=watermark_ms
                    )
            finally:
                interrupted_pipe.close()

            resumed_pipe = RareStripPipeline(resume_db)
            try:
                for idx in range(2, len(batches)):
                    resumed_pipe.submit_stage_batch(
                        f"wr-resume-{idx}", batches[idx], watermark_ms=watermark_ms
                    )
                resumed_params = params_of(resumed_pipe)
                resumed_digest = resumed_pipe.get_state_summary()["checkpoint_digest"]
                resumed_step = resumed_pipe.get_state_summary()["step_index"]
            finally:
                resumed_pipe.close()

            interrupt_resume_equivalent = (
                resumed_params == continuous_params
                and resumed_digest == continuous_digest
                and resumed_step == continuous_step
            )

        checks = {
            "whole_concurrent_split_equivalent": bool(whole_concurrent_equivalent),
            "extreme_stage_isolated_next_independent": bool(extreme_next_independent),
            "steady_and_washing_hold_setpoints": bool(steady_washing_hold),
            "interrupt_resume_equivalent": bool(interrupt_resume_equivalent),
        }
        return {
            "command": "warning-replay",
            "sample_count": len(samples),
            "checks": checks,
            **checks,
            "all_checks_passed": all(checks.values()),
        }


def build_warning_replay_segment() -> tuple[list[StageSample], int]:
    """Deterministic synthetic segment exercising the emulsion-warning control rules."""
    base_ts = 1_730_000_000_000
    watermark_ms = base_ts + 100_000
    samples: list[StageSample] = []

    def add(
        sample_id: str, stage_id: int, *, acidity: float = 2.9, strip: float = 0.88,
        partition: float = 1.65, oa: float = 1.25, sep: float = 28.0, turb: float = 12.0,
        ts: int | None = None, status: StageStatus = StageStatus.ACTIVE,
    ) -> None:
        samples.append(
            StageSample(
                sample_id=sample_id,
                stage_id=stage_id,
                shard_id=f"shard-{stage_id % 3}",
                sample_ts_ms=ts if ts is not None else base_ts + 1_000,
                molar_acidity=acidity,
                strip_rate=strip,
                partition_ratio=partition,
                oa_ratio=oa,
                phase_sep_sec=sep,
                turbidity_ntu=turb,
                status=status,
            )
        )

    for i in range(8):
        add(f"wr-warn-1-{i}", 1, acidity=2.90, strip=0.88, turb=60.0,
            ts=base_ts + 1_000 + i * 100)
    for i in range(8):
        add(f"wr-healthy-2-{i}", 2, acidity=2.95, strip=0.86, turb=12.0,
            ts=base_ts + 1_000 + i * 100)
    for i in range(8):
        add(f"wr-extreme-3-{i}", 3, acidity=3.30, strip=0.72, turb=130.0, sep=150.0,
            ts=base_ts + 1_000 + i * 100)
    for i in range(8):
        add(f"wr-next-4-{i}", 4, acidity=2.85, strip=0.88, turb=11.0,
            ts=base_ts + 1_000 + i * 100)
    add("wr-wash-5", 5, acidity=999.0, strip=0.01, oa=9.0, sep=999.0, turb=999.0,
        ts=base_ts + 2_000, status=StageStatus.WASHING)
    for i in range(6):
        add(f"wr-steady-6-{i}", 6, acidity=2.50, strip=0.92, partition=1.65,
            oa=1.25, turb=12.0, sep=28.0, ts=base_ts + 1_000 + i * 100)
    return samples, watermark_ms
