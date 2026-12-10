"""Unit tests for extract_ckpt_store SQLite WAL locking, idempotency, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rare_strip_accum.acid_molar_align.contracts import AlignRule
from rare_strip_accum.cascade_shard_sum.contracts import (
    BatchFixedDelta,
    CascadeReduceSnapshot,
    StageFixedAccumulator,
)
from rare_strip_accum.emulsion_drift_gate.contracts import EmulsionGateRule
from rare_strip_accum.extract_ckpt_store import (
    ExtractCkptStoreService,
    ExtractRuleBundle,
    OptimisticLockError,
)
from rare_strip_accum.mixer_stage_intake.contracts import IntakeRule
from rare_strip_accum.organic_ratio_step.contracts import RatioStepRule, StageControlParams


def _snap(ver: str, count: int, digest: str) -> tuple[BatchFixedDelta, CascadeReduceSnapshot]:
    acc = StageFixedAccumulator(stage_id=1, active_count=count, gradient_sum_fp=count * 10**8)
    return (
        BatchFixedDelta("d", ver, {1: acc}, count),
        CascadeReduceSnapshot(ver, count, {1: acc}, digest, 1),
    )


class TestExtractCkptStore(unittest.TestCase):
    def test_initializes_default_v1_rule_bundle(self) -> None:
        store = ExtractCkptStoreService(":memory:")
        try:
            self.assertEqual(store.get_active_rule_bundle().rule_version, "v1")
            self.assertEqual(store.list_rule_versions(), ["v1"])
            self.assertEqual(store.get_latest_checkpoint().revision, 0)
        finally:
            store.close()

    def test_idempotent_batch_commit_replays_without_advancing_revision(self) -> None:
        store = ExtractCkptStoreService(":memory:")
        try:
            delta, snap = _snap("v1", 4, "dig-1")
            params = {1: StageControlParams(1, 1.22, 12.4)}
            r1 = store.commit_batch_atomic("k-001", 0, "p-1", delta, snap, params, 1, 5_000, 4, 1, 0)
            r2 = store.commit_batch_atomic("k-001", 0, "p-1", delta, snap, params, 1, 5_000, 4, 1, 0)
            self.assertFalse(r1.is_duplicate_replay)
            self.assertTrue(r2.is_duplicate_replay)
            self.assertEqual((r1.revision, r2.revision, store.get_latest_checkpoint().revision), (1, 1, 1))
        finally:
            store.close()

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        store = ExtractCkptStoreService(":memory:")
        try:
            delta, snap = _snap("v1", 2, "dig-a")
            store.commit_batch_atomic("k-a", 0, "pa", delta, snap, {}, 0, 1_000, 2, 0, 0)
            with self.assertRaises(OptimisticLockError):
                store.commit_batch_atomic("k-b", 0, "pb", delta, snap, {}, 0, 2_000, 2, 0, 0)
            self.assertIsNone(store.get_commit("k-b"))
        finally:
            store.close()

    def test_mark_batch_retracted_updates_status_and_revision(self) -> None:
        store = ExtractCkptStoreService(":memory:")
        try:
            delta, snap = _snap("v1", 3, "dig-pre")
            store.commit_batch_atomic("k-ret", 0, "pr", delta, snap, {}, 0, 2_000, 3, 0, 0)
            _, snap_after = _snap("v1", 0, "dig-post")
            new_rev = store.mark_batch_retracted("k-ret", 1, snap_after, {}, 0, 2_000)
            self.assertEqual(new_rev, 2)
            rec = store.get_commit("k-ret")
            self.assertIsNotNone(rec)
            self.assertEqual(rec.status, "RETRACTED")
        finally:
            store.close()

    def test_rollback_restores_prior_rule_version_and_checkpoint(self) -> None:
        store = ExtractCkptStoreService(":memory:")
        try:
            d1, s1 = _snap("v1", 5, "dig-v1")
            p1 = {1: StageControlParams(1, 1.15, 13.0)}
            store.commit_batch_atomic("k-v1", 0, "p1", d1, s1, p1, 2, 9_000, 5, 0, 0)
            v2 = ExtractRuleBundle(
                "v2", IntakeRule("v2"), AlignRule("v2", ref_acidity_anchor=3.0),
                EmulsionGateRule("v2"), RatioStepRule("v2"),
            )
            store.register_rule_bundle(v2, activate=True)
            d2, s2 = _snap("v2", 2, "dig-v2")
            store.commit_batch_atomic("k-v2", 1, "p2", d2, s2, {}, 0, 12_000, 2, 0, 0)
            rb = store.rollback_to_version("v1")
            self.assertEqual((rb.previous_version, rb.restored_version, rb.new_revision), ("v2", "v1", 3))
            self.assertEqual(rb.restored_checkpoint.state_digest, "dig-v1")
            self.assertEqual(rb.restored_checkpoint.step_index, 2)
            self.assertEqual(store.get_active_rule_bundle().rule_version, "v1")
        finally:
            store.close()

    def test_wal_file_persistence_survives_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "cascade.db"
            s_a = ExtractCkptStoreService(db_file)
            delta, snap = _snap("v1", 6, "dig-disk")
            s_a.commit_batch_atomic("disk-1", 0, "pd", delta, snap, {}, 1, 7_500, 6, 0, 0)
            s_a.close()

            s_b = ExtractCkptStoreService(db_file)
            try:
                ckpt = s_b.get_latest_checkpoint()
                self.assertEqual((ckpt.revision, ckpt.state_digest), (1, "dig-disk"))
                self.assertEqual(len(s_b.list_audit_commits()), 1)
            finally:
                s_b.close()

    def test_rollback_unknown_version_raises_lookup_error(self) -> None:
        store = ExtractCkptStoreService(":memory:")
        try:
            with self.assertRaises(LookupError):
                store.rollback_to_version("v99")
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
