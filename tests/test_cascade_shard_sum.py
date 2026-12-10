"""Unit tests for cascade_shard_sum exact 10**9 fixed-point reduction & retraction."""

from __future__ import annotations

import random
import unittest

from rare_strip_accum.acid_molar_align import AcidMolarAlignService
from rare_strip_accum.cascade_shard_sum import (
    CascadeShardSumService,
    FIXED_SCALE,
    from_fixed_point,
    to_fixed_point,
)
from rare_strip_accum.mixer_stage_intake import MixerStageIntakeService, StageSample, StageStatus


def _build_samples(count: int = 24) -> list[StageSample]:
    rng = random.Random(42)
    return [
        StageSample(
            f"c-{i:03d}", (i % 4) + 1, f"shard-{i % 3}", 1_000 + i * 10,
            2.3 + rng.uniform(-0.4, 0.4), 0.88 + rng.uniform(-0.05, 0.05),
            1.6 + rng.uniform(-0.1, 0.1), 1.25 + rng.uniform(-0.05, 0.05),
        )
        for i in range(count)
    ]


class TestCascadeShardSum(unittest.TestCase):
    def test_fixed_point_scale_roundtrip_deterministic(self) -> None:
        self.assertEqual(FIXED_SCALE, 10**9)
        fp = to_fixed_point(1.234567891)
        self.assertEqual(fp, 1_234_567_891)
        self.assertAlmostEqual(from_fixed_point(fp), 1.234567891, places=9)

    def test_single_micro_full_and_shuffled_exact_integer_equality(self) -> None:
        samples = _build_samples(28)
        intake, align = MixerStageIntakeService(), AcidMolarAlignService()

        def _run_chunks(chunks: list[list[StageSample]]) -> dict[int, int]:
            svc = CascadeShardSumService()
            for idx, chunk in enumerate(chunks):
                svc.apply_aligned_batch(align.align_batch(intake.ingest_batch(f"b-{idx}", chunk, 10_000)))
            return {sid: acc.gradient_sum_fp for sid, acc in svc.snapshot().stage_accumulators.items()}

        shuffled = list(samples)
        random.Random(99).shuffle(shuffled)
        full = _run_chunks([samples])
        self.assertEqual(full, _run_chunks([[s] for s in samples]))
        self.assertEqual(full, _run_chunks([samples[i : i + 5] for i in range(0, len(samples), 5)]))
        self.assertEqual(full, _run_chunks([shuffled[i : i + 4] for i in range(0, len(samples), 4)]))

    def test_multi_shard_merge_equals_full_batch(self) -> None:
        samples = _build_samples(24)
        intake, align = MixerStageIntakeService(), AcidMolarAlignService()
        full_svc = CascadeShardSumService()
        full_svc.apply_aligned_batch(align.align_batch(intake.ingest_batch("full", samples, 10_000)))

        shard_svc = CascadeShardSumService()
        deltas = [
            shard_svc.reduce_features(
                f"s-{sh}",
                align.align_batch(intake.ingest_batch(f"s-{sh}", [s for i, s in enumerate(samples) if i % 3 == sh], 10_000)).features,
            )
            for sh in range(3)
        ]
        shard_svc.apply_delta(shard_svc.merge_shard_deltas("merged", deltas))
        self.assertEqual(full_svc.snapshot().state_digest, shard_svc.snapshot().state_digest)

    def test_late_shard_retraction_restores_exact_prior_digest(self) -> None:
        samples = _build_samples(16)
        intake, align, svc = MixerStageIntakeService(), AcidMolarAlignService(), CascadeShardSumService()
        _, snap_1 = svc.apply_aligned_batch(align.align_batch(intake.ingest_batch("b-1", samples[:8], 10_000)))
        svc.apply_aligned_batch(align.align_batch(intake.ingest_batch("b-2", samples[8:], 10_000)))
        outcome = svc.retract_batch("b-2")
        self.assertTrue(outcome.retracted)
        self.assertEqual(outcome.snapshot.state_digest, snap_1.state_digest)
        second = svc.retract_batch("b-2")
        self.assertEqual((second.retracted, second.reason), (False, "already_retracted"))

    def test_masked_features_contribute_strictly_zero(self) -> None:
        samples = _build_samples(6)
        padded = list(samples) + [
            StageSample("pad-x", 1, "shard-0", 1_500, 5000.0, 0.01, 50.0, 9.0, status=StageStatus.PADDING, is_padding=True)
        ]
        intake, align = MixerStageIntakeService(), AcidMolarAlignService()
        svc_a, svc_b = CascadeShardSumService(), CascadeShardSumService()
        svc_a.apply_aligned_batch(align.align_batch(intake.ingest_batch("a", samples, 10_000)))
        svc_b.apply_aligned_batch(align.align_batch(intake.ingest_batch("b", padded, 10_000)))
        self.assertEqual(svc_a.snapshot().state_digest, svc_b.snapshot().state_digest)

    def test_bounded_retraction_ring_caps_memory(self) -> None:
        intake, align, svc = MixerStageIntakeService(), AcidMolarAlignService(), CascadeShardSumService(max_retract_history=5)
        for idx, sample in enumerate(_build_samples(12)):
            svc.apply_aligned_batch(align.align_batch(intake.ingest_batch(f"ring-{idx}", [sample], 10_000)))
        self.assertEqual(svc.snapshot().retained_delta_count, 5)
        self.assertFalse(svc.retract_batch("ring-0").retracted)
        self.assertTrue(svc.retract_batch("ring-11").retracted)

    def test_version_mismatch_rejected_and_reset_isolates_state(self) -> None:
        intake, align, svc = MixerStageIntakeService(), AcidMolarAlignService(), CascadeShardSumService("v1")
        aligned_v1 = align.align_batch(intake.ingest_batch("b-v1", _build_samples(4), 10_000))
        svc.apply_aligned_batch(aligned_v1)
        self.assertEqual(svc.reset_for_version("v2").total_active_count, 0)
        with self.assertRaises(ValueError):
            svc.apply_aligned_batch(aligned_v1)


if __name__ == "__main__":
    unittest.main()
