"""Unit tests for acid_molar_align cancellation protection and bucket guards."""

from __future__ import annotations

import math
import unittest

from rare_strip_accum.acid_molar_align import AcidMolarAlignService, AlignRule
from rare_strip_accum.mixer_stage_intake import (
    MixerStageIntakeService,
    StageSample,
    StageStatus,
)


def _sample(
    sid: str,
    stage_id: int,
    acidity: float,
    strip_rate: float = 0.90,
    status: StageStatus = StageStatus.ACTIVE,
    is_padding: bool = False,
) -> StageSample:
    return StageSample(
        sample_id=sid,
        stage_id=stage_id,
        shard_id="shard-0",
        sample_ts_ms=5_000,
        molar_acidity=acidity,
        strip_rate=strip_rate,
        partition_ratio=1.65,
        oa_ratio=1.25,
        status=status,
        is_padding=is_padding,
    )


class TestAcidMolarAlign(unittest.TestCase):
    def test_high_baseline_offset_avoids_catastrophic_cancellation(self) -> None:
        intake = MixerStageIntakeService()
        align = AcidMolarAlignService()
        base = 1e8
        offsets = [1.0, 2.0, 3.0, 4.0, 5.0]
        samples = [_sample(f"hb-{i}", 1, base + d) for i, d in enumerate(offsets)]
        batch = intake.ingest_batch("b-hb", samples, watermark_ms=10_000)
        res = align.align_batch(batch)
        stats = res.stage_stats[1]
        # True population variance of [1..5] is exactly 2.0; naive E[X^2]-E[X]^2 collapses.
        self.assertAlmostEqual(stats.variance_acidity, 2.0, places=12)
        self.assertAlmostEqual(stats.std_acidity, math.sqrt(2.0), places=12)
        self.assertFalse(stats.zero_variance)

    def test_zero_variance_stage_guarded_without_nan(self) -> None:
        intake = MixerStageIntakeService()
        align = AcidMolarAlignService()
        samples = [_sample(f"zv-{i}", 2, 3.125) for i in range(5)]
        batch = intake.ingest_batch("b-zv", samples, watermark_ms=10_000)
        res = align.align_batch(batch)
        stats = res.stage_stats[2]
        self.assertTrue(stats.zero_variance)
        self.assertEqual(stats.variance_acidity, 0.0)
        self.assertEqual(stats.std_acidity, 0.0)
        self.assertIn(2, res.zero_variance_stages)
        self.assertEqual(align.safe_standardize(3.125, stats), 0.0)

    def test_all_masked_empty_stage_bucket_guarded(self) -> None:
        intake = MixerStageIntakeService()
        align = AcidMolarAlignService()
        samples = [
            _sample("m-1", 4, 99.0, status=StageStatus.WASHING),
            _sample("m-2", 4, -999.0, status=StageStatus.PADDING, is_padding=True),
        ]
        batch = intake.ingest_batch("b-empty", samples, watermark_ms=10_000)
        res = align.align_batch(batch)
        stats = res.stage_stats[4]
        self.assertTrue(stats.empty_bucket)
        self.assertEqual(stats.active_count, 0)
        self.assertEqual(stats.masked_count, 2)
        self.assertIn(4, res.empty_stages)
        self.assertEqual(align.safe_standardize(5.0, stats), 0.0)

    def test_masked_records_have_zero_feature_contribution(self) -> None:
        intake = MixerStageIntakeService()
        align = AcidMolarAlignService()
        samples = [
            _sample("act-1", 1, 2.5, strip_rate=0.92),
            _sample("pad-1", 1, 999.0, strip_rate=0.01, is_padding=True),
        ]
        batch = intake.ingest_batch("b-pad", samples, watermark_ms=10_000)
        res = align.align_batch(batch)
        masked_feats = [f for f in res.features if not f.is_active]
        self.assertEqual(len(masked_feats), 1)
        self.assertEqual(masked_feats[0].local_gradient, 0.0)
        self.assertEqual(masked_feats[0].acidity_centered, 0.0)
        self.assertAlmostEqual(res.stage_stats[1].mean_acidity, 2.5, places=12)

    def test_per_record_feature_is_batch_size_invariant(self) -> None:
        intake = MixerStageIntakeService()
        align = AcidMolarAlignService()
        s1 = _sample("inv-1", 1, 2.75, strip_rate=0.88)
        s2 = _sample("inv-2", 1, 3.10, strip_rate=0.95)
        single = align.align_batch(intake.ingest_batch("b-1", [s1], watermark_ms=10_000))
        pair = align.align_batch(intake.ingest_batch("b-2", [s1, s2], watermark_ms=10_000))
        f_single = single.features[0]
        f_pair = [f for f in pair.features if f.sample_id == "inv-1"][0]
        self.assertEqual(f_single.local_gradient, f_pair.local_gradient)
        self.assertEqual(f_single.acidity_centered, f_pair.acidity_centered)

    def test_rule_update_changes_gradient_and_propagates_version(self) -> None:
        intake = MixerStageIntakeService()
        align = AcidMolarAlignService(AlignRule(rule_version="v1", ref_acidity_anchor=2.5))
        sample = _sample("ver-1", 1, 3.0, strip_rate=0.90)
        r1 = align.align_batch(intake.ingest_batch("b-v1", [sample], watermark_ms=10_000))
        align.update_rule(AlignRule(rule_version="v2", ref_acidity_anchor=3.0))
        r2 = align.align_batch(intake.ingest_batch("b-v2", [sample], watermark_ms=10_000))
        self.assertEqual(r2.rule_version, "v2")
        self.assertNotEqual(r1.features[0].acidity_centered, r2.features[0].acidity_centered)
        self.assertEqual(r2.features[0].acidity_centered, 0.0)

    def test_invalid_align_rule_rejected(self) -> None:
        align = AcidMolarAlignService()
        with self.assertRaises(ValueError):
            align.update_rule(AlignRule(ref_acidity_scale=0.0))
        with self.assertRaises(ValueError):
            align.update_rule(AlignRule(variance_floor=-1.0))


if __name__ == "__main__":
    unittest.main()
