"""Unit tests for mixer_stage_intake causal fence, masking, and canonical ordering."""

from __future__ import annotations

import math
import unittest

from rare_strip_accum.mixer_stage_intake import (
    IntakeRule,
    MixerStageIntakeService,
    StageSample,
    StageStatus,
)


def _make_sample(
    sample_id: str,
    stage_id: int = 1,
    ts_ms: int = 10_000,
    acidity: float = 2.5,
    strip_rate: float = 0.91,
    status: StageStatus = StageStatus.ACTIVE,
    is_padding: bool = False,
    shard_id: str = "shard-0",
) -> StageSample:
    return StageSample(
        sample_id=sample_id,
        stage_id=stage_id,
        shard_id=shard_id,
        sample_ts_ms=ts_ms,
        molar_acidity=acidity,
        strip_rate=strip_rate,
        partition_ratio=1.6,
        oa_ratio=1.25,
        status=status,
        is_padding=is_padding,
    )


class TestMixerStageIntake(unittest.TestCase):
    def test_causal_watermark_quarantines_future_samples(self) -> None:
        svc = MixerStageIntakeService(IntakeRule(rule_version="v1", max_future_skew_ms=0))
        samples = [
            _make_sample("past-1", ts_ms=9_500),
            _make_sample("edge-1", ts_ms=10_000),
            _make_sample("future-1", ts_ms=10_001),
            _make_sample("future-2", ts_ms=25_000),
        ]
        res = svc.ingest_batch("b-causal", samples, watermark_ms=10_000)
        self.assertEqual(len(res.active_records), 2)
        self.assertEqual(len(res.quarantined_future_records), 2)
        self.assertEqual(
            {s.sample_id for s in res.quarantined_future_records},
            {"future-1", "future-2"},
        )

    def test_wash_idle_padding_and_sentinel_are_masked(self) -> None:
        svc = MixerStageIntakeService()
        samples = [
            _make_sample("ok-1", acidity=2.6, strip_rate=0.92),
            _make_sample("wash-1", status=StageStatus.WASHING),
            _make_sample("idle-1", status=StageStatus.IDLE),
            _make_sample("pad-1", is_padding=True),
            _make_sample("sentinel-1", acidity=-999.0),
            _make_sample("nan-1", acidity=math.nan),
        ]
        res = svc.ingest_batch("b-mask", samples, watermark_ms=20_000)
        self.assertEqual(len(res.active_records), 1)
        self.assertEqual(res.active_records[0].sample.sample_id, "ok-1")
        self.assertEqual(len(res.masked_records), 5)
        reasons = {r.sample.sample_id: r.mask_reason for r in res.masked_records}
        self.assertEqual(reasons["wash-1"], "stage_washing")
        self.assertEqual(reasons["idle-1"], "stage_idle")
        self.assertEqual(reasons["pad-1"], "padding_slot")
        self.assertEqual(reasons["sentinel-1"], "missing_sentinel")
        self.assertEqual(reasons["nan-1"], "non_finite_value")

    def test_canonical_sort_and_digest_invariant_under_shuffle(self) -> None:
        svc = MixerStageIntakeService()
        ordered = [
            _make_sample("s-1", stage_id=1, ts_ms=100),
            _make_sample("s-2", stage_id=2, ts_ms=100),
            _make_sample("s-3", stage_id=1, ts_ms=200),
            _make_sample("s-4", stage_id=3, ts_ms=150),
        ]
        reversed_samples = list(reversed(ordered))
        res_a = svc.ingest_batch("b-ord", ordered, watermark_ms=1_000)
        res_b = svc.ingest_batch("b-rev", reversed_samples, watermark_ms=1_000)
        self.assertEqual(res_a.payload_digest, res_b.payload_digest)
        self.assertEqual(
            [r.sample.sample_id for r in res_a.active_records],
            [r.sample.sample_id for r in res_b.active_records],
        )

    def test_duplicate_sample_id_selection_is_order_independent(self) -> None:
        svc = MixerStageIntakeService()
        first = _make_sample("dup-1", ts_ms=100, shard_id="shard-0", acidity=2.4)
        second = _make_sample("dup-1", ts_ms=200, shard_id="shard-1", acidity=3.1)
        res_ab = svc.ingest_batch("b-ab", [first, second], watermark_ms=500)
        res_ba = svc.ingest_batch("b-ba", [second, first], watermark_ms=500)
        self.assertEqual(len(res_ab.active_records), 1)
        self.assertEqual(res_ab.duplicate_sample_ids, ("dup-1",))
        self.assertEqual(res_ab.payload_digest, res_ba.payload_digest)
        self.assertEqual(res_ab.active_records[0].sample.molar_acidity, 2.4)

    def test_late_flag_marks_samples_behind_horizon(self) -> None:
        svc = MixerStageIntakeService(IntakeRule(rule_version="v1", late_horizon_ms=5_000))
        samples = [
            _make_sample("late-1", ts_ms=4_000),
            _make_sample("on-time-1", ts_ms=9_000),
        ]
        res = svc.ingest_batch("b-late", samples, watermark_ms=10_000)
        flags = {r.sample.sample_id: r.is_late for r in res.active_records}
        self.assertTrue(flags["late-1"])
        self.assertFalse(flags["on-time-1"])

    def test_advance_watermark_monotonic_and_capped(self) -> None:
        svc = MixerStageIntakeService()
        self.assertEqual(svc.advance_watermark(10_000, [8_000, 9_500]), 10_000)
        self.assertEqual(svc.advance_watermark(10_000, [15_000, 18_000], max_advance_ms=3_000), 13_000)
        self.assertEqual(svc.advance_watermark(10_000, [12_000]), 12_000)

    def test_validation_rejects_empty_batch_id_and_negative_watermark(self) -> None:
        svc = MixerStageIntakeService()
        with self.assertRaises(ValueError):
            svc.ingest_batch("   ", [], watermark_ms=100)
        with self.assertRaises(ValueError):
            svc.ingest_batch("b-neg", [], watermark_ms=-1)


if __name__ == "__main__":
    unittest.main()
