"""Unit tests for strip_order_probe 5-way parity and tracemalloc O(N) benchmark."""

from __future__ import annotations

import unittest

from rare_strip_accum.acid_molar_align.contracts import AlignRule
from rare_strip_accum.strip_order_probe import (
    StripOrderProbeService,
    SyntheticCascadeConfig,
)


class TestStripOrderProbe(unittest.TestCase):
    def test_five_way_parity_probe_exact_zero_delta(self) -> None:
        probe = StripOrderProbeService()
        samples, wm = probe.generate_cascade_samples(
            SyntheticCascadeConfig(
                stage_count=6,
                samples_per_stage=8,
                seed=9916,
                include_masked_slots=True,
                include_future_outliers=True,
            )
        )
        report = probe.run_five_way_parity_probe(samples, watermark_ms=wm, micro_batch_size=5)
        self.assertTrue(report.passed)
        self.assertEqual(report.max_fixed_point_delta, 0)
        self.assertLessEqual(report.max_float_param_delta, 1e-12)
        self.assertTrue(report.padding_invariant)
        self.assertEqual(len(set(report.digests_by_mode.values())), 1)

    def test_parity_holds_under_high_baseline_acidity_offset(self) -> None:
        probe = StripOrderProbeService()
        offset = 1e7
        samples, wm = probe.generate_cascade_samples(
            SyntheticCascadeConfig(
                stage_count=4,
                samples_per_stage=6,
                seed=101,
                acidity_offset=offset,
            )
        )
        report = probe.run_five_way_parity_probe(
            samples,
            watermark_ms=wm,
            align_rule=AlignRule(rule_version="v1", ref_acidity_anchor=offset),
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.max_fixed_point_delta, 0)

    def test_parity_holds_with_emulsion_spike_quarantine(self) -> None:
        probe = StripOrderProbeService()
        samples, wm = probe.generate_cascade_samples(
            SyntheticCascadeConfig(
                stage_count=5,
                samples_per_stage=6,
                seed=202,
                emulsion_spike_stage=3,
            )
        )
        report = probe.run_five_way_parity_probe(samples, watermark_ms=wm, shard_count=3)
        self.assertTrue(report.passed)
        self.assertEqual(report.max_float_param_delta, 0.0)

    def test_streaming_benchmark_reports_bounded_memory_and_metrics(self) -> None:
        probe = StripOrderProbeService()
        metrics = probe.run_streaming_benchmark(
            total_items=240,
            batch_size=20,
            stage_count=6,
            max_retract_history=8,
        )
        self.assertEqual(metrics.total_items, 240)
        self.assertEqual(metrics.batch_count, 12)
        self.assertTrue(metrics.memory_bounded)
        self.assertLessEqual(metrics.retained_delta_count, 8)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreater(metrics.peak_memory_kb, 0.0)

    def test_streaming_benchmark_rejects_invalid_counts(self) -> None:
        probe = StripOrderProbeService()
        with self.assertRaises(ValueError):
            probe.run_streaming_benchmark(total_items=0, batch_size=10)
        with self.assertRaises(ValueError):
            probe.run_streaming_benchmark(total_items=10, batch_size=0)

    def test_synthetic_generator_is_seed_deterministic(self) -> None:
        probe = StripOrderProbeService()
        cfg = SyntheticCascadeConfig(stage_count=4, samples_per_stage=5, seed=777)
        s1, wm1 = probe.generate_cascade_samples(cfg)
        s2, wm2 = probe.generate_cascade_samples(cfg)
        self.assertEqual(wm1, wm2)
        self.assertEqual([x.to_dict() for x in s1], [x.to_dict() for x in s2])


if __name__ == "__main__":
    unittest.main()
