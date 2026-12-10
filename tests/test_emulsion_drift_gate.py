"""Unit tests for emulsion_drift_gate extreme-logit safety and stage quarantine."""

from __future__ import annotations

import math
import unittest

from rare_strip_accum.cascade_shard_sum.contracts import (
    CascadeReduceSnapshot,
    StageFixedAccumulator,
    to_fixed_point,
)
from rare_strip_accum.emulsion_drift_gate import (
    EmulsionDriftGateService,
    EmulsionGateRule,
)


def _stage_acc(
    stage_id: int,
    phase_sep: float = 28.0,
    turbidity: float = 12.0,
    oa_ratio: float = 1.25,
    acidity_centered: float = 0.1,
    count: int = 4,
) -> StageFixedAccumulator:
    return StageFixedAccumulator(
        stage_id=stage_id,
        active_count=count,
        acidity_centered_fp=to_fixed_point(acidity_centered * count),
        acidity_sq_fp=to_fixed_point(acidity_centered * acidity_centered * count),
        strip_residual_fp=0,
        partition_centered_fp=0,
        gradient_sum_fp=to_fixed_point(0.25 * count),
        oa_ratio_sum_fp=to_fixed_point(oa_ratio * count),
        phase_sep_sum_fp=to_fixed_point(phase_sep * count),
        turbidity_sum_fp=to_fixed_point(turbidity * count),
    )


class TestEmulsionDriftGate(unittest.TestCase):
    def test_extreme_positive_and_negative_logits_never_overflow_or_underflow(self) -> None:
        svc = EmulsionDriftGateService()
        w_high = svc.normalize_extreme_logits([10_000.0, 9_999.0, -10_000.0])
        w_low = svc.normalize_extreme_logits([-10_000.0, -10_001.0, -10_002.0])
        for weights in (w_high, w_low):
            self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in weights))
            self.assertAlmostEqual(sum(weights), 1.0, places=12)
        self.assertGreater(w_high[0], w_high[1])
        self.assertEqual(w_high[2], 0.0)

    def test_quarantines_emulsion_spike_stage_and_zeroes_update_weight(self) -> None:
        svc = EmulsionDriftGateService(EmulsionGateRule(rule_version="v1"))
        snap = CascadeReduceSnapshot(
            rule_version="v1",
            total_active_count=12,
            stage_accumulators={
                1: _stage_acc(1, phase_sep=27.0, turbidity=11.0),
                2: _stage_acc(2, phase_sep=31.0, turbidity=14.0),
                3: _stage_acc(3, phase_sep=140.0, turbidity=130.0, oa_ratio=2.1),
            },
            state_digest="d1",
            retained_delta_count=1,
        )
        decision = svc.evaluate_snapshot(snap)
        self.assertEqual(decision.quarantined_stage_ids, (3,))
        self.assertEqual(decision.healthy_stage_ids, (1, 2))
        self.assertEqual(decision.assessments[3].healthy_update_weight, 0.0)
        self.assertAlmostEqual(sum(decision.healthy_stage_weights.values()), 1.0, places=12)

    def test_filter_healthy_gradients_isolates_quarantined_stages(self) -> None:
        svc = EmulsionDriftGateService()
        snap = CascadeReduceSnapshot(
            rule_version="v1",
            total_active_count=8,
            stage_accumulators={
                1: _stage_acc(1, phase_sep=25.0, turbidity=10.0),
                2: _stage_acc(2, phase_sep=120.0, turbidity=110.0),
            },
            state_digest="d2",
            retained_delta_count=1,
        )
        decision = svc.evaluate_snapshot(snap)
        filtered = svc.filter_healthy_gradients({1: 0.8, 2: 9.5}, decision)
        self.assertAlmostEqual(filtered[1], 0.8, places=12)
        self.assertEqual(filtered[2], 0.0)

    def test_empty_snapshot_handled_without_error(self) -> None:
        svc = EmulsionDriftGateService()
        empty = CascadeReduceSnapshot(
            rule_version="v1",
            total_active_count=0,
            stage_accumulators={},
            state_digest="empty",
            retained_delta_count=0,
        )
        decision = svc.evaluate_snapshot(empty)
        self.assertEqual(decision.healthy_stage_ids, ())
        self.assertEqual(decision.quarantined_stage_ids, ())
        self.assertEqual(decision.healthy_stage_weights, {})

    def test_all_stages_quarantined_produces_empty_healthy_weights(self) -> None:
        svc = EmulsionDriftGateService()
        snap = CascadeReduceSnapshot(
            rule_version="v1",
            total_active_count=8,
            stage_accumulators={
                1: _stage_acc(1, phase_sep=150.0, turbidity=120.0),
                2: _stage_acc(2, phase_sep=160.0, turbidity=140.0),
            },
            state_digest="d3",
            retained_delta_count=1,
        )
        decision = svc.evaluate_snapshot(snap)
        self.assertEqual(decision.healthy_stage_ids, ())
        self.assertEqual(decision.quarantined_stage_ids, (1, 2))
        self.assertEqual(decision.healthy_stage_weights, {})

    def test_rule_update_tightens_emulsion_threshold(self) -> None:
        svc = EmulsionDriftGateService(EmulsionGateRule(rule_version="v1", emulsion_logit_threshold=10.0))
        snap = CascadeReduceSnapshot(
            rule_version="v1",
            total_active_count=4,
            stage_accumulators={1: _stage_acc(1, phase_sep=60.0, turbidity=45.0)},
            state_digest="d4",
            retained_delta_count=1,
        )
        d1 = svc.evaluate_snapshot(snap)
        self.assertEqual(d1.quarantined_stage_ids, ())

        svc.update_rule(EmulsionGateRule(rule_version="v2", emulsion_logit_threshold=2.0))
        d2 = svc.evaluate_snapshot(snap)
        self.assertEqual(d2.rule_version, "v2")
        self.assertEqual(d2.quarantined_stage_ids, (1,))

    def test_invalid_temperature_or_non_finite_logit_rejected(self) -> None:
        svc = EmulsionDriftGateService()
        with self.assertRaises(ValueError):
            svc.normalize_extreme_logits([1.0, math.inf])
        with self.assertRaises(ValueError):
            svc.normalize_extreme_logits([1.0], temperature=0.0)


if __name__ == "__main__":
    unittest.main()
