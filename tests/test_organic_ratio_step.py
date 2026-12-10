"""Unit tests for organic_ratio_step micro-batch accumulation, clipping, and version isolation."""

from __future__ import annotations

import unittest

from rare_strip_accum.cascade_shard_sum.contracts import (
    BatchFixedDelta,
    StageFixedAccumulator,
    to_fixed_point,
)
from rare_strip_accum.emulsion_drift_gate.contracts import EmulsionGateDecision
from rare_strip_accum.organic_ratio_step import (
    OrganicRatioStepService,
    RatioStepRule,
    StageControlParams,
)


def _delta(batch_id: str, stage_grads: dict[int, tuple[int, float]], ver: str = "v1") -> BatchFixedDelta:
    deltas = {
        sid: StageFixedAccumulator(stage_id=sid, active_count=cnt, gradient_sum_fp=to_fixed_point(gsum))
        for sid, (cnt, gsum) in stage_grads.items()
    }
    return BatchFixedDelta(batch_id, ver, deltas, sum(cnt for cnt, _ in stage_grads.values()))


class TestOrganicRatioStep(unittest.TestCase):
    def test_micro_batch_accumulation_equals_full_batch_step(self) -> None:
        micro_svc = OrganicRatioStepService(RatioStepRule("v1", accum_steps=3, base_lr=0.1, max_grad_norm=5.0))
        full_svc = OrganicRatioStepService(RatioStepRule("v1", accum_steps=1, base_lr=0.1, max_grad_norm=5.0))
        micro_svc.accumulate_delta(_delta("m1", {1: (2, 0.8), 2: (1, -0.3)}))
        self.assertFalse(micro_svc.apply_if_ready().applied)
        micro_svc.accumulate_delta(_delta("m2", {1: (1, 0.5), 2: (2, -0.9)}))
        self.assertFalse(micro_svc.apply_if_ready().applied)
        micro_svc.accumulate_delta(_delta("m3", {1: (1, 0.3), 2: (1, -0.4)}))
        micro_res = micro_svc.apply_if_ready()

        full_svc.accumulate_delta(_delta("full", {1: (4, 1.6), 2: (4, -1.6)}))
        full_res = full_svc.apply_if_ready()
        self.assertTrue(micro_res.applied)
        self.assertEqual(micro_res.updated_stages[1].oa_ratio, full_res.updated_stages[1].oa_ratio)
        self.assertEqual(micro_res.updated_stages[2].oa_ratio, full_res.updated_stages[2].oa_ratio)

    def test_l2_norm_clipping_bounds_extreme_gradients(self) -> None:
        svc = OrganicRatioStepService(RatioStepRule("v1", accum_steps=1, base_lr=0.1, max_grad_norm=1.0))
        svc.accumulate_delta(_delta("big", {1: (1, 6.0), 2: (1, 8.0)}))
        res = svc.apply_if_ready()
        self.assertAlmostEqual(res.raw_grad_norm, 10.0, places=9)
        self.assertAlmostEqual(res.clipped_grad_norm, 1.0, places=9)
        self.assertAlmostEqual(res.clip_factor, 0.1, places=9)

    def test_learning_rate_decay_decreases_across_steps(self) -> None:
        svc = OrganicRatioStepService(RatioStepRule("v1", accum_steps=1, base_lr=0.1, lr_decay=0.25))
        svc.accumulate_delta(_delta("s1", {1: (1, 0.4)}))
        r1 = svc.apply_if_ready()
        svc.accumulate_delta(_delta("s2", {1: (1, 0.4)}))
        r2 = svc.apply_if_ready()
        self.assertAlmostEqual(r1.effective_lr, 0.1, places=12)
        self.assertAlmostEqual(r2.effective_lr, 0.08, places=12)

    def test_version_switch_discards_stale_pending_gradients(self) -> None:
        svc = OrganicRatioStepService(RatioStepRule("v1", accum_steps=4))
        svc.accumulate_delta(_delta("stale-1", {1: (2, 10.0)}, "v1"))
        svc.accumulate_delta(_delta("stale-2", {1: (2, 10.0)}, "v1"))
        discarded = svc.switch_rule_version(RatioStepRule("v2", accum_steps=1))
        self.assertEqual((discarded, svc.pending_state().micro_batches_pending, svc.pending_state().discarded_stale_batches), (2, 0, 2))
        with self.assertRaises(ValueError):
            svc.accumulate_delta(_delta("late-v1", {1: (1, 1.0)}, "v1"))

    def test_quarantined_stage_skipped_during_accumulation(self) -> None:
        svc = OrganicRatioStepService(RatioStepRule("v1", accum_steps=1))
        decision = EmulsionGateDecision("v1", {}, (1,), (2,), {1: 1.0}, 7.0, 0.1)
        svc.accumulate_delta(_delta("q1", {1: (1, 0.5), 2: (1, 9.0)}), gate_decision=decision)
        res = svc.apply_if_ready()
        self.assertIn(1, res.mean_gradients)
        self.assertNotIn(2, res.mean_gradients)
        self.assertEqual(res.skipped_quarantined_stages, (2,))

    def test_physical_oa_ratio_and_acid_flow_bounds_enforced(self) -> None:
        svc = OrganicRatioStepService(RatioStepRule("v1", accum_steps=1, base_lr=5.0, max_grad_norm=10.0, min_oa_ratio=0.60, max_oa_ratio=2.40, min_acid_flow=4.0, max_acid_flow=28.0))
        svc.accumulate_delta(_delta("clamp", {1: (1, 10.0), 2: (1, -10.0)}))
        res = svc.apply_if_ready()
        self.assertEqual((res.updated_stages[1].oa_ratio, res.updated_stages[1].acid_flow_lpm), (0.60, 28.0))
        self.assertEqual((res.updated_stages[2].oa_ratio, res.updated_stages[2].acid_flow_lpm), (2.40, 4.0))

    def test_restore_state_resets_params_and_clears_dirty_buffer(self) -> None:
        rule = RatioStepRule("v1", accum_steps=4)
        svc = OrganicRatioStepService(rule)
        svc.accumulate_delta(_delta("dirty", {1: (2, 1.5)}))
        discarded = svc.restore_state(rule, 3, {1: StageControlParams(1, 1.18, 13.2)})
        self.assertEqual((discarded, svc.step_index, svc.pending_state().micro_batches_pending), (1, 3, 0))
        self.assertAlmostEqual(svc.current_params()[1].oa_ratio, 1.18, places=9)


if __name__ == "__main__":
    unittest.main()
