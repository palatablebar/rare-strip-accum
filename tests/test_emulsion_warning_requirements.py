"""Requirement tests for emulsion-warning modulated control.

Covers the five operational guarantees from the task:

1. Emulsion warning continuously influences BOTH O/A ratio and acid-flow adjustment
   (graded per-stage weight, never a pure wait-and-see freeze).
2. Extreme turbidity closes only the offending stage; the next stage adjusts
   independently with its own full authority.
3. The same sampling segment yields bit-consistent control results whether submitted
   as one whole batch or as concurrently split shard batches.
4. Washing/empty slots and flat steady-state tanks keep their previous setpoints.
5. Interrupting during a warning window and resuming from the SQLite checkpoint yields
   exactly the same adjustment trajectory as a continuous run.
"""

from __future__ import annotations

import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rare_strip_accum.acid_molar_align.contracts import AlignRule
from rare_strip_accum.cascade_shard_sum.contracts import (
    BatchFixedDelta,
    StageFixedAccumulator,
    to_fixed_point,
)
from rare_strip_accum.emulsion_drift_gate.contracts import EmulsionGateDecision, EmulsionGateRule
from rare_strip_accum.emulsion_drift_gate.service import EmulsionDriftGateService
from rare_strip_accum.extract_ckpt_store.contracts import ExtractRuleBundle
from rare_strip_accum.http_api import RareStripRouter
from rare_strip_accum.mixer_stage_intake.contracts import IntakeRule, StageSample, StageStatus
from rare_strip_accum.organic_ratio_step.contracts import RatioStepRule, StageControlParams
from rare_strip_accum.organic_ratio_step.service import OrganicRatioStepService
from rare_strip_accum.pipeline import RareStripPipeline

BASE_TS = 1_730_000_000_000
WATERMARK_MS = BASE_TS + 100_000


def make_sample(
    sample_id: str,
    stage_id: int,
    ts_ms: int = BASE_TS + 1_000,
    acidity: float = 2.9,
    strip_rate: float = 0.88,
    partition_ratio: float = 1.65,
    oa_ratio: float = 1.25,
    phase_sep_sec: float = 28.0,
    turbidity_ntu: float = 12.0,
    status: StageStatus = StageStatus.ACTIVE,
    is_padding: bool = False,
) -> StageSample:
    return StageSample(
        sample_id=sample_id,
        stage_id=stage_id,
        shard_id=f"shard-{stage_id % 3}",
        sample_ts_ms=ts_ms,
        molar_acidity=acidity,
        strip_rate=strip_rate,
        partition_ratio=partition_ratio,
        oa_ratio=oa_ratio,
        phase_sep_sec=phase_sep_sec,
        turbidity_ntu=turbidity_ntu,
        status=status,
        is_padding=is_padding,
    )


def warning_gate_rule(**overrides: object) -> EmulsionGateRule:
    """Turbidity-focused band that isolates the warning curve from other gate terms."""
    params: dict[str, object] = dict(
        rule_version="v1",
        warning_turbidity_ntu=40.0,
        extreme_turbidity_ntu=100.0,
        warning_phase_sep_sec=10_000.0,
        extreme_phase_sep_sec=20_000.0,
        warning_logit_threshold=10**9,
        emulsion_logit_threshold=10**9,
    )
    params.update(overrides)
    return EmulsionGateRule(**params)  # type: ignore[arg-type]


def make_bundle(
    accum_steps: int = 1,
    base_lr: float = 0.1,
    max_grad_norm: float = 100.0,
    gate_rule: EmulsionGateRule | None = None,
) -> ExtractRuleBundle:
    return ExtractRuleBundle(
        "v1",
        IntakeRule("v1"),
        AlignRule("v1"),
        gate_rule or warning_gate_rule(),
        RatioStepRule(
            "v1",
            accum_steps=accum_steps,
            base_lr=base_lr,
            max_grad_norm=max_grad_norm,
        ),
    )


def _delta(batch_id: str, stage_grads: dict[int, tuple[int, float]]) -> BatchFixedDelta:
    deltas = {
        sid: StageFixedAccumulator(
            stage_id=sid,
            active_count=cnt,
            gradient_sum_fp=to_fixed_point(gsum),
        )
        for sid, (cnt, gsum) in stage_grads.items()
    }
    return BatchFixedDelta(batch_id, "v1", deltas, sum(cnt for cnt, _ in stage_grads.values()))


def warning_segment() -> list[StageSample]:
    """One segment: warning stage 1, healthy deviating stage 2, extreme stage 3,
    independent healthy next stage 4, washing stage 5, flat steady stage 6."""
    samples: list[StageSample] = []
    for i in range(8):
        # Stage 1 sits inside the turbidity warning band (60 NTU) and still has a
        # persistent acid/strip deviation driving a nonzero gradient.
        samples.append(
            make_sample(
                f"warn-1-{i}", 1, BASE_TS + 1_000 + i * 100,
                acidity=2.90, strip_rate=0.88, turbidity_ntu=60.0,
            )
        )
    for i in range(8):
        samples.append(
            make_sample(
                f"healthy-2-{i}", 2, BASE_TS + 1_000 + i * 100,
                acidity=2.95, strip_rate=0.86, turbidity_ntu=12.0,
            )
        )
    for i in range(8):
        samples.append(
            make_sample(
                f"extreme-3-{i}", 3, BASE_TS + 1_000 + i * 100,
                acidity=3.30, strip_rate=0.72, turbidity_ntu=130.0,
                phase_sep_sec=150.0,
            )
        )
    for i in range(8):
        # The stage immediately downstream of the extreme stage must keep full
        # independent correction authority.
        samples.append(
            make_sample(
                f"next-4-{i}", 4, BASE_TS + 1_000 + i * 100,
                acidity=2.85, strip_rate=0.88, turbidity_ntu=11.0,
            )
        )
    # Stage 5 is being washed: masked, zero contribution, setpoint untouched.
    samples.append(
        make_sample(
            "wash-5-0", 5, BASE_TS + 2_000, acidity=999.0, strip_rate=0.01,
            oa_ratio=9.0, phase_sep_sec=999.0, turbidity_ntu=999.0,
            status=StageStatus.WASHING,
        )
    )
    # Stage 6 readings are constant exactly at the aligned target -> zero gradient,
    # a flat steady-state tank whose setpoint must be retained.
    for i in range(6):
        samples.append(
            make_sample(
                f"steady-6-{i}", 6, BASE_TS + 1_000 + i * 100,
                acidity=2.50, strip_rate=0.92, partition_ratio=1.65,
                oa_ratio=1.25, turbidity_ntu=12.0, phase_sep_sec=28.0,
            )
        )
    return samples


def param_map(pipeline: RareStripPipeline) -> dict[int, tuple[float, float]]:
    raw = pipeline.get_state_summary()["stage_params"]
    return {int(sid): (p["oa_ratio"], p["acid_flow_lpm"]) for sid, p in raw.items()}


class TestWarningCurve(unittest.TestCase):
    def test_smooth_attenuation_bounded_monotone_and_endpoints(self) -> None:
        svc = EmulsionDriftGateService()
        self.assertEqual(svc.smooth_attenuation(10.0, 40.0, 100.0), 1.0)
        self.assertEqual(svc.smooth_attenuation(40.0, 40.0, 100.0), 1.0)
        self.assertEqual(svc.smooth_attenuation(100.0, 40.0, 100.0), 0.0)
        self.assertEqual(svc.smooth_attenuation(140.0, 40.0, 100.0), 0.0)
        values = [svc.smooth_attenuation(v, 40.0, 100.0) for v in range(40, 101, 5)]
        self.assertTrue(all(0.0 <= w <= 1.0 for w in values))
        self.assertEqual(values, sorted(values, reverse=True))
        mid = svc.smooth_attenuation(70.0, 40.0, 100.0, "smoothstep")
        self.assertAlmostEqual(mid, 0.5, places=12)
        linear_mid = svc.smooth_attenuation(70.0, 40.0, 100.0, "linear")
        self.assertAlmostEqual(linear_mid, 0.5, places=12)
        with self.assertRaises(ValueError):
            svc.smooth_attenuation(float("nan"), 40.0, 100.0)
        with self.assertRaises(ValueError):
            svc.smooth_attenuation(50.0, 80.0, 40.0)

    def test_decision_weights_are_stage_local_and_extreme_is_zero(self) -> None:
        from rare_strip_accum.cascade_shard_sum.contracts import CascadeReduceSnapshot

        svc = EmulsionDriftGateService(warning_gate_rule())

        def acc(sid: int, turb: float, sep: float = 28.0) -> StageFixedAccumulator:
            return StageFixedAccumulator(
                stage_id=sid,
                active_count=4,
                turbidity_sum_fp=to_fixed_point(turb * 4),
                phase_sep_sum_fp=to_fixed_point(sep * 4),
            )

        snap = CascadeReduceSnapshot(
            rule_version="v1", total_active_count=12,
            stage_accumulators={
                1: acc(1, 60.0),
                2: acc(2, 12.0),
                3: acc(3, 130.0, sep=150.0),
            },
            state_digest="curve", retained_delta_count=1,
        )
        decision = svc.evaluate_snapshot(snap)
        # t=60 in [40,100): smoothstep x=1/3 -> weight 1 - 7/27 = 20/27.
        self.assertAlmostEqual(decision.control_weights[1], 20.0 / 27.0, places=10)
        self.assertEqual(decision.control_weights[2], 1.0)
        self.assertEqual(decision.control_weights[3], 0.0)
        self.assertTrue(decision.assessments[3].is_quarantined)
        self.assertEqual(decision.assessments[3].control_weight, 0.0)
        self.assertEqual(decision.assessments[1].warning_weight, decision.control_weights[1])
        # The healthy next stage's weight does not depend on the extreme neighbor.
        self.assertEqual(svc.warning_weight(decision, 2), 1.0)
        self.assertIn(3, decision.quarantined_stage_ids)
        self.assertIn(2, decision.healthy_stage_ids)


class TestWarningModulatedStep(unittest.TestCase):
    def test_warning_weight_scales_both_oa_and_acid_flow(self) -> None:
        rule = RatioStepRule("v1", accum_steps=1, base_lr=0.1, max_grad_norm=100.0)
        svc = OrganicRatioStepService(rule)
        decision = EmulsionGateDecision(
            rule_version="v1", assessments={}, healthy_stage_ids=(1,),
            quarantined_stage_ids=(), healthy_stage_weights={1: 1.0},
            max_severity_logit=0.0, risk_entropy=0.0,
            control_weights={1: 0.5},
        )
        svc.accumulate_delta(_delta("w1", {1: (1, 1.0)}), decision)
        res = svc.flush_step()  # weights remembered from the decision
        self.assertTrue(res.applied)
        params = svc.current_params()[1]
        # Full step would be oa 1.15 / flow 12.05; half warning authority -> half delta.
        self.assertAlmostEqual(params.oa_ratio, 1.20, places=12)
        self.assertAlmostEqual(params.acid_flow_lpm, 12.025, places=12)
        self.assertAlmostEqual(res.warning_weights[1], 0.5, places=12)

        full = OrganicRatioStepService(rule)
        full.accumulate_delta(_delta("f1", {1: (1, 1.0)}))
        full_res = full.flush_step(control_weights={1: 1.0})
        full_params = full.current_params()[1]
        self.assertAlmostEqual(
            (1.25 - params.oa_ratio), 0.5 * (1.25 - full_params.oa_ratio), places=12
        )
        self.assertAlmostEqual(
            (params.acid_flow_lpm - 12.0),
            0.5 * (full_params.acid_flow_lpm - 12.0), places=12,
        )

    def test_zero_weight_closes_only_that_stage_next_stage_moves(self) -> None:
        svc = OrganicRatioStepService(
            RatioStepRule("v1", accum_steps=1, base_lr=0.1, max_grad_norm=100.0)
        )
        svc.accumulate_delta(_delta("c1", {1: (1, 1.0), 2: (1, 1.0)}))
        res = svc.flush_step(control_weights={1: 0.0, 2: 1.0})
        params = svc.current_params()
        self.assertEqual((params[1].oa_ratio, params[1].acid_flow_lpm), (1.25, 12.0))
        self.assertEqual((params[2].oa_ratio, params[2].acid_flow_lpm), (1.15, 12.05))
        self.assertIn(1, res.skipped_quarantined_stages)
        self.assertEqual(res.warning_weights[1], 0.0)
        self.assertEqual(res.warning_weights[2], 1.0)

    def test_flat_zero_gradient_steady_stage_keeps_existing_setpoint(self) -> None:
        rule = RatioStepRule("v1", accum_steps=1, base_lr=0.1)
        svc = OrganicRatioStepService(rule)
        discarded = svc.restore_state(
            rule, 2, {1: StageControlParams(1, 1.52, 14.3)}
        )
        self.assertEqual(discarded, 0)
        svc.accumulate_delta(_delta("steady", {1: (5, 0.0), 2: (1, 0.8)}))
        res = svc.flush_step(control_weights={1: 1.0, 2: 1.0})
        self.assertEqual(svc.current_params()[1], StageControlParams(1, 1.52, 14.3))
        self.assertIn(1, res.held_stages)
        self.assertAlmostEqual(res.mean_gradients[1], 0.0, places=15)
        self.assertNotEqual(svc.current_params()[2].oa_ratio, 1.25)


class TestPipelineWarningBehavior(unittest.TestCase):
    def test_warning_modulates_and_extreme_neighbor_still_adjusts(self) -> None:
        pipe = RareStripPipeline(":memory:")
        try:
            pipe.activate_rule_bundle(make_bundle(accum_steps=1))
            result = pipe.submit_stage_batch(
                "warning-segment", warning_segment(),
                watermark_ms=WATERMARK_MS, force_flush=True,
            )
            weights = {int(k): v for k, v in result["emulsion_gate"]["control_weights"].items()}
            self.assertLess(0.0, weights[1])
            self.assertLess(weights[1], 1.0)  # graded warning, not full authority
            self.assertEqual(weights[2], 1.0)
            self.assertEqual(weights[3], 0.0)
            self.assertEqual(weights[4], 1.0)
            self.assertIn(3, result["emulsion_gate"]["quarantined_stage_ids"])

            params = param_map(pipe)
            # Warning stage still corrects promptly, but by the attenuated amount.
            self.assertLess(params[1][0], 1.25)
            self.assertGreater(params[1][1], 12.0)
            # Healthy stages move the full unweighted step.
            self.assertAlmostEqual(params[2][0], 1.25 - 0.1 * _expected_mean_grad(2), places=8)
            self.assertAlmostEqual(params[4][0], 1.25 - 0.1 * _expected_mean_grad(4), places=8)
            # Extreme stage never enters the control set in a fresh pipeline.
            self.assertNotIn(3, params)
            # Flat steady stage retained at defaults.
            self.assertEqual(params[6], (1.25, 12.0))
            # Washing stage contributes no parameter at all.
            self.assertNotIn(5, params)
            step_summary = result["ratio_step"]
            self.assertIn(6, step_summary["held_stages"])
            self.assertIn(3, step_summary["skipped_quarantined_stages"])
        finally:
            pipe.close()

    def test_washing_stage_with_prior_setpoint_is_untouched(self) -> None:
        pipe = RareStripPipeline(":memory:")
        try:
            pipe.activate_rule_bundle(make_bundle(accum_steps=1))
            # Baseline: stage 5 active and deviating, so it acquires a non-default setpoint.
            baseline = [
                make_sample(f"base-wash-5-{i}", 5, BASE_TS + 1_000 + i * 100,
                            acidity=3.10, strip_rate=0.75, turbidity_ntu=12.0)
                for i in range(4)
            ]
            r0 = pipe.submit_stage_batch(
                "baseline", baseline, watermark_ms=WATERMARK_MS, force_flush=True
            )
            self.assertNotIn(5, r0["emulsion_gate"]["quarantined_stage_ids"])
            before = param_map(pipe)[5]
            self.assertNotEqual(before, (1.25, 12.0))

            # Next segment: stage 5 is under washing (masked), other stages healthy.
            washing_segment = [
                make_sample("wash-only-5", 5, BASE_TS + 5_000,
                           acidity=999.0, strip_rate=0.01, oa_ratio=9.0,
                           phase_sep_sec=999.0, turbidity_ntu=999.0,
                           status=StageStatus.WASHING),
            ]
            washing_segment.extend(
                make_sample(f"ok-1-{i}", 1, BASE_TS + 5_100 + i * 100,
                            acidity=2.60, strip_rate=0.91, turbidity_ntu=12.0)
                for i in range(4)
            )
            pipe.submit_stage_batch(
                "washing-segment", washing_segment,
                watermark_ms=WATERMARK_MS, force_flush=True,
            )
            after = param_map(pipe)[5]
            self.assertEqual(after, before)  # original setpoint preserved exactly
        finally:
            pipe.close()


def _expected_mean_grad(stage_id: int) -> float:
    """Reference mean local gradient for the deterministic warning_segment data."""
    # Recompute through the real alignment service to avoid hard-coding quantized floats.
    from rare_strip_accum.acid_molar_align.service import AcidMolarAlignService
    from rare_strip_accum.mixer_stage_intake.service import MixerStageIntakeService

    samples = [s for s in warning_segment() if s.stage_id == stage_id and s.status == StageStatus.ACTIVE]
    intake = MixerStageIntakeService().ingest_batch("ref", samples, WATERMARK_MS)
    aligned = AcidMolarAlignService().align_batch(intake)
    grads = [f.local_gradient for f in aligned.features if f.is_active]
    return sum(grads) / len(grads)


class TestWholeVsConcurrentSplit(unittest.TestCase):
    def _run_segment(self, mode: str, shards: int) -> tuple[dict[int, tuple[float, float]], str, int, dict]:
        pipe = RareStripPipeline(":memory:")
        try:
            pipe.activate_rule_bundle(make_bundle(accum_steps=4))
            if mode == "whole":
                result = pipe.submit_segment(
                    "seg-whole", warning_segment(), watermark_ms=WATERMARK_MS, shard_count=1
                )
            else:
                result = pipe.submit_segment(
                    f"seg-{mode}-{shards}", warning_segment(),
                    watermark_ms=WATERMARK_MS, shard_count=shards,
                    concurrent=(mode == "concurrent"),
                )
            state = pipe.get_state_summary()
            return param_map(pipe), state["checkpoint_digest"], state["step_index"], result
        finally:
            pipe.close()

    def test_segment_whole_sequential_split_and_concurrent_split_identical(self) -> None:
        whole_params, whole_digest, whole_step, whole_res = self._run_segment("whole", 1)
        seq_params, seq_digest, seq_step, seq_res = self._run_segment("sequential", 4)
        conc_params, conc_digest, conc_step, conc_res = self._run_segment("concurrent", 4)

        self.assertEqual(seq_params, whole_params)
        self.assertEqual(conc_params, whole_params)
        self.assertEqual(seq_digest, whole_digest)
        self.assertEqual(conc_digest, whole_digest)
        self.assertEqual((seq_step, conc_step), (whole_step, whole_step))
        self.assertTrue(conc_res["segment"]["concurrent"])
        self.assertEqual(sum(conc_res["segment"]["shard_active_counts"]),
                         whole_res["intake"]["active_count"])
        # Warning weights resolved from the same aggregate verdict.
        self.assertEqual(
            conc_res["ratio_step"]["warning_weights"],
            whole_res["ratio_step"]["warning_weights"],
        )

    def test_concurrent_submit_stage_batches_match_single_whole_batch(self) -> None:
        samples = warning_segment()
        # Reference: one whole forced step with the same accumulation window rule.
        whole_pipe = RareStripPipeline(":memory:")
        try:
            whole_pipe.activate_rule_bundle(make_bundle(accum_steps=4))
            whole_pipe.submit_stage_batch(
                "window-whole", samples, watermark_ms=WATERMARK_MS, force_flush=True
            )
            whole_params = param_map(whole_pipe)
            whole_digest = whole_pipe.get_state_summary()["checkpoint_digest"]
        finally:
            whole_pipe.close()

        # Split the identical segment round-robin into four concurrently submitted
        # batches; accum_steps=4 makes the fourth serialized submission flush once.
        split_pipe = RareStripPipeline(":memory:")
        try:
            split_pipe.activate_rule_bundle(make_bundle(accum_steps=4))
            chunks = [samples[i::4] for i in range(4)]
            errors: list[BaseException] = []

            def worker(index: int, chunk: list[StageSample]) -> None:
                try:
                    split_pipe.submit_stage_batch(
                        f"window-shard-{index}", chunk, watermark_ms=WATERMARK_MS
                    )
                except BaseException as exc:  # pragma: no cover - failure reporting
                    errors.append(exc)

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda args: worker(*args), enumerate(chunks)))
            self.assertEqual(errors, [])
            state = split_pipe.get_state_summary()
            self.assertEqual(state["step_index"], 1)
            self.assertEqual(state["pending_accum"]["micro_batches_pending"], 0)
            self.assertEqual(param_map(split_pipe), whole_params)
            self.assertEqual(state["checkpoint_digest"], whole_digest)
        finally:
            split_pipe.close()

    def test_concurrent_service_accumulation_is_deterministic(self) -> None:
        from rare_strip_accum.acid_molar_align.service import AcidMolarAlignService
        from rare_strip_accum.cascade_shard_sum.service import CascadeShardSumService
        from rare_strip_accum.mixer_stage_intake.service import MixerStageIntakeService

        samples = warning_segment()
        intake, align = MixerStageIntakeService(), AcidMolarAlignService()
        gate = EmulsionDriftGateService(warning_gate_rule())

        whole_sum = CascadeShardSumService()
        aligned = align.align_batch(intake.ingest_batch("svc-whole", samples, WATERMARK_MS))
        whole_delta, whole_snap = whole_sum.apply_aligned_batch(aligned)
        decision = gate.evaluate_snapshot(whole_snap)

        whole_step = OrganicRatioStepService(
            RatioStepRule("v1", accum_steps=1, base_lr=0.1, max_grad_norm=100.0)
        )
        whole_step.accumulate_delta(whole_delta, decision)
        whole_step.flush_step(decision.control_weights)
        whole_params = {s: (p.oa_ratio, p.acid_flow_lpm) for s, p in whole_step.current_params().items()}

        shard_deltas = []
        for idx, chunk in enumerate([samples[i::4] for i in range(4)]):
            shard_aligned = align.align_batch(
                intake.ingest_batch(f"svc-shard-{idx}", chunk, WATERMARK_MS)
            )
            shard_deltas.append(
                CascadeShardSumService().reduce_features(
                    f"svc-shard-{idx}", shard_aligned.features
                )
            )

        concurrent_step = OrganicRatioStepService(
            RatioStepRule("v1", accum_steps=1, base_lr=0.1, max_grad_norm=100.0)
        )
        errors: list[BaseException] = []

        def accumulate(delta: BatchFixedDelta) -> None:
            try:
                concurrent_step.accumulate_delta(delta, decision)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=accumulate, args=(d,)) for d in shard_deltas]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        concurrent_step.flush_step(decision.control_weights)
        concurrent_params = {
            s: (p.oa_ratio, p.acid_flow_lpm) for s, p in concurrent_step.current_params().items()
        }
        self.assertEqual(concurrent_params, whole_params)

    def test_concurrent_http_split_requests_share_pipeline_safely(self) -> None:
        samples = warning_segment()
        pipe = RareStripPipeline(":memory:")
        try:
            pipe.activate_rule_bundle(make_bundle(accum_steps=4))
            router = RareStripRouter(pipe)
            chunks = [samples[i::4] for i in range(4)]
            errors: list[str] = []

            def post(index: int, chunk: list[StageSample]) -> int:
                import json

                body = json.dumps({
                    "batch_key": f"http-shard-{index}",
                    "samples": [s.to_dict() for s in chunk],
                    "watermark_ms": WATERMARK_MS,
                }).encode()
                code, payload = router.dispatch("POST", "/api/v1/extract/stages", body)
                if code != 200:
                    errors.append(f"{index}:{code}:{payload}")
                return code

            with ThreadPoolExecutor(max_workers=4) as pool:
                codes = list(pool.map(lambda args: post(*args), enumerate(chunks)))
            self.assertEqual(codes, [200, 200, 200, 200])
            self.assertEqual(errors, [])
            state = pipe.get_state_summary()
            self.assertEqual(state["step_index"], 1)
            self.assertEqual(state["pending_accum"]["micro_batches_pending"], 0)
        finally:
            pipe.close()


    def test_http_segment_shard_endpoint_matches_whole(self) -> None:
        import json

        samples = warning_segment()
        whole_pipe = RareStripPipeline(":memory:")
        try:
            whole_pipe.activate_rule_bundle(make_bundle(accum_steps=4))
            whole_router = RareStripRouter(whole_pipe)
            body = json.dumps({
                "batch_key": "http-seg-whole", "samples": [s.to_dict() for s in samples],
                "watermark_ms": WATERMARK_MS, "force_flush": True,
            }).encode()
            code, _ = whole_router.dispatch("POST", "/api/v1/extract/stages", body)
            self.assertEqual(code, 200)
            whole_params = param_map(whole_pipe)
            whole_digest = whole_pipe.get_state_summary()["checkpoint_digest"]
        finally:
            whole_pipe.close()

        shard_pipe = RareStripPipeline(":memory:")
        try:
            shard_pipe.activate_rule_bundle(make_bundle(accum_steps=4))
            router = RareStripRouter(shard_pipe)
            body = json.dumps({
                "batch_key": "http-seg-shards", "samples": [s.to_dict() for s in samples],
                "watermark_ms": WATERMARK_MS, "shard_count": 4, "concurrent_shards": True,
            }).encode()
            code, payload = router.dispatch("POST", "/api/v1/extract/stages", body)
            self.assertEqual(code, 200, msg=payload)
            self.assertTrue(payload["segment"]["concurrent"])
            self.assertEqual(param_map(shard_pipe), whole_params)
            self.assertEqual(shard_pipe.get_state_summary()["checkpoint_digest"], whole_digest)
        finally:
            shard_pipe.close()


class TestInterruptResumeEquivalence(unittest.TestCase):
    def _batches(self) -> list[list[StageSample]]:
        samples = warning_segment()
        return [samples[i::5] for i in range(5)]

    def _continuous(self, db_path: str, accum: int) -> tuple[dict[int, tuple[float, float]], str, int]:
        pipe = RareStripPipeline(db_path)
        try:
            pipe.activate_rule_bundle(make_bundle(accum_steps=accum))
            for i, batch in enumerate(self._batches()):
                pipe.submit_stage_batch(f"cont-{i}", batch, watermark_ms=WATERMARK_MS)
            state = pipe.get_state_summary()
            return param_map(pipe), state["checkpoint_digest"], state["step_index"]
        finally:
            pipe.close()

    def _interrupt_and_resume(
        self, db_path: str, accum: int, cut: int
    ) -> tuple[dict[int, tuple[float, float]], str, int, dict]:
        first = RareStripPipeline(db_path)
        try:
            first.activate_rule_bundle(make_bundle(accum_steps=accum))
            batches = self._batches()
            for i in range(cut):
                first.submit_stage_batch(f"int-{i}", batches[i], watermark_ms=WATERMARK_MS)
            checkpoint = first.store.get_latest_checkpoint()
            pending_at_cut = dict(checkpoint.pending_state or {})
        finally:
            first.close()

        resumed = RareStripPipeline(db_path)
        try:
            batches = self._batches()
            for i in range(cut, len(batches)):
                resumed.submit_stage_batch(
                    f"resume-{i}", batches[i], watermark_ms=WATERMARK_MS
                )
            state = resumed.get_state_summary()
            return (
                param_map(resumed),
                state["checkpoint_digest"],
                state["step_index"],
                pending_at_cut,
            )
        finally:
            resumed.close()

    def test_resume_matches_continuous_mid_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cont_db = str(Path(tmp) / "continuous.db")
            resume_db = str(Path(tmp) / "resume.db")
            continuous = self._continuous(cont_db, accum=3)
            resumed, digest, step, pending = self._interrupt_and_resume(resume_db, 3, cut=2)
            params, cont_digest, cont_step = continuous
            self.assertEqual(pending["micro_batches_pending"], 2)
            self.assertEqual(resumed, params)
            self.assertEqual(digest, cont_digest)
            self.assertEqual(step, cont_step)
            max_diff = max(
                max(abs(resumed[s][0] - params[s][0]), abs(resumed[s][1] - params[s][1]))
                for s in params
            )
            self.assertEqual(max_diff, 0.0)

    def test_resume_matches_continuous_after_flush_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cont_db = str(Path(tmp) / "continuous-flush.db")
            resume_db = str(Path(tmp) / "resume-flush.db")
            params, cont_digest, cont_step = self._continuous(cont_db, accum=2)
            resumed, digest, step, pending = self._interrupt_and_resume(resume_db, 2, cut=3)
            # cut=3 with accum_steps=2: batches 0+1 flushed at 1, batch 2 is pending=1.
            self.assertEqual(pending["micro_batches_pending"], 1)
            self.assertEqual(resumed, params)
            self.assertEqual(digest, cont_digest)
            self.assertEqual(step, cont_step)

    def test_pending_checkpoint_is_persisted_as_sqlite_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "pending.db")
            pipe = RareStripPipeline(db_path)
            try:
                pipe.activate_rule_bundle(make_bundle(accum_steps=4))
                pipe.submit_stage_batch(
                    "pend-1", self._batches()[0], watermark_ms=WATERMARK_MS
                )
                record = pipe.store.get_latest_checkpoint()
                self.assertEqual(record.step_index, 0)
                self.assertEqual(record.pending_state["micro_batches_pending"], 1)
                self.assertTrue(record.pending_state["stage_grad_sum_fp"])
            finally:
                pipe.close()
            # Raw SQLite row carries the pending JSON column.
            import sqlite3

            conn = sqlite3.connect(db_path)
            try:
                row = conn.execute(
                    "SELECT pending_json FROM cascade_checkpoints ORDER BY revision DESC LIMIT 1"
                ).fetchone()
                self.assertIn("micro_batches_pending", row[0])
            finally:
                conn.close()


class TestWarningReplayFacade(unittest.TestCase):
    def test_pipeline_warning_replay_reports_all_checks(self) -> None:
        pipe = RareStripPipeline(":memory:")
        try:
            report = pipe.run_warning_replay()
            self.assertTrue(report["all_checks_passed"], msg=report)
            self.assertTrue(report["whole_concurrent_split_equivalent"])
            self.assertTrue(report["interrupt_resume_equivalent"])
            self.assertTrue(report["extreme_stage_isolated_next_independent"])
            self.assertTrue(report["steady_and_washing_hold_setpoints"])
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
