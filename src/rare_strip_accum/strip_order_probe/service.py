"""Five-way equivalence verifier and tracemalloc streaming benchmark service."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from ..acid_molar_align.contracts import AlignRule
from ..acid_molar_align.service import AcidMolarAlignService
from ..cascade_shard_sum.contracts import CascadeReduceSnapshot
from ..cascade_shard_sum.service import CascadeShardSumService
from ..emulsion_drift_gate.contracts import EmulsionGateRule
from ..emulsion_drift_gate.service import EmulsionDriftGateService
from ..mixer_stage_intake.contracts import IntakeRule, StageSample, StageStatus
from ..mixer_stage_intake.service import MixerStageIntakeService
from ..organic_ratio_step.contracts import RatioStepRule, StageControlParams
from ..organic_ratio_step.service import OrganicRatioStepService
from .contracts import BenchMetricsReport, ParityProbeReport, SyntheticCascadeConfig


class StripOrderProbeService:
    """Verifies exact batch-mode numeric equivalence and bounded O(N) streaming memory."""

    def generate_cascade_samples(
        self, config: SyntheticCascadeConfig | None = None
    ) -> tuple[list[StageSample], int]:
        """Generate deterministic synthetic rare-earth extraction stage telemetry."""
        cfg = config or SyntheticCascadeConfig()
        rng = random.Random(cfg.seed)
        samples: list[StageSample] = []
        seq = 0
        watermark_ms = cfg.base_ts_ms + cfg.samples_per_stage * 1_000

        for stage_id in range(1, cfg.stage_count + 1):
            for idx in range(cfg.samples_per_stage):
                seq += 1
                is_spike = cfg.emulsion_spike_stage == stage_id
                samples.append(
                    StageSample(
                        sample_id=f"s-{stage_id:02d}-{seq:05d}",
                        stage_id=stage_id,
                        shard_id=f"shard-{(seq - 1) % 4}",
                        sample_ts_ms=cfg.base_ts_ms + idx * 1_000 + stage_id * 10,
                        molar_acidity=round(cfg.acidity_offset + 0.08 * stage_id + rng.uniform(-0.18, 0.18), 6),
                        strip_rate=round(min(0.99, max(0.55, 0.89 + 0.008 * stage_id + rng.uniform(-0.04, 0.04))), 6),
                        partition_ratio=round(1.45 + 0.05 * stage_id + rng.uniform(-0.09, 0.09), 6),
                        oa_ratio=round(1.22 + rng.uniform(-0.06, 0.06), 6),
                        phase_sep_sec=round(135.0 + rng.uniform(0.0, 20.0) if is_spike else 26.0 + rng.uniform(-4.0, 6.0), 4),
                        turbidity_ntu=round(120.0 + rng.uniform(0.0, 30.0) if is_spike else 11.0 + rng.uniform(-2.0, 5.0), 4),
                    )
                )

        if cfg.include_masked_slots:
            samples.extend([
                StageSample("pad-wash-01", 1, "shard-0", cfg.base_ts_ms + 500, 9999.0, 0.01, 99.0, 9.0, status=StageStatus.WASHING),
                StageSample("pad-slot-02", 2, "shard-1", cfg.base_ts_ms + 700, -999.0, 0.0, 0.0, 0.0, status=StageStatus.PADDING, is_padding=True),
            ])
        if cfg.include_future_outliers:
            samples.append(
                StageSample("future-leak-01", 1, "shard-3", watermark_ms + 60_000, 50.0, 0.10, 4.0, 2.2)
            )
        return samples, watermark_ms

    def run_five_way_parity_probe(
        self,
        samples: Sequence[StageSample],
        watermark_ms: int,
        micro_batch_size: int = 7,
        shard_count: int = 4,
        rule_version: str = "v1",
        align_rule: AlignRule | None = None,
        gate_rule: EmulsionGateRule | None = None,
        step_rule: RatioStepRule | None = None,
    ) -> ParityProbeReport:
        """Verify exact equivalence across single, micro, full, shuffled, sharded, and padded."""
        rules = (
            IntakeRule(rule_version=rule_version),
            align_rule or AlignRule(rule_version=rule_version),
            gate_rule or EmulsionGateRule(rule_version=rule_version),
            step_rule or RatioStepRule(rule_version=rule_version, accum_steps=1),
        )
        step = max(1, micro_batch_size)
        shuffled = list(samples)
        random.Random(202611).shuffle(shuffled)
        extra_padded = list(samples) + [
            StageSample(f"extra-pad-{i}", (i % 4) + 1, "shard-pad", watermark_ms - 10, 12345.0, 0.05, 88.0, 5.0, status=StageStatus.PADDING, is_padding=True)
            for i in range(6)
        ]

        modes = {
            "full_batch": self._run_chunked([list(samples)], watermark_ms, rules),
            "single_record": self._run_chunked([[x] for x in samples], watermark_ms, rules),
            "micro_batch": self._run_chunked([list(samples[i : i + step]) for i in range(0, len(samples), step)], watermark_ms, rules),
            "shuffled_order": self._run_chunked([shuffled[i : i + step] for i in range(0, len(shuffled), step)], watermark_ms, rules),
            "multi_shard": self._run_sharded(samples, watermark_ms, max(2, shard_count), rules),
            "padded_batch": self._run_chunked([extra_padded], watermark_ms, rules),
        }

        full_snap, full_params = modes["full_batch"]
        padded_snap, padded_params = modes["padded_batch"]
        max_fp_delta = max(self._max_fp_delta(full_snap, s) for s, _ in modes.values())
        max_param_delta = max(self._max_param_delta(full_params, p) for _, p in modes.values())
        digests = {name: snap.state_digest for name, (snap, _) in modes.items()}
        padding_ok = (
            padded_snap.state_digest == full_snap.state_digest
            and self._max_param_delta(full_params, padded_params) == 0.0
        )
        return ParityProbeReport(
            rule_version=rule_version,
            total_input_samples=len(samples),
            active_samples=full_snap.total_active_count,
            max_fixed_point_delta=max_fp_delta,
            max_float_param_delta=max_param_delta,
            digests_by_mode=digests,
            padding_invariant=padding_ok,
            passed=(max_fp_delta == 0 and max_param_delta <= 1e-12 and padding_ok),
        )

    def run_streaming_benchmark(
        self,
        total_items: int = 800,
        batch_size: int = 40,
        stage_count: int = 8,
        max_retract_history: int = 32,
    ) -> BenchMetricsReport:
        """Benchmark throughput, P95 batch latency, and bounded tracemalloc peak memory."""
        if total_items < 1 or batch_size < 1:
            raise ValueError("total_items and batch_size must be >= 1")
        intake_svc, align_svc = MixerStageIntakeService(), AcidMolarAlignService()
        sum_svc = CascadeShardSumService(max_retract_history=max_retract_history)
        gate_svc, step_svc = EmulsionDriftGateService(), OrganicRatioStepService(RatioStepRule(accum_steps=4))

        batch_count = max(1, (total_items + batch_size - 1) // batch_size)
        latencies_ms: list[float] = []
        base_ts = 1_730_000_000_000
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()

        t0 = time.perf_counter()
        produced = 0
        for b_idx in range(batch_count):
            cur = min(batch_size, total_items - produced)
            if cur <= 0:
                break
            batch = [
                StageSample(
                    f"bench-{b_idx}-{i}", ((produced + i) % stage_count) + 1, f"shard-{(produced + i) % 4}",
                    base_ts + (produced + i) * 50, 2.45 + 0.05 * ((produced + i) % stage_count),
                    0.91 - 0.005 * ((produced + i) % 5), 1.60 + 0.03 * ((produced + i) % 4), 1.24 + 0.01 * ((produced + i) % 3),
                )
                for i in range(cur)
            ]
            produced += cur
            b0 = time.perf_counter()
            intake = intake_svc.ingest_batch(f"bench-b-{b_idx}", batch, watermark_ms=base_ts + produced * 50)
            delta, snap = sum_svc.apply_aligned_batch(align_svc.align_batch(intake))
            step_svc.accumulate_delta(delta, gate_svc.evaluate_snapshot(snap))
            step_svc.apply_if_ready()
            latencies_ms.append((time.perf_counter() - b0) * 1000.0)

        elapsed = max(1e-9, time.perf_counter() - t0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        latencies_ms.sort()
        p95 = latencies_ms[min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))]
        retained = sum_svc.snapshot().retained_delta_count
        return BenchMetricsReport(
            produced, len(latencies_ms), batch_size, elapsed, produced / elapsed,
            p95, peak_bytes / 1024.0, retained, retained <= max_retract_history,
        )

    def _run_chunked(
        self,
        chunks: Sequence[Sequence[StageSample]],
        watermark_ms: int,
        rules: tuple[IntakeRule, AlignRule, EmulsionGateRule, RatioStepRule],
    ) -> tuple[CascadeReduceSnapshot, dict[int, StageControlParams]]:
        i_rule, a_rule, g_rule, s_rule = rules
        intake_svc, align_svc = MixerStageIntakeService(i_rule), AcidMolarAlignService(a_rule)
        sum_svc = CascadeShardSumService(rule_version=i_rule.rule_version)
        gate_svc, step_svc = EmulsionDriftGateService(g_rule), OrganicRatioStepService(s_rule)

        deltas = [
            sum_svc.apply_aligned_batch(align_svc.align_batch(intake_svc.ingest_batch(f"c-{idx}", ch, watermark_ms)))[0]
            for idx, ch in enumerate(chunks)
        ]
        snap = sum_svc.snapshot()
        decision = gate_svc.evaluate_snapshot(snap)
        for delta in deltas:
            step_svc.accumulate_delta(delta, decision)
        return snap, step_svc.flush_step().updated_stages

    def _run_sharded(
        self,
        samples: Sequence[StageSample],
        watermark_ms: int,
        shard_count: int,
        rules: tuple[IntakeRule, AlignRule, EmulsionGateRule, RatioStepRule],
    ) -> tuple[CascadeReduceSnapshot, dict[int, StageControlParams]]:
        i_rule, a_rule, g_rule, s_rule = rules
        intake_svc, align_svc = MixerStageIntakeService(i_rule), AcidMolarAlignService(a_rule)
        sum_svc = CascadeShardSumService(rule_version=i_rule.rule_version)
        gate_svc, step_svc = EmulsionDriftGateService(g_rule), OrganicRatioStepService(s_rule)

        shard_deltas = []
        for s_idx in range(shard_count):
            bucket = [item for idx, item in enumerate(samples) if idx % shard_count == s_idx]
            aligned = align_svc.align_batch(intake_svc.ingest_batch(f"sh-{s_idx}", bucket, watermark_ms))
            shard_deltas.append(sum_svc.reduce_features(f"sh-{s_idx}", aligned.features))
        merged = sum_svc.merge_shard_deltas("merged", shard_deltas)
        snap = sum_svc.apply_delta(merged)
        step_svc.accumulate_delta(merged, gate_svc.evaluate_snapshot(snap))
        return snap, step_svc.flush_step().updated_stages

    def _max_fp_delta(self, left: CascadeReduceSnapshot, right: CascadeReduceSnapshot) -> int:
        max_diff = 0
        for sid in set(left.stage_accumulators) | set(right.stage_accumulators):
            a, b = left.stage_accumulators.get(sid), right.stage_accumulators.get(sid)
            if a is None or b is None:
                return 10**12
            max_diff = max(
                max_diff, abs(a.active_count - b.active_count),
                abs(a.acidity_centered_fp - b.acidity_centered_fp), abs(a.acidity_sq_fp - b.acidity_sq_fp),
                abs(a.strip_residual_fp - b.strip_residual_fp), abs(a.partition_centered_fp - b.partition_centered_fp),
                abs(a.gradient_sum_fp - b.gradient_sum_fp), abs(a.oa_ratio_sum_fp - b.oa_ratio_sum_fp),
            )
        return max_diff

    def _max_param_delta(
        self, left: dict[int, StageControlParams], right: dict[int, StageControlParams]
    ) -> float:
        max_diff = 0.0
        for sid in set(left) | set(right):
            a, b = left.get(sid), right.get(sid)
            if a is None or b is None:
                return float("inf")
            max_diff = max(max_diff, abs(a.oa_ratio - b.oa_ratio), abs(a.acid_flow_lpm - b.acid_flow_lpm))
        return max_diff
