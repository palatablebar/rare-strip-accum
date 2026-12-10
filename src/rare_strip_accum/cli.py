"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .http_api import create_http_server
from .pipeline import RareStripPipeline
from .strip_order_probe.contracts import SyntheticCascadeConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rare-strip-accum",
        description="Rare-earth extraction stage acidity & stripping ratio alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run full synthetic cascade alignment demonstration")
    demo_p.add_argument("--stages", type=int, default=8, help="Number of mixer-settler stages")
    demo_p.add_argument("--per-stage", type=int, default=10, help="Samples per stage")
    demo_p.add_argument("--db-path", default=":memory:", help="SQLite checkpoint database path")

    bench_p = sub.add_parser("bench", help="Run streaming throughput and tracemalloc benchmark")
    bench_p.add_argument("--items", type=int, default=800, help="Total streaming samples")
    bench_p.add_argument("--batch-size", type=int, default=40, help="Samples per micro-batch")
    bench_p.add_argument("--stages", type=int, default=8, help="Number of extraction stages")

    sub.add_parser(
        "fault-replay",
        help="Verify 5-way parity, late retraction, duplicate replay, and rollback isolation",
    )

    sub.add_parser(
        "warning-replay",
        help="Verify emulsion-warning modulated control, concurrent split parity, and resume equivalence",
    )

    serve_p = sub.add_parser("serve", help="Start the pure-stdlib HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument(
        "--db-path",
        default=os.environ.get("RARE_STRIP_DB_PATH", ":memory:"),
        help="SQLite checkpoint database path",
    )
    return parser


def run_demo(stages: int = 8, per_stage: int = 10, db_path: str = ":memory:") -> dict[str, object]:
    pipeline = RareStripPipeline(db_path=db_path)
    try:
        cfg = SyntheticCascadeConfig(
            stage_count=stages,
            samples_per_stage=per_stage,
            seed=9916,
            include_masked_slots=True,
            emulsion_spike_stage=min(stages, 6),
            include_future_outliers=True,
        )
        samples, watermark_ms = pipeline.probe.generate_cascade_samples(cfg)
        parity = pipeline.probe.run_five_way_parity_probe(samples, watermark_ms=watermark_ms)

        half = len(samples) // 2
        b1 = pipeline.submit_stage_batch("demo-batch-01", samples[:half], watermark_ms=watermark_ms)
        b2 = pipeline.submit_stage_batch(
            "demo-batch-02", samples[half:], watermark_ms=watermark_ms, force_flush=True
        )
        state = pipeline.get_state_summary()
        return {
            "command": "demo",
            "active_rule_version": state["rule_version"],
            "watermark_ms": state["watermark_ms"],
            "checkpoint_digest": state["checkpoint_digest"],
            "batch_parity_max_fp_delta": parity.max_fixed_point_delta,
            "batch_parity_max_param_delta": parity.max_float_param_delta,
            "batch_parity_passed": parity.passed,
            "quarantined_emulsion_stages": state["emulsion_gate"]["quarantined_stage_ids"],
            "batch_1_summary": b1["intake"],
            "batch_2_summary": b2["intake"],
            "updated_stage_count": len(state["stage_params"]),
        }
    finally:
        pipeline.close()


def run_bench(items: int = 800, batch_size: int = 40, stages: int = 8) -> dict[str, object]:
    pipeline = RareStripPipeline(db_path=":memory:")
    try:
        report = pipeline.probe.run_streaming_benchmark(
            total_items=items,
            batch_size=batch_size,
            stage_count=stages,
        )
        return {"command": "bench", **report.to_dict()}
    finally:
        pipeline.close()


def run_fault_replay() -> dict[str, object]:
    pipeline = RareStripPipeline(db_path=":memory:")
    try:
        return {"command": "fault-replay", **pipeline.run_fault_replay()}
    finally:
        pipeline.close()


def run_warning_replay() -> dict[str, object]:
    pipeline = RareStripPipeline(db_path=":memory:")
    try:
        return pipeline.run_warning_replay()
    finally:
        pipeline.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        result = run_demo(stages=args.stages, per_stage=args.per_stage, db_path=args.db_path)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if result["batch_parity_passed"] else 1

    if args.command == "bench":
        result = run_bench(items=args.items, batch_size=args.batch_size, stages=args.stages)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if result["memory_bounded"] else 1

    if args.command == "fault-replay":
        result = run_fault_replay()
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if result["all_checks_passed"] else 1

    if args.command == "warning-replay":
        result = run_warning_replay()
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if result["all_checks_passed"] else 1

    if args.command == "serve":
        pipeline = RareStripPipeline(db_path=args.db_path)
        server = create_http_server(pipeline, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
