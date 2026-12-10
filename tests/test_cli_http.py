"""Unit tests for CLI commands and HTTP API routes."""

from __future__ import annotations

import json
import threading
import unittest
from urllib.request import urlopen

from rare_strip_accum.acid_molar_align.contracts import AlignRule
from rare_strip_accum.cli import run_bench, run_demo, run_fault_replay
from rare_strip_accum.emulsion_drift_gate.contracts import EmulsionGateRule
from rare_strip_accum.extract_ckpt_store.contracts import ExtractRuleBundle
from rare_strip_accum.http_api import RareStripRouter, create_http_server
from rare_strip_accum.mixer_stage_intake.contracts import IntakeRule
from rare_strip_accum.organic_ratio_step.contracts import RatioStepRule
from rare_strip_accum.pipeline import RareStripPipeline


def _samples() -> list[dict[str, object]]:
    return [
        {"sample_id": "http-1", "stage_id": 1, "shard_id": "shard-0", "sample_ts_ms": 10_000, "molar_acidity": 2.55, "strip_rate": 0.91, "partition_ratio": 1.62, "oa_ratio": 1.24},
        {"sample_id": "http-2", "stage_id": 2, "shard_id": "shard-1", "sample_ts_ms": 10_100, "molar_acidity": 2.70, "strip_rate": 0.89, "partition_ratio": 1.70, "oa_ratio": 1.28},
    ]


class TestCliAndHttpApi(unittest.TestCase):
    def test_cli_demo_bench_and_fault_replay_succeed(self) -> None:
        demo = run_demo(stages=4, per_stage=5, db_path=":memory:")
        self.assertTrue(demo["batch_parity_passed"])
        self.assertEqual(demo["batch_parity_max_fp_delta"], 0)
        bench = run_bench(items=120, batch_size=30, stages=4)
        self.assertTrue(bench["memory_bounded"])
        self.assertEqual(bench["total_items"], 120)
        replay = run_fault_replay()
        self.assertTrue(replay["all_checks_passed"])
        self.assertTrue(replay["late_retraction_exact"])
        self.assertTrue(replay["rollback_buffer_isolated"])

    def test_http_healthz_and_routes_dispatch(self) -> None:
        pipe = RareStripPipeline(":memory:")
        try:
            router = RareStripRouter(pipe)
            code_h, health = router.dispatch("GET", "/healthz")
            self.assertEqual((code_h, health["status"], health["rule_version"]), (200, "ok", "v1"))
            code_r, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code_r, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertTrue({"/api/v1/extract/stages", "/api/v1/extract/state", "/api/v1/extract/audit", "/api/v1/extract/rollback"} <= paths)
        finally:
            pipe.close()

    def test_http_submit_stages_state_and_audit(self) -> None:
        pipe = RareStripPipeline(":memory:")
        try:
            router = RareStripRouter(pipe)
            body = json.dumps({"batch_key": "api-batch-1", "samples": _samples(), "watermark_ms": 12_000, "force_flush": True}).encode()
            code, res = router.dispatch("POST", "/api/v1/extract/stages", body)
            self.assertEqual((code, res["revision"], res["is_duplicate_replay"]), (200, 1, False))
            code_s, state = router.dispatch("GET", "/api/v1/extract/state")
            self.assertEqual((code_s, state["total_active_count"], state["step_index"]), (200, 2, 1))
            code_a, audit = router.dispatch("GET", "/api/v1/extract/audit?limit=10")
            self.assertEqual((code_a, len(audit["commits"]), audit["commits"][0]["batch_key"]), (200, 1, "api-batch-1"))
        finally:
            pipe.close()

    def test_http_rollback_and_retract_endpoints(self) -> None:
        pipe = RareStripPipeline(":memory:")
        try:
            router = RareStripRouter(pipe)
            body = json.dumps({"batch_key": "ret-1", "samples": _samples(), "watermark_ms": 12_000}).encode()
            router.dispatch("POST", "/api/v1/extract/stages", body)
            v2 = ExtractRuleBundle("v2", IntakeRule("v2"), AlignRule("v2", ref_acidity_anchor=2.9), EmulsionGateRule("v2"), RatioStepRule("v2"))
            pipe.activate_rule_bundle(v2)
            code_rb, rb = router.dispatch("POST", "/api/v1/extract/rollback", json.dumps({"action": "version_rollback", "target_version": "v1"}).encode())
            self.assertEqual((code_rb, rb["restored_version"]), (200, "v1"))
            code_ret, ret = router.dispatch("POST", "/api/v1/extract/rollback", json.dumps({"action": "retract", "batch_key": "ret-1"}).encode())
            self.assertEqual((code_ret, ret["retracted"]), (200, True))
        finally:
            pipe.close()

    def test_http_404_and_400_error_responses(self) -> None:
        pipe = RareStripPipeline(":memory:")
        try:
            router = RareStripRouter(pipe)
            code_404, err_404 = router.dispatch("GET", "/api/v1/unknown")
            code_400, err_400 = router.dispatch("POST", "/api/v1/extract/stages", b"{not-json")
            self.assertEqual((code_404, err_404["error"]), (404, "not_found"))
            self.assertEqual((code_400, err_400["error"]), (400, "bad_request"))
        finally:
            pipe.close()

    def test_http_duplicate_batch_is_idempotent(self) -> None:
        pipe = RareStripPipeline(":memory:")
        try:
            router = RareStripRouter(pipe)
            body = json.dumps({"batch_key": "dup-api", "samples": _samples(), "watermark_ms": 12_000}).encode()
            code1, res1 = router.dispatch("POST", "/api/v1/extract/stages", body)
            code2, res2 = router.dispatch("POST", "/api/v1/extract/stages", body)
            self.assertEqual((code1, code2, res1["is_duplicate_replay"], res2["is_duplicate_replay"]), (200, 200, False, True))
            self.assertEqual(res1["revision"], res2["revision"])
        finally:
            pipe.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        pipe = RareStripPipeline(":memory:")
        server = create_http_server(pipe, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read().decode("utf-8"))["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=1.0)
            pipe.close()


if __name__ == "__main__":
    unittest.main()
