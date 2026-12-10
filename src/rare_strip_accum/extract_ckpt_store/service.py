"""SQLite WAL rule, idempotent commit, and optimistic-locked checkpoint store."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

from ..acid_molar_align.contracts import AlignRule
from ..cascade_shard_sum.contracts import BatchFixedDelta, CascadeReduceSnapshot, StageFixedAccumulator
from ..emulsion_drift_gate.contracts import EmulsionGateRule
from ..mixer_stage_intake.contracts import IntakeRule
from ..organic_ratio_step.contracts import RatioStepRule, StageControlParams
from .contracts import (
    CascadeCheckpointRecord,
    CommitReceipt,
    ExtractRuleBundle,
    OptimisticLockError,
    RollbackReceipt,
    StageCommitRecord,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS extract_rules (rule_version TEXT PRIMARY KEY, "
    "is_active INTEGER NOT NULL DEFAULT 0, intake_rule_json TEXT NOT NULL, "
    "align_rule_json TEXT NOT NULL, gate_rule_json TEXT NOT NULL, "
    "step_rule_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS stage_commits (batch_key TEXT PRIMARY KEY, "
    "rule_version TEXT NOT NULL, revision INTEGER NOT NULL, status TEXT NOT NULL, "
    "payload_digest TEXT NOT NULL, active_count INTEGER NOT NULL, masked_count INTEGER NOT NULL, "
    "quarantined_count INTEGER NOT NULL, watermark_ms INTEGER NOT NULL, "
    "delta_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cascade_checkpoints (checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "revision INTEGER NOT NULL UNIQUE, rule_version TEXT NOT NULL, watermark_ms INTEGER NOT NULL, "
    "step_index INTEGER NOT NULL, state_digest TEXT NOT NULL, accumulators_json TEXT NOT NULL, "
    "params_json TEXT NOT NULL, pending_json TEXT NOT NULL DEFAULT '{}', created_at_ms INTEGER NOT NULL)",
)

# Columns added after the initial snapshot; applied idempotently to older database files.
_MIGRATION_SQL = (
    "ALTER TABLE cascade_checkpoints ADD COLUMN pending_json TEXT NOT NULL DEFAULT '{}'",
)


class ExtractCkptStoreService:
    """Persists extract_rules, stage_commits, and cascade_checkpoints in SQLite WAL."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "busy_timeout=5000"):
                self._conn.execute(f"PRAGMA {pragma}")
            for ddl in _SCHEMA_SQL:
                self._conn.execute(ddl)
            for migration in _MIGRATION_SQL:
                try:
                    self._conn.execute(migration)
                except sqlite3.OperationalError as exc:
                    if "duplicate column name" not in str(exc):
                        raise
            if self._conn.execute("SELECT COUNT(*) FROM extract_rules").fetchone()[0] == 0:
                self.register_rule_bundle(ExtractRuleBundle.default_v1(), activate=True)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _current_rev(self, conn: sqlite3.Connection) -> int:
        return int(conn.execute("SELECT COALESCE(MAX(revision), 0) FROM cascade_checkpoints").fetchone()[0])

    def register_rule_bundle(self, bundle: ExtractRuleBundle, activate: bool = True) -> ExtractRuleBundle:
        """Persist a versioned rule bundle and optionally activate it atomically."""
        now_ms = int(time.time() * 1000)
        with self._write_tx() as conn:
            if activate:
                conn.execute("UPDATE extract_rules SET is_active = 0")
            conn.execute(
                "INSERT OR REPLACE INTO extract_rules VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    bundle.rule_version, 1 if activate else 0,
                    json.dumps(bundle.intake_rule.to_dict(), sort_keys=True),
                    json.dumps(bundle.align_rule.to_dict(), sort_keys=True),
                    json.dumps(bundle.gate_rule.to_dict(), sort_keys=True),
                    json.dumps(bundle.step_rule.to_dict(), sort_keys=True), now_ms,
                ),
            )
        return self.get_rule_bundle(bundle.rule_version)

    def get_active_rule_bundle(self) -> ExtractRuleBundle:
        with self._lock:
            row = self._conn.execute("SELECT * FROM extract_rules WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                raise LookupError("No active rule bundle found in extract_rules")
            return self._row_to_bundle(row)

    def get_rule_bundle(self, rule_version: str) -> ExtractRuleBundle:
        with self._lock:
            row = self._conn.execute("SELECT * FROM extract_rules WHERE rule_version = ?", (rule_version,)).fetchone()
            if row is None:
                raise LookupError(f"Unknown rule_version: {rule_version}")
            return self._row_to_bundle(row)

    def list_rule_versions(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT rule_version FROM extract_rules ORDER BY created_at_ms ASC, rule_version ASC").fetchall()
            return [str(r["rule_version"]) for r in rows]

    def get_latest_checkpoint(self) -> CascadeCheckpointRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM cascade_checkpoints ORDER BY revision DESC LIMIT 1").fetchone()
            if row is None:
                return CascadeCheckpointRecord(0, self.get_active_rule_bundle().rule_version, 0, 0, "empty", {}, {}, 0)
            return self._row_to_checkpoint(row)

    def commit_batch_atomic(
        self, batch_key: str, expected_revision: int, payload_digest: str, delta: BatchFixedDelta,
        snapshot: CascadeReduceSnapshot, params: Mapping[int, StageControlParams], step_index: int,
        watermark_ms: int, active_count: int, masked_count: int, quarantined_count: int,
        pending_state: Mapping[str, Any] | None = None,
    ) -> CommitReceipt:
        """Atomically record an idempotent stage batch commit with optimistic locking."""
        now_ms = int(time.time() * 1000)
        with self._write_tx() as conn:
            existing = conn.execute("SELECT revision, rule_version FROM stage_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if existing is not None:
                ckpt = conn.execute("SELECT state_digest FROM cascade_checkpoints WHERE revision = ?", (existing["revision"],)).fetchone()
                return CommitReceipt(batch_key, int(existing["revision"]), True, str(existing["rule_version"]), str(ckpt["state_digest"]) if ckpt else snapshot.state_digest)

            current_rev = self._current_rev(conn)
            if expected_revision != current_rev:
                raise OptimisticLockError(f"Expected revision {expected_revision}, actual {current_rev}")
            next_rev = current_rev + 1
            conn.execute(
                "INSERT INTO stage_commits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    batch_key, snapshot.rule_version, next_rev, "COMMITTED", payload_digest,
                    active_count, masked_count, quarantined_count, watermark_ms,
                    json.dumps(delta.to_dict(), sort_keys=True), now_ms,
                ),
            )
            self._insert_checkpoint(conn, next_rev, snapshot.rule_version, watermark_ms, step_index, snapshot.state_digest, snapshot.stage_accumulators, params, now_ms, pending_state)
            return CommitReceipt(batch_key, next_rev, False, snapshot.rule_version, snapshot.state_digest)

    def get_commit(self, batch_key: str) -> StageCommitRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM stage_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            return None if row is None else self._row_to_commit(row)

    def mark_batch_retracted(
        self, batch_key: str, expected_revision: int, snapshot: CascadeReduceSnapshot,
        params: Mapping[int, StageControlParams], step_index: int, watermark_ms: int,
        pending_state: Mapping[str, Any] | None = None,
    ) -> int:
        """Mark a committed batch as RETRACTED and persist a new checkpoint revision."""
        now_ms = int(time.time() * 1000)
        with self._write_tx() as conn:
            current_rev = self._current_rev(conn)
            if expected_revision != current_rev:
                raise OptimisticLockError(f"Retract lock mismatch: {expected_revision} != {current_rev}")
            cur = conn.execute("UPDATE stage_commits SET status = 'RETRACTED' WHERE batch_key = ? AND status = 'COMMITTED'", (batch_key,))
            if cur.rowcount == 0:
                raise LookupError(f"Commit {batch_key} not found or already retracted")
            next_rev = current_rev + 1
            self._insert_checkpoint(conn, next_rev, snapshot.rule_version, watermark_ms, step_index, snapshot.state_digest, snapshot.stage_accumulators, params, now_ms, pending_state)
            return next_rev

    def rollback_to_version(self, target_rule_version: str) -> RollbackReceipt:
        """Atomically reactivate target_rule_version and restore its latest checkpoint."""
        now_ms = int(time.time() * 1000)
        with self._write_tx() as conn:
            active_row = conn.execute("SELECT rule_version FROM extract_rules WHERE is_active = 1 LIMIT 1").fetchone()
            prev_version = str(active_row["rule_version"]) if active_row else "v1"
            if conn.execute("SELECT 1 FROM extract_rules WHERE rule_version = ?", (target_rule_version,)).fetchone() is None:
                raise LookupError(f"Target rule version not found: {target_rule_version}")
            conn.execute("UPDATE extract_rules SET is_active = 0")
            conn.execute("UPDATE extract_rules SET is_active = 1 WHERE rule_version = ?", (target_rule_version,))

            prior = conn.execute("SELECT * FROM cascade_checkpoints WHERE rule_version = ? ORDER BY revision DESC LIMIT 1", (target_rule_version,)).fetchone()
            next_rev = self._current_rev(conn) + 1
            base = self._row_to_checkpoint(prior) if prior is not None else CascadeCheckpointRecord(0, target_rule_version, 0, 0, "empty", {}, {}, now_ms)
            self._insert_checkpoint(conn, next_rev, target_rule_version, base.watermark_ms, base.step_index, base.state_digest, base.stage_accumulators, base.stage_params, now_ms, base.pending_state)
            restored = CascadeCheckpointRecord(next_rev, target_rule_version, base.watermark_ms, base.step_index, base.state_digest, base.stage_accumulators, base.stage_params, now_ms, base.pending_state)
            return RollbackReceipt(prev_version, target_rule_version, next_rev, restored)

    def list_audit_commits(self, limit: int = 50) -> list[StageCommitRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM stage_commits ORDER BY revision DESC LIMIT ?", (max(1, int(limit)),)).fetchall()
            return [self._row_to_commit(r) for r in rows]

    def _insert_checkpoint(
        self, conn: sqlite3.Connection, revision: int, rule_version: str, watermark_ms: int,
        step_index: int, state_digest: str, accumulators: Mapping[int, StageFixedAccumulator],
        params: Mapping[int, StageControlParams], now_ms: int,
        pending_state: Mapping[str, Any] | None = None,
    ) -> None:
        pending_payload = json.dumps(dict(pending_state or {}), sort_keys=True)
        conn.execute(
            "INSERT INTO cascade_checkpoints (revision, rule_version, watermark_ms, step_index, "
            "state_digest, accumulators_json, params_json, pending_json, created_at_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                revision, rule_version, watermark_ms, step_index, state_digest,
                json.dumps({str(k): v.to_dict() for k, v in sorted(accumulators.items())}, sort_keys=True),
                json.dumps({str(k): v.to_dict() for k, v in sorted(params.items())}, sort_keys=True),
                pending_payload, now_ms,
            ),
        )

    def _row_to_bundle(self, row: sqlite3.Row) -> ExtractRuleBundle:
        return ExtractRuleBundle(
            str(row["rule_version"]), IntakeRule(**json.loads(row["intake_rule_json"])),
            AlignRule(**json.loads(row["align_rule_json"])), EmulsionGateRule(**json.loads(row["gate_rule_json"])),
            RatioStepRule(**json.loads(row["step_rule_json"])), bool(row["is_active"]),
        )

    def _row_to_commit(self, row: sqlite3.Row) -> StageCommitRecord:
        return StageCommitRecord(
            str(row["batch_key"]), str(row["rule_version"]), int(row["revision"]),
            str(row["status"]), str(row["payload_digest"]), int(row["active_count"]),
            int(row["masked_count"]), int(row["quarantined_count"]), int(row["watermark_ms"]),
            BatchFixedDelta.from_dict(json.loads(row["delta_json"])), int(row["created_at_ms"]),
        )

    def _row_to_checkpoint(self, row: sqlite3.Row) -> CascadeCheckpointRecord:
        pending_raw = row["pending_json"] if "pending_json" in row.keys() else "{}"
        try:
            pending_state = json.loads(pending_raw or "{}")
        except (json.JSONDecodeError, TypeError):
            pending_state = {}
        return CascadeCheckpointRecord(
            int(row["revision"]), str(row["rule_version"]), int(row["watermark_ms"]),
            int(row["step_index"]), str(row["state_digest"]),
            {int(k): StageFixedAccumulator.from_dict(v) for k, v in json.loads(row["accumulators_json"]).items()},
            {int(k): StageControlParams.from_dict(v) for k, v in json.loads(row["params_json"]).items()},
            int(row["created_at_ms"]),
            dict(pending_state) if isinstance(pending_state, dict) else {},
        )
