"""Unit and integration tests for Part B SQLite database and SQL queries."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from part_b_load import load_database


@pytest.fixture(scope="module")
def loaded_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, int]]:
    db_path = tmp_path_factory.mktemp("part_b") / "care_test.db"
    counts = load_database(db_path=str(db_path))
    return db_path, counts


def test_table_row_counts_and_quarantine(loaded_db: tuple[Path, dict[str, int]]) -> None:
    db_path, counts = loaded_db

    assert counts == {
        "plans": 8,
        "agents": 30,
        "subscribers": 2388,
        "orphan_subscribers": 12,
        "monthly_usage": 14328,
        "tickets": 3568,
    }

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        for table, expected in counts.items():
            actual = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            assert actual == expected, f"{table}: expected {expected}, got {actual}"

        # Quarantine invariant: orphaned plan IDs stay out of subscribers and in orphan_subscribers.
        valid_plan_ids = {
            r[0] for r in conn.execute("SELECT plan_id FROM plans").fetchall()
        }
        sub_plan_ids = {
            r[0] for r in conn.execute("SELECT DISTINCT plan_id FROM subscribers").fetchall()
        }
        orphan_plan_ids = [
            r[0] for r in conn.execute("SELECT plan_id FROM orphan_subscribers").fetchall()
        ]
        assert sub_plan_ids.issubset(valid_plan_ids)
        assert len(orphan_plan_ids) == 12
        assert all(pid not in valid_plan_ids for pid in orphan_plan_ids)

        # No quarantined subscriber IDs should leak into subscribers, monthly_usage, or tickets.
        orphan_ids = {
            r[0] for r in conn.execute("SELECT subscriber_id FROM orphan_subscribers").fetchall()
        }
        sub_ids = {
            r[0] for r in conn.execute("SELECT subscriber_id FROM subscribers").fetchall()
        }
        usage_orphan_overlap = conn.execute(
            "SELECT COUNT(*) FROM monthly_usage WHERE subscriber_id IN "
            "(SELECT subscriber_id FROM orphan_subscribers)"
        ).fetchone()[0]
        ticket_orphan_overlap = conn.execute(
            "SELECT COUNT(*) FROM tickets WHERE subscriber_id IN "
            "(SELECT subscriber_id FROM orphan_subscribers)"
        ).fetchone()[0]

        assert sub_ids.isdisjoint(orphan_ids)
        assert usage_orphan_overlap == 0
        assert ticket_orphan_overlap == 0
    finally:
        conn.close()


def test_foreign_key_and_schema_integrity(loaded_db: tuple[Path, dict[str, int]]) -> None:
    db_path, _ = loaded_db
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        integrity = conn.execute("PRAGMA integrity_check;").fetchone()[0]
        assert integrity == "ok"

        fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        assert fk_violations == []

        # Verify expected indexes exist.
        indexes = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name LIKE 'idx_%'"
            ).fetchall()
        }
        expected_indexes = {
            "idx_subscribers_plan_churn",
            "idx_subscribers_city_contract",
            "idx_subscribers_audit_flags",
            "idx_usage_month_sub",
            "idx_tickets_subscriber_created",
            "idx_tickets_cat_chan_city",
            "idx_tickets_agent_res",
        }
        assert expected_indexes.issubset(indexes)
    finally:
        conn.close()


def test_queries_sql_execution_and_shapes(loaded_db: tuple[Path, dict[str, int]]) -> None:
    db_path, _ = loaded_db
    sql_text = Path("queries.sql").read_text(encoding="utf-8")
    parts = re.split(r"^-- name: (\w+)\s*$", sql_text, flags=re.M)
    named_queries = list(zip(parts[1::2], parts[2::2]))

    expected_names = {
        "churn_by_contract",
        "churn_and_revenue_by_plan",
        "ticket_sla_by_category_channel",
        "usage_trend_churn_vs_retained",
        "agent_handle_time_delta",
    }
    assert {name for name, _ in named_queries} == expected_names

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        for name, sql in named_queries:
            df = pd.read_sql_query(sql.strip().rstrip(";"), conn)
            assert not df.empty, f"Query {name} returned no rows"

            committed_csv = Path(f"outputs/sql_{name}.csv")
            assert committed_csv.exists(), f"Missing committed artifact {committed_csv}"
            committed_df = pd.read_csv(committed_csv)
            assert df.shape == committed_df.shape, (
                f"{name}: db shape {df.shape} != csv shape {committed_df.shape}"
            )
            assert list(df.columns) == list(committed_df.columns)
    finally:
        conn.close()
