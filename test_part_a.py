"""Unit tests for Part A ingestion, schema validation, and cleaning."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import requests

from mock_api import MockTicketAPI
from part_a_clean import clean_subscribers, clean_tickets
from part_a_ingest import fetch_all_tickets
from schema_check import SchemaError, require_columns, validate_ticket_rows


def test_fetch_all_tickets_handles_retries_and_dedup() -> None:
    api = MockTicketAPI("data/ticket_store.json")
    tickets, stats = fetch_all_tickets(api, per_page=50, sleep_scale=0.0)

    assert len(tickets) == 3582
    assert stats["duplicates_skipped"] == 12
    assert stats["retries_429"] == 9
    assert stats["retries_timeout"] == 1
    assert [t["ticket_id"] for t in tickets] == sorted(t["ticket_id"] for t in tickets)
    assert validate_ticket_rows(tickets) == []


def test_fetch_all_tickets_raises_on_persistent_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    api = MockTicketAPI("data/ticket_store.json")

    def always_timeout(page: int = 1, per_page: int = 50, headers: dict[str, str] | None = None):
        raise requests.exceptions.Timeout("forced timeout")

    monkeypatch.setattr(api, "get", always_timeout)
    with pytest.raises(requests.exceptions.Timeout):
        fetch_all_tickets(api, per_page=50, max_retries=1, sleep_scale=0.0)


def test_schema_check_rejects_missing_columns() -> None:
    with pytest.raises(SchemaError):
        require_columns(["ticket_id", "category"], ["ticket_id", "subscriber_id"], "tickets")


def test_clean_subscribers_and_tickets(tmp_path: Path) -> None:
    out_subs = tmp_path / "clean_subscribers.csv"
    out_audit = tmp_path / "part_a_audit.json"
    out_tickets = tmp_path / "clean_tickets.csv"

    subs_df, audit = clean_subscribers(
        raw_path="data/raw_subscribers.csv",
        plans_path="data/plans.csv",
        out_path=str(out_subs),
        audit_path=str(out_audit),
    )
    tickets_df = clean_tickets(
        ingested_path="data/ingested_tickets.json",
        out_path=str(out_tickets),
    )

    assert out_subs.exists()
    assert out_audit.exists()
    assert out_tickets.exists()

    assert len(subs_df) == 2400
    assert subs_df["subscriber_id"].is_unique
    assert audit["raw_rows"] == 2450
    assert audit["exact_duplicates_removed"] == 30
    assert audit["key_duplicates_removed"] == 20
    assert audit["orphan_plan_rows"] == 12

    saved_audit = json.loads(out_audit.read_text(encoding="utf-8"))
    assert saved_audit == audit

    assert len(tickets_df) == 3582
    assert "text_clean" in tickets_df.columns
    assert pd.api.types.is_numeric_dtype(tickets_df["resolution_hours"])
