"""Part A.1: Paginated ingestion from MockTicketAPI with retries and deduplication."""
from __future__ import annotations

import json
import os
import time
from typing import Any

import requests

from mock_api import MockTicketAPI
from schema_check import validate_ticket_rows


def fetch_all_tickets(
    api: MockTicketAPI,
    per_page: int = 50,
    max_retries: int = 5,
    sleep_scale: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    headers = {"Authorization": f"Bearer {api.TOKEN}"}
    page = 1
    by_id: dict[str, dict[str, Any]] = {}
    stats = {
        "pages_fetched": 0,
        "raw_records_seen": 0,
        "duplicates_skipped": 0,
        "retries_429": 0,
        "retries_timeout": 0,
    }

    while True:
        attempt = 0
        payload: list[dict[str, Any]] | None = None

        while True:
            attempt += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["retries_timeout"] += 1
                if attempt > max_retries:
                    raise
                if sleep_scale > 0:
                    time.sleep(sleep_scale)
                continue

            if resp.status_code == 429:
                stats["retries_429"] += 1
                if attempt > max_retries:
                    raise RuntimeError(f"Rate limited repeatedly on page {page}")
                retry_after = float(resp.headers.get("Retry-After", "1") or "1")
                if sleep_scale > 0:
                    time.sleep(min(retry_after, 2.0) * sleep_scale)
                continue

            if not resp.ok:
                raise RuntimeError(f"API error {resp.status_code} on page {page}: {resp.json()}")

            payload = resp.json() or []
            break

        if not payload:
            break

        stats["pages_fetched"] += 1
        stats["raw_records_seen"] += len(payload)

        for rec in payload:
            tid = rec["ticket_id"]
            if tid in by_id:
                stats["duplicates_skipped"] += 1
                continue
            by_id[tid] = rec

        if len(payload) < per_page:
            break
        page += 1

    tickets = sorted(by_id.values(), key=lambda r: r["ticket_id"])
    return tickets, stats


def main() -> None:
    os.makedirs("data", exist_ok=True)
    api = MockTicketAPI("data/ticket_store.json")
    tickets, stats = fetch_all_tickets(api, per_page=50)
    warnings = validate_ticket_rows(tickets)

    out_path = "data/ingested_tickets.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(tickets, f, indent=2)

    print(f"Ingested {len(tickets)} unique tickets -> {out_path}")
    print("Stats:", stats)
    if warnings:
        print(f"Schema warnings ({len(warnings)}):", warnings[:10])


if __name__ == "__main__":
    main()
