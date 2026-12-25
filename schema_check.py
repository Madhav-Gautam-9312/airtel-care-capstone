"""Schema and contract validation helpers for Part A."""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence


class SchemaError(ValueError):
    """Raised when a dataset violates its required contract."""


def require_columns(columns: Iterable[str], expected: Sequence[str], dataset: str) -> None:
    col_set = set(columns)
    missing = [c for c in expected if c not in col_set]
    if missing:
        raise SchemaError(f"{dataset}: missing required columns: {missing}")


def require_non_empty(rows: Sequence[Mapping[str, object]], dataset: str) -> None:
    if not rows:
        raise SchemaError(f"{dataset}: expected at least 1 row, got 0")


def validate_ticket_rows(rows: Sequence[Mapping[str, object]]) -> list[str]:
    expected = [
        "ticket_id",
        "subscriber_id",
        "created_at",
        "category",
        "channel",
        "priority",
        "city",
        "agent_id",
        "resolution_hours",
        "text",
    ]
    require_non_empty(rows, "tickets")
    require_columns(rows[0].keys(), expected, "tickets")

    warnings: list[str] = []
    seen_ids: set[str] = set()
    allowed_categories = {"billing", "router", "roaming", "sim", "cancellation", "other"}
    allowed_channels = {"app", "call", "store"}
    allowed_priorities = {"Low", "Medium", "High"}

    for idx, row in enumerate(rows):
        tid = str(row.get("ticket_id") or "").strip()
        if not tid:
            raise SchemaError(f"tickets row {idx}: missing ticket_id")
        if tid in seen_ids:
            warnings.append(f"duplicate ticket_id={tid}")
        seen_ids.add(tid)

        if row.get("category") not in allowed_categories:
            warnings.append(f"{tid}: unexpected category={row.get('category')}")
        if row.get("channel") not in allowed_channels:
            warnings.append(f"{tid}: unexpected channel={row.get('channel')}")
        if row.get("priority") not in allowed_priorities:
            warnings.append(f"{tid}: unexpected priority={row.get('priority')}")

    return warnings
