"""Part B: Load cleaned CSVs and reference tables into SQLite (data/care.db)."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd


def _to_bool_int(val: Any) -> int:
    if isinstance(val, (int, float)) and not pd.isna(val):
        return 1 if int(val) != 0 else 0
    s = str(val or "").strip().lower()
    return 1 if s in {"1", "true", "yes"} else 0


def _to_nullable_int(val: Any) -> int | None:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    if s == "" or s.lower() in {"na", "null", "none", "nan"}:
        return None
    return int(float(s))


def _to_nullable_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    if s == "" or s.lower() in {"na", "null", "none", "nan"}:
        return None
    return float(s)


def load_database(
    db_path: str = "data/care.db",
    schema_path: str = "schema.sql",
    plans_csv: str = "data/plans.csv",
    agents_csv: str = "data/agents.csv",
    subscribers_csv: str = "outputs/clean_subscribers.csv",
    usage_csv: str = "data/monthly_usage.csv",
    tickets_csv: str = "outputs/clean_tickets.csv",
) -> dict[str, int]:
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    db_file = Path(db_path)
    if db_file.exists():
        db_file.unlink()

    plans_df = pd.read_csv(plans_csv, dtype=str, keep_default_na=False)
    agents_df = pd.read_csv(agents_csv, dtype=str, keep_default_na=False)
    subs_df = pd.read_csv(subscribers_csv, dtype=str, keep_default_na=False)
    usage_df = pd.read_csv(usage_csv, dtype=str, keep_default_na=False)
    tickets_df = pd.read_csv(tickets_csv, dtype=str, keep_default_na=False)

    valid_plan_ids = set(plans_df["plan_id"].str.strip())
    valid_agent_ids = set(agents_df["agent_id"].str.strip())

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        schema_sql = Path(schema_path).read_text(encoding="utf-8")
        conn.executescript(schema_sql)

        with conn:
            plan_rows = [
                (
                    r["plan_id"].strip(),
                    r["plan_name"].strip(),
                    r["line"].strip(),
                    int(r["monthly_price_inr"]),
                    int(r["data_cap_gb"]),
                )
                for _, r in plans_df.iterrows()
            ]
            conn.executemany(
                "INSERT INTO plans VALUES (?, ?, ?, ?, ?)",
                plan_rows,
            )

            agent_rows = [
                (
                    r["agent_id"].strip(),
                    r["agent_name"].strip(),
                    r["city"].strip(),
                    float(r["hours_before"]),
                    float(r["hours_after"]),
                )
                for _, r in agents_df.iterrows()
            ]
            conn.executemany(
                "INSERT INTO agents VALUES (?, ?, ?, ?, ?)",
                agent_rows,
            )

            sub_rows: list[tuple[Any, ...]] = []
            orphan_rows: list[tuple[Any, ...]] = []
            for _, r in subs_df.iterrows():
                plan_id = r["plan_id"].strip()
                is_orphan = _to_bool_int(r.get("is_orphan_plan", 0))
                row_tuple = (
                    r["subscriber_id"].strip(),
                    r["name"].strip(),
                    r["phone"].strip(),
                    r["city"].strip(),
                    plan_id,
                    r["contract"].strip(),
                    _to_nullable_int(r["tenure_months"]),
                    _to_nullable_float(r["monthly_charges_inr"]),
                    _to_nullable_float(r["total_billed_inr"]),
                    _to_nullable_int(r["support_calls_30d"]),
                    r["autopay"].strip(),
                    r["signup_date"].strip(),
                    r["last_updated"].strip(),
                    r["cancellation_reason"].strip(),
                    _to_bool_int(r["retention_offer_declined"]),
                    _to_bool_int(r["churned"]),
                    is_orphan,
                    _to_bool_int(r.get("is_invalid_charges", 0)),
                    _to_bool_int(r.get("is_invalid_tenure", 0)),
                    _to_bool_int(r.get("is_invalid_signup_date", 0)),
                )
                if plan_id not in valid_plan_ids:
                    orphan_rows.append(row_tuple)
                else:
                    sub_rows.append(row_tuple)

            conn.executemany(
                """
                INSERT INTO subscribers VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                sub_rows,
            )
            if orphan_rows:
                conn.executemany(
                    """
                    INSERT INTO orphan_subscribers VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    orphan_rows,
                )

            loaded_sub_ids = {row[0] for row in sub_rows}
            usage_rows = [
                (
                    r["subscriber_id"].strip(),
                    r["month"].strip(),
                    float(r["data_gb"]),
                )
                for _, r in usage_df.iterrows()
                if r["subscriber_id"].strip() in loaded_sub_ids
            ]
            conn.executemany(
                "INSERT INTO monthly_usage VALUES (?, ?, ?)",
                usage_rows,
            )

            ticket_rows = [
                (
                    r["ticket_id"].strip(),
                    r["subscriber_id"].strip(),
                    r["created_at"].strip(),
                    r["category"].strip(),
                    r["channel"].strip(),
                    r["priority"].strip(),
                    r["city"].strip(),
                    r["agent_id"].strip(),
                    _to_nullable_float(r["resolution_hours"]),
                    r["text"],
                    r["text_clean"],
                )
                for _, r in tickets_df.iterrows()
                if r["subscriber_id"].strip() in loaded_sub_ids
                and r["agent_id"].strip() in valid_agent_ids
            ]
            conn.executemany(
                "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ticket_rows,
            )

        counts = {
            "plans": len(plan_rows),
            "agents": len(agent_rows),
            "subscribers": len(sub_rows),
            "orphan_subscribers": len(orphan_rows),
            "monthly_usage": len(usage_rows),
            "tickets": len(ticket_rows),
        }
        return counts
    finally:
        conn.close()


def main() -> None:
    counts = load_database()
    print("Loaded data/care.db:", counts)


if __name__ == "__main__":
    main()
