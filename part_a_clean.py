"""Part A.2: Deterministic cleaning and audit report for subscribers and tickets."""
from __future__ import annotations

import csv
import json
import os
import re
from datetime import datetime
from typing import Any

import pandas as pd

from schema_check import require_columns, validate_ticket_rows

CONTRACT_MAP = {
    "month-to-month": "month-to-month",
    "month to month": "month-to-month",
    "mnth-to-month": "month-to-month",
    "one-year": "one-year",
    "one year": "one-year",
    "two-year": "two-year",
    "two year": "two-year",
}

MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan"}


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return re.sub(r"\s+", " ", str(val).strip())


def _to_float_or_none(val: Any) -> float | None:
    s = _clean_str(val)
    if not s or s.lower() in MISSING_TOKENS:
        return None
    s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def _normalize_phone(val: Any) -> str:
    digits = re.sub(r"\D", "", _clean_str(val))
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    return digits


def _parse_date_or_none(val: Any) -> str | None:
    s = _clean_str(val)
    if not s or s.lower() in MISSING_TOKENS:
        return None
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d"):
        try:
            dt = datetime.strptime(s, fmt)
            if dt.year < 1990 or dt.year > 2030:
                return None
            return dt.date().isoformat()
        except ValueError:
            continue
    return None


def clean_subscribers(
    raw_path: str = "data/raw_subscribers.csv",
    plans_path: str = "data/plans.csv",
    out_path: str = "outputs/clean_subscribers.csv",
    audit_path: str = "outputs/part_a_audit.json",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw_df = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    plans_df = pd.read_csv(plans_path, dtype=str, keep_default_na=False)

    expected_cols = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "total_billed_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "last_updated",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
    ]
    require_columns(raw_df.columns, expected_cols, "raw_subscribers")

    raw_rows = len(raw_df)
    df = raw_df.drop_duplicates().copy()
    exact_dups_removed = raw_rows - len(df)

    df["subscriber_id"] = df["subscriber_id"].map(_clean_str)
    df["name"] = df["name"].map(lambda x: _clean_str(x).title())
    df["phone"] = df["phone"].map(_normalize_phone)
    df["city"] = df["city"].map(lambda x: _clean_str(x).title())
    df["plan_id"] = df["plan_id"].map(lambda x: _clean_str(x).upper())
    df["contract_clean"] = df["contract"].map(
        lambda x: CONTRACT_MAP.get(re.sub(r"\s+", " ", _clean_str(x).lower()), _clean_str(x).lower())
    )
    df["contract"] = df["contract_clean"]
    df.drop(columns=["contract_clean"], inplace=True)

    df["tenure_num"] = df["tenure_months"].map(_to_float_or_none)
    df["charges_num"] = df["monthly_charges_inr"].map(_to_float_or_none)
    df["billed_num"] = df["total_billed_inr"].map(_to_float_or_none)
    df["calls_num"] = df["support_calls_30d"].map(_to_float_or_none)
    df["last_updated_dt"] = df["last_updated"].map(_parse_date_or_none)
    df["signup_date_clean"] = df["signup_date"].map(_parse_date_or_none)

    valid_plans = set(plans_df["plan_id"].map(_clean_str))
    df["is_orphan_plan"] = ~df["plan_id"].isin(valid_plans)
    df["is_invalid_charges"] = df["charges_num"].isna() | (df["charges_num"] <= 0) | (df["charges_num"] > 10000)
    df["is_invalid_tenure"] = df["tenure_num"].isna() | (df["tenure_num"] < 0) | (df["tenure_num"] > 240)
    df["is_invalid_signup_date"] = df["signup_date_clean"].isna()

    # Sort newest first so drop_duplicates(subset=["subscriber_id"]) keeps the latest snapshot.
    df = df.sort_values(
        by=["subscriber_id", "last_updated_dt", "charges_num"],
        ascending=[True, False, False],
        na_position="last",
    )
    before_dedup_id = len(df)
    df = df.drop_duplicates(subset=["subscriber_id"], keep="first").copy()
    key_dups_removed = before_dedup_id - len(df)

    # Recompute consistent total_billed_inr where tenure and charges are valid.
    valid_mask = (~df["is_invalid_tenure"]) & (~df["is_invalid_charges"])
    billed_mismatch_count = int(
        (valid_mask & df["billed_num"].notna() & ((df["billed_num"] - df["tenure_num"] * df["charges_num"]).abs() > 1.0)).sum()
    )

    df["tenure_months"] = df["tenure_num"].where(~df["is_invalid_tenure"], pd.NA)
    df["monthly_charges_inr"] = df["charges_num"].where(~df["is_invalid_charges"], pd.NA)
    df["support_calls_30d"] = df["calls_num"].where(df["calls_num"].notna() & (df["calls_num"] >= 0), pd.NA)
    df["signup_date"] = df["signup_date_clean"].fillna("")
    df["total_billed_inr"] = (df["tenure_num"] * df["charges_num"]).where(valid_mask, df["billed_num"])

    keep_cols = expected_cols + [
        "is_orphan_plan",
        "is_invalid_charges",
        "is_invalid_tenure",
        "is_invalid_signup_date",
    ]
    clean_df = df[keep_cols].copy()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    clean_df.to_csv(out_path, index=False)

    audit = {
        "raw_rows": raw_rows,
        "exact_duplicates_removed": exact_dups_removed,
        "key_duplicates_removed": key_dups_removed,
        "clean_subscribers_rows": len(clean_df),
        "orphan_plan_rows": int(clean_df["is_orphan_plan"].sum()),
        "invalid_charges_rows": int(clean_df["is_invalid_charges"].sum()),
        "invalid_tenure_rows": int(clean_df["is_invalid_tenure"].sum()),
        "invalid_signup_date_rows": int(clean_df["is_invalid_signup_date"].sum()),
        "billed_mismatch_rows": billed_mismatch_count,
    }

    os.makedirs(os.path.dirname(audit_path) or ".", exist_ok=True)
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    return clean_df, audit


def clean_tickets(
    ingested_path: str = "data/ingested_tickets.json",
    out_path: str = "outputs/clean_tickets.csv",
) -> pd.DataFrame:
    with open(ingested_path, encoding="utf-8") as f:
        rows = json.load(f)
    validate_ticket_rows(rows)

    df = pd.DataFrame(rows).drop_duplicates(subset=["ticket_id"]).copy()
    df["text_clean"] = df["text"].map(lambda x: re.sub(r"\s+", " ", str(x or "").strip()))
    df["resolution_hours"] = pd.to_numeric(df["resolution_hours"], errors="coerce")
    df = df.sort_values("ticket_id").reset_index(drop=True)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def main() -> None:
    subs_df, audit = clean_subscribers()
    tickets_df = clean_tickets()
    print("Clean subscribers:", subs_df.shape)
    print("Clean tickets:", tickets_df.shape)
    print("Audit:", audit)


if __name__ == "__main__":
    main()
