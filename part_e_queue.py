"""Part E5: Priority queue merging churn scores and extracted ticket attributes."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

BAND_WEIGHTS = {"High": 3.0, "Medium": 2.0, "Low": 1.0}
URGENCY_WEIGHTS = {"urgent": 3.0, "normal": 2.0, "low": 1.0}


def build_priority_queue(
    churn_scores_path: str = "outputs/churn_scores.csv",
    extraction_path: str = "outputs/extraction_results.csv",
    tickets_path: str = "data/clean/tickets.csv",
    out_dir: str = "outputs",
) -> pd.DataFrame:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    churn_df = pd.read_csv(churn_scores_path)
    tickets_df = pd.read_csv(tickets_path)
    ext_df = pd.read_csv(extraction_path) if Path(extraction_path).exists() else pd.DataFrame()

    merged = tickets_df.merge(churn_df, on="subscriber_id", how="left")
    if not ext_df.empty and "ticket_id" in ext_df.columns:
        merged = merged.merge(
            ext_df[["ticket_id", "status", "issue_type", "urgency"]],
            on="ticket_id",
            how="left",
        )

    merged["churn_probability"] = pd.to_numeric(merged.get("churn_probability"), errors="coerce").fillna(0.0)
    merged["risk_band"] = merged.get("risk_band", pd.Series(dtype=str)).fillna("Low")
    merged["urgency"] = merged.get("urgency", pd.Series(dtype=str)).fillna("normal")
    merged["issue_type"] = merged.get("issue_type", pd.Series(dtype=str)).fillna("other")

    merged["band_score"] = merged["risk_band"].map(BAND_WEIGHTS).fillna(1.0)
    merged["urgency_score"] = merged["urgency"].map(URGENCY_WEIGHTS).fillna(2.0)
    merged["priority_score"] = (
        0.6 * merged["churn_probability"] * merged["band_score"]
        + 0.4 * (merged["urgency_score"] / 3.0)
    ).round(4)

    queue_df = merged.sort_values(
        by=["priority_score", "churn_probability", "ticket_id"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)

    cols = [
        c
        for c in [
            "ticket_id",
            "subscriber_id",
            "category",
            "issue_type",
            "urgency",
            "churn_probability",
            "risk_band",
            "priority_score",
            "status",
        ]
        if c in queue_df.columns
    ]
    queue_out = queue_df[cols]
    queue_out.to_csv(out / "priority_queue.csv", index=False)

    band_counts = queue_out["risk_band"].value_counts().to_dict()
    urgency_counts = queue_out["urgency"].value_counts().to_dict()
    summary: dict[str, Any] = {
        "total_tickets": int(len(queue_out)),
        "high_risk_tickets": int(band_counts.get("High", 0)),
        "medium_risk_tickets": int(band_counts.get("Medium", 0)),
        "low_risk_tickets": int(band_counts.get("Low", 0)),
        "urgent_tickets": int(urgency_counts.get("urgent", 0)),
        "top_priority_score": float(queue_out["priority_score"].iloc[0]) if len(queue_out) else 0.0,
        "mean_priority_score": round(float(queue_out["priority_score"].mean()), 4) if len(queue_out) else 0.0,
    }
    (out / "queue_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return queue_out


if __name__ == "__main__":
    df = build_priority_queue()
    print(df.head(5).to_string(index=False))
    print(Path("outputs/queue_evaluation.json").read_text(encoding="utf-8"))
