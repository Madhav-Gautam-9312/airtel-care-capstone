"""Part E1: Validated ticket extraction with retry feedback and metrics."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_MAP = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id: str, text: str, max_attempts: int) -> dict[str, Any]:
    feedback = ""
    attempts_used = 0
    total_prompt_chars = 0
    last_reason = ""
    parsed_obj: dict[str, Any] | None = None

    for attempt in range(1, max_attempts + 1):
        attempts_used = attempt
        prompt = build_prompt(text, feedback=feedback)
        total_prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            obj = parse(raw)
        except ValueError as exc:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: {exc}"
            continue

        problems = check(obj)
        if problems:
            last_reason = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems)
            continue

        parsed_obj = obj
        break

    if parsed_obj is not None:
        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempts_used,
            "failure_reason": "",
            "issue_type": parsed_obj["issue_type"],
            "urgency": parsed_obj["urgency"],
            "prompt_chars": total_prompt_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": attempts_used,
        "failure_reason": last_reason or "parse",
        "issue_type": "",
        "urgency": "",
        "prompt_chars": total_prompt_chars,
    }


def run_extraction_eval(
    tickets_path: str = "data/clean/tickets.csv",
    out_dir: str = "outputs",
    sample_size: int = 300,
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(tickets_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: r["ticket_id"])
    sample = rows[:sample_size]

    chars_before = sum(len(r["text"]) for r in sample)
    cleaned_texts = [clean_for_prompt(r["text"]) for r in sample]
    chars_after = sum(len(t) for t in cleaned_texts)
    reduction_pct = round((chars_before - chars_after) / chars_before * 100.0, 2) if chars_before else 0.0

    (out / "prompt_cleaning.json").write_text(
        json.dumps(
            {
                "chars_before": chars_before,
                "chars_after": chars_after,
                "reduction_pct": reduction_pct,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    tradeoff_rows: list[dict[str, Any]] = []
    results_for_2: list[dict[str, Any]] = []

    for max_attempts in (1, 2, 3):
        records = [
            extract(r["ticket_id"], txt, max_attempts=max_attempts)
            for r, txt in zip(sample, cleaned_texts)
        ]
        accepted = sum(1 for rec in records if rec["status"] == "accepted")
        rejected = len(records) - accepted
        total_calls = sum(rec["attempts"] for rec in records)
        total_chars = sum(rec["prompt_chars"] for rec in records)
        tradeoff_rows.append(
            {
                "max_attempts": max_attempts,
                "accepted": accepted,
                "rejected": rejected,
                "mean_attempts": f"{total_calls / len(records):.4f}",
                "prompt_chars": total_chars,
            }
        )
        if max_attempts == 2:
            results_for_2 = records

    with open(out / "extraction_tradeoff.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"],
        )
        writer.writeheader()
        writer.writerows(tradeoff_rows)

    with open(out / "extraction_results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"],
        )
        writer.writeheader()
        for rec in results_for_2:
            writer.writerow({k: rec[k] for k in writer.fieldnames})

    cat_by_id = {r["ticket_id"]: r.get("category", "") for r in sample}
    accepted_recs = [rec for rec in results_for_2 if rec["status"] == "accepted"]
    matches = sum(
        1
        for rec in accepted_recs
        if rec["issue_type"] == CATEGORY_MAP.get(cat_by_id.get(rec["ticket_id"], ""), "other")
    )
    agreement = round(matches / len(accepted_recs), 4) if accepted_recs else 0.0
    (out / "extraction_quality.json").write_text(
        json.dumps({"accepted": len(accepted_recs), "issue_type_agreement": agreement}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    run_extraction_eval()
