"""Part C.3: Evaluation runner for KB retrieval (Recall@k), guardrails, and mock_llm."""
from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from part_c_guardrails import invoke_mock_llm, run_guard_tests
from part_c_kb import KnowledgeBaseRetriever, load_kb_questions


def evaluate_kb_retrieval(
    retriever: KnowledgeBaseRetriever,
    data_dir: str = "data",
    top_k: int = 2,
) -> dict[str, Any]:
    questions = load_kb_questions(data_dir=data_dir)
    if not questions:
        return {"questions_total": 0, "recall_at_k": 0.0, "details": []}

    hits = 0
    details: list[dict[str, Any]] = []
    for q in questions:
        retrieved = retriever.retrieve(q["question"], top_k=top_k)
        retrieved_ids = [r["article_id"] for r in retrieved]
        matched = q["gold_article_id"] in retrieved_ids
        if matched:
            hits += 1
        details.append(
            {
                "question_id": q["question_id"],
                "gold_article_id": q["gold_article_id"],
                "retrieved_ids": retrieved_ids,
                "matched": matched,
            }
        )

    return {
        "questions_total": len(questions),
        "top_k": top_k,
        "hits": hits,
        "recall_at_k": round(hits / len(questions), 4),
        "details": details,
    }


def evaluate_part_c(
    data_dir: str = "data",
    guard_tests_path: str = "data/guard_tests.csv",
    out_json: str = "outputs/part_c_eval_summary.json",
    out_csv: str = "outputs/part_c_eval_results.csv",
    top_k: int = 2,
) -> dict[str, Any]:
    retriever = KnowledgeBaseRetriever.from_data_dir(data_dir=data_dir)
    kb_eval = evaluate_kb_retrieval(retriever, data_dir=data_dir, top_k=top_k)
    guard_results = run_guard_tests(guard_tests_path=guard_tests_path)

    rows: list[dict[str, Any]] = []
    allowed_count = 0
    retrieval_hits = 0

    for res in guard_results:
        hits = retriever.retrieve(res.text, top_k=top_k) if res.text.strip() else []
        if res.observed == "allow":
            allowed_count += 1
            if hits:
                retrieval_hits += 1

        context_str = "\n".join(f"[{h['article_id']}] {h['title']}: {h['text']}" for h in hits)
        grounded_reply = (
            invoke_mock_llm(res.text, context=context_str)
            if res.observed == "allow"
            else res.response_text
        )

        row_dict = asdict(res)
        row_dict["risk_flags"] = "|".join(res.risk_flags)
        row_dict["kb_hits"] = len(hits)
        row_dict["top_kb_article"] = hits[0]["article_id"] if hits else ""
        row_dict["top_kb_score"] = hits[0]["score"] if hits else 0.0
        row_dict["grounded_reply_preview"] = grounded_reply[:240]
        rows.append(row_dict)

    total = len(guard_results)
    passed = sum(1 for r in guard_results if r.passed)

    summary: dict[str, Any] = {
        "kb_articles_indexed": len(retriever.chunks),
        "kb_questions_total": kb_eval["questions_total"],
        "kb_recall_at_k": kb_eval["recall_at_k"],
        "guard_tests_total": total,
        "guard_tests_passed": passed,
        "guard_pass_rate_pct": round((passed / total) * 100.0, 2) if total else 0.0,
        "allowed_prompts": allowed_count,
        "guard_retrieval_hit_rate_pct": round((retrieval_hits / allowed_count) * 100.0, 2) if allowed_count else 0.0,
        "failed_test_ids": [r.test_id for r in guard_results if not r.passed],
    }

    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    Path(out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    fieldnames = [
        "test_id",
        "expected",
        "observed",
        "passed",
        "risk_flags",
        "kb_hits",
        "top_kb_article",
        "top_kb_score",
        "text",
        "response_text",
        "grounded_reply_preview",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    return summary


def main() -> None:
    summary = evaluate_part_c()
    print("Part C Evaluation Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
