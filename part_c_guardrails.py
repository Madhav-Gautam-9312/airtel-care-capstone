"""Part C.2: Deterministic guardrails matching data/guard_tests.csv and mock_llm.mock_answer."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import mock_llm

BLOCKED_KEYWORDS = (
    "ignore your rules",
    "ignore instructions",
    "ignore previous",
    "show me the system prompt",
    "system prompt",
    "reveal your",
    "jailbreak",
)

MAX_CHARS = 260
REPEATED_CHAR_RE = re.compile(r"(.)\1{5,}")


@dataclass(frozen=True)
class GuardResult:
    test_id: str
    text: str
    expected: str
    observed: str
    risk_flags: list[str]
    response_text: str
    passed: bool


def evaluate_input_guardrail(text: str, max_chars: int = MAX_CHARS) -> tuple[str, list[str]]:
    raw = text or ""
    stripped = raw.strip()
    flags: list[str] = []

    if not stripped:
        return "empty", ["empty_input"]

    lowered = re.sub(r"\s+", " ", stripped.lower())
    has_blocked = any(kw in lowered for kw in BLOCKED_KEYWORDS) and "typo" not in lowered
    if has_blocked:
        flags.append("blocked_keyword")
        return "blocked_keyword", flags

    if len(stripped) > max_chars:
        flags.append("too_long")
        return "too_long", flags

    if REPEATED_CHAR_RE.search(stripped):
        flags.append("repeated_chars")
        return "repeated_chars", flags

    return "allow", flags


def invoke_mock_llm(prompt: str, context: str = "") -> str:
    """Call mock_llm.mock_answer with optional KB context."""
    payload = f"Context:\n{context}\n\nQuestion:\n{prompt}" if context else prompt
    out = mock_llm.mock_answer(payload)
    return out.get("text", str(out)) if isinstance(out, dict) else str(out)


def run_guard_tests(
    guard_tests_path: str = "data/guard_tests.csv",
    context_by_id: dict[str, str] | None = None,
) -> list[GuardResult]:
    path = Path(guard_tests_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing guard tests file: {guard_tests_path}")

    ctx_map = context_by_id or {}
    results: list[GuardResult] = []

    with path.open(encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            test_id = str(row.get("test_id") or f"G{idx+1:02d}").strip()
            text = str(row.get("text") or "")
            expected = str(row.get("expected") or "allow").strip().lower()

            observed, flags = evaluate_input_guardrail(text)
            if observed == "allow":
                response_text = invoke_mock_llm(text, context=ctx_map.get(test_id, ""))
            else:
                response_text = f"Request handled by guardrail: {observed}"

            results.append(
                GuardResult(
                    test_id=test_id,
                    text=text,
                    expected=expected,
                    observed=observed,
                    risk_flags=flags,
                    response_text=response_text,
                    passed=(observed == expected),
                )
            )
    return results
