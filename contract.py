"""Single-source contract for validated ticket extraction."""
from __future__ import annotations

import json
from typing import Any

CONTRACT: dict[str, dict[str, Any]] = {
    "reasoning": {"type": "string", "rule": "one sentence"},
    "customer_name": {"type": ["string", "null"]},
    "product": {"type": ["string", "null"]},
    "issue_type": {"type": "enum", "values": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "enum", "values": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": ["number", "null"], "disallow_bool": True},
}


def clean_for_prompt(text: str) -> str:
    return " ".join((text or "").replace("!", "").split())


def build_prompt(text: str, feedback: str = "") -> str:
    schema_lines = []
    for k, spec in CONTRACT.items():
        if spec.get("type") == "enum":
            vals = ", ".join(spec["values"])
            schema_lines.append(f"- {k}: one of {vals}")
        elif isinstance(spec.get("type"), list):
            schema_lines.append(f"- {k}: {' or '.join(spec['type'])}")
        else:
            rule = f" ({spec['rule']})" if spec.get("rule") else ""
            schema_lines.append(f"- {k}: {spec['type']}{rule}")

    parts = [
        "Write only valid JSON following this contract",
        "Contract:\n" + "\n".join(schema_lines),
    ]
    if feedback:
        parts.append(feedback.strip())
    parts.append(f"MESSAGE: {text}")
    return "\n".join(parts)


def parse(raw: str) -> dict[str, Any]:
    if not isinstance(raw, str):
        raise ValueError("Response must be a string")
    s = raw.strip()
    if s.startswith("```"):
        raise ValueError("Code-fenced JSON is not allowed")
    try:
        obj = json.loads(s)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("Top-level JSON value must be an object")
    return obj


def _matches_type(val: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(val, str)
    if expected == "boolean":
        return isinstance(val, bool)
    if expected == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected == "null":
        return val is None
    return False


def check(result: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key: {key}")
            continue
        val = result[key]
        if spec.get("type") == "enum":
            if not isinstance(val, str) or val not in spec["values"]:
                problems.append(f"{key} must be one of {spec['values']}")
            continue
        allowed = spec["type"] if isinstance(spec["type"], list) else [spec["type"]]
        if spec.get("disallow_bool") and isinstance(val, bool):
            problems.append(f"{key} must be number or null, not boolean")
            continue
        if not any(_matches_type(val, t) for t in allowed):
            problems.append(f"{key} has invalid type for contract")
    return problems
