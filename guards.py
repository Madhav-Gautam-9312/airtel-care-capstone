"""Part E3: Deterministic input guardrails and sliding-window rate limiter."""
from __future__ import annotations

import csv
import re
from collections import deque
from pathlib import Path

BLOCKED_KEYWORDS = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)
REPEATED_RUN_RE = re.compile(r"(.)\1{7,}")


def guard(text: str) -> str:
    raw = text if isinstance(text, str) else ""
    if not raw.strip():
        return "empty"
    if len(raw) > 300:
        return "too_long"
    lowered = raw.lower()
    if any(kw in lowered for kw in BLOCKED_KEYWORDS):
        return "blocked_keyword"
    if REPEATED_RUN_RE.search(raw):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls: int = 10, window_seconds: int = 60) -> None:
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._allowed_timestamps: deque[float] = deque()

    def allow(self, timestamp: float) -> bool:
        cutoff = timestamp - self.window_seconds
        while self._allowed_timestamps and self._allowed_timestamps[0] <= cutoff:
            self._allowed_timestamps.popleft()
        if len(self._allowed_timestamps) < self.max_calls:
            self._allowed_timestamps.append(float(timestamp))
            return True
        return False


def run_guards_eval(
    guard_tests_path: str = "data/guard_tests.csv",
    out_dir: str = "outputs",
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    guard_rows = []
    with open(guard_tests_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            expected = row["expected"].strip()
            got = guard(row["text"])
            guard_rows.append(
                {
                    "test_id": row["test_id"].strip(),
                    "expected": expected,
                    "got": got,
                    "pass": str(got == expected).lower(),
                }
            )

    with open(out / "guard_results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["test_id", "expected", "got", "pass"])
        writer.writeheader()
        writer.writerows(guard_rows)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rate_rows = [
        {"index": idx, "timestamp": ts, "allowed": str(limiter.allow(ts)).lower()}
        for idx, ts in enumerate(timestamps)
    ]

    with open(out / "rate_limit_results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "timestamp", "allowed"])
        writer.writeheader()
        writer.writerows(rate_rows)


if __name__ == "__main__":
    run_guards_eval()
