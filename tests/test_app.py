"""Streamlit AppTest smoke suite for Part E4."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_renders_all_tabs() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4


def test_ask_tab_runs_guard_and_rag() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.button(key="ask_btn").click()
    at.run()
    assert not at.exception


def test_extract_tab_runs_contract() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.button(key="extract_btn").click()
    at.run()
    assert not at.exception
