"""Part E4: Airtel Care operator console (Streamlit)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

from contract import build_prompt, check, clean_for_prompt, parse
from guards import RateLimiter, guard
from mock_llm import mock_extract
from rag import FALLBACK, build_chunks, load_articles, rank_chunks

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
DATA = ROOT / "data"

st.set_page_config(page_title="Airtel Care Operator Console", layout="wide")
st.title("Airtel Care Operator Console")


@st.cache_resource
def get_rag_index() -> tuple[list, dict]:
    articles = load_articles(str(DATA / "kb_articles.csv"))
    choice_path = OUTPUTS / "rag_choice.json"
    if choice_path.exists():
        choice = json.loads(choice_path.read_text(encoding="utf-8"))
    else:
        choice = {"strategy": "article", "k": 3, "threshold": 0.30}
    chunks = build_chunks(articles, str(choice.get("strategy", "article")))
    return chunks, choice


def _read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _read_json_safe(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


tab_ask, tab_queue, tab_extract, tab_status = st.tabs(
    ["Ask Help Centre", "Priority Queue", "Ticket Extraction", "System Status"]
)

with tab_ask:
    st.subheader("Grounded Help-Centre Q&A")
    question = st.text_input("Customer question", value="How do I activate international roaming?")
    if st.button("Ask", key="ask_btn"):
        verdict = guard(question)
        st.caption(f"Guard decision: `{verdict}`")
        if verdict != "allow":
            st.warning(f"Request blocked by guardrail: {verdict}")
        else:
            chunks, choice = get_rag_index()
            k = int(choice.get("k", 3))
            threshold = float(choice.get("threshold", 0.30))
            top_chunks, top_sim = rank_chunks(chunks, question, k=k)
            if threshold > 0.0 and top_sim < threshold:
                st.info(FALLBACK)
            else:
                answer_text = top_chunks[0].text if top_chunks else FALLBACK
                st.write(answer_text)
                citations = pd.DataFrame(
                    [
                        {
                            "article_id": c.article_id,
                            "chunk_index": c.chunk_index,
                            "preview": c.text[:120],
                        }
                        for c in top_chunks
                    ]
                )
                st.dataframe(citations, width="stretch")

with tab_queue:
    st.subheader("Churn & Ticket Priority Queue")
    queue_df = _read_csv_safe(OUTPUTS / "priority_queue.csv")
    if queue_df.empty:
        queue_df = _read_csv_safe(OUTPUTS / "churn_scores.csv")
    if queue_df.empty:
        st.info("No queue or churn score artifact found yet. Run part_e_queue.py first.")
    else:
        bands = sorted(queue_df["risk_band"].dropna().unique().tolist()) if "risk_band" in queue_df.columns else []
        selected_bands = st.multiselect("Risk bands", options=bands, default=bands)
        filtered = queue_df[queue_df["risk_band"].isin(selected_bands)] if selected_bands else queue_df
        st.metric("Queue rows", len(filtered))
        st.dataframe(filtered.head(100), width="stretch")

with tab_extract:
    st.subheader("Validated Ticket Extraction")
    sample_text = st.text_area(
        "Ticket text",
        value="Bill charged twice for 999 plan, need refund urgently.",
        height=100,
    )
    if st.button("Extract", key="extract_btn"):
        cleaned = clean_for_prompt(sample_text)
        prompt = build_prompt(cleaned)
        raw = mock_extract(prompt, "T0001", 1)
        try:
            obj = parse(raw)
            problems = check(obj)
        except ValueError as exc:
            obj = {"error": str(exc)}
            problems = [str(exc)]
        st.json(obj)
        if problems:
            st.error("Validation issues: " + "; ".join(problems))
        else:
            st.success("Contract check passed.")

with tab_status:
    st.subheader("Pipeline & Artifact Status")
    db_path = DATA / "care.db"
    db_tables = 0
    if db_path.exists():
        con = sqlite3.connect(db_path)
        try:
            db_tables = len(
                con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            )
        finally:
            con.close()

    c1, c2, c3 = st.columns(3)
    c1.metric("SQLite tables", db_tables)
    c2.metric("Rate limiter window", f"{RateLimiter().max_calls}/{RateLimiter().window_seconds}s")
    c3.metric("OOF ROC-AUC", _read_json_safe(OUTPUTS / "churn_scores_summary.json").get("oof_roc_auc", "n/a"))

    artifacts = [
        "part_a_audit.json",
        "part_c_eval_summary.json",
        "split_and_baseline.json",
        "chosen_threshold.json",
        "churn_scores_summary.json",
        "extraction_quality.json",
        "rag_choice.json",
        "guard_results.csv",
        "rate_limit_results.csv",
    ]
    rows = [{"artifact": name, "present": (OUTPUTS / name).exists()} for name in artifacts]
    st.dataframe(pd.DataFrame(rows), width="stretch")
