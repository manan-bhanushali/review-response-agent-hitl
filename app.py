"""Part 4: Pure Executive Streamlit UI — Customer Feedback & Response Studio."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from agent import (
    APPROVED_REPLIES_PATH,
    DEFAULT_REVIEWS_PATH,
    ReviewAnalysis,
    analyze_reviews,
    clear_approved_replies,
    load_approved_replies,
    save_approved_reply,
)
from prepare_data import clean_reviews_dataframe, load_or_generate_clean_reviews

st.set_page_config(
    page_title="Customer Feedback & Response Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    :root {
        --primary-slate: #0f172a;
        --accent-blue: #1d4ed8;
        --accent-blue-soft: #eff6ff;
        --surface: #ffffff;
        --surface-muted: #f8fafc;
        --border-subtle: #e2e8f0;
        --text-main: #0f172a;
        --text-muted: #475569;
    }

    .stApp {
        background-color: #f4f6fb;
        color: var(--text-main);
    }

    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        color: #f8fafc;
        border-right: 1px solid #1e293b;
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {
        color: #f8fafc;
    }

    .hitl-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(16, 185, 129, 0.16);
        color: #6ee7b7 !important;
        border: 1px solid rgba(16, 185, 129, 0.45);
        padding: 7px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-top: 10px;
    }

    .hitl-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #10b981;
        display: inline-block;
    }

    .hero-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: #ffffff;
        padding: 24px 28px;
        border-radius: 14px;
        margin-bottom: 20px;
        box-shadow: 0 10px 24px -12px rgba(15, 23, 42, 0.45);
    }

    .hero-header h1 {
        margin: 0 0 6px 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: #ffffff;
    }

    .hero-header p {
        margin: 0;
        color: #cbd5e1;
        font-size: 0.96rem;
    }

    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #1d4ed8;
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 4px 12px -6px rgba(15, 23, 42, 0.12);
    }

    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        font-weight: 600;
        margin-bottom: 4px;
    }

    .kpi-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }

    .theme-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 20px 22px 14px 22px;
        margin-bottom: 14px;
        box-shadow: 0 8px 20px -10px rgba(15, 23, 42, 0.14);
    }

    .pill {
        display: inline-block;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        margin-right: 6px;
    }

    .pill-positive { background: #dcfce7; color: #166534; border: 1px solid #bbf7d0; }
    .pill-mixed    { background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }
    .pill-negative { background: #fee2e2; color: #991b1b; border: 1px solid #fecaca; }

    .pill-pending  { background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; }
    .pill-approved { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
    .pill-rejected { background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; }

    .pill-mentions { background: #f8fafc; color: #0f172a; border: 1px solid #cbd5e1; }

    .summary-box {
        background: #f8fafc;
        border-left: 3px solid #1d4ed8;
        padding: 10px 14px;
        border-radius: 6px;
        color: #334155;
        font-size: 0.94rem;
        margin: 10px 0 12px 0;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _init_session_state() -> None:
    if "analysis" not in st.session_state:
        st.session_state["analysis"] = None
    if "theme_statuses" not in st.session_state:
        st.session_state["theme_statuses"] = {}
    if "analysis_run_id" not in st.session_state:
        st.session_state["analysis_run_id"] = 0
    if "last_upload_sig" not in st.session_state:
        st.session_state["last_upload_sig"] = None
    if "current_run_approved" not in st.session_state:
        st.session_state["current_run_approved"] = False


def _reset_approval_state(*, clear_analysis: bool = False) -> None:
    if clear_analysis:
        st.session_state["analysis"] = None
    st.session_state["theme_statuses"] = {}
    st.session_state["current_run_approved"] = False
    clear_approved_replies(APPROVED_REPLIES_PATH)


def _handle_approve(idx: int, theme_name: str, editor_key: str) -> None:
    final_reply = st.session_state.get(editor_key, "")
    save_approved_reply(theme_name, final_reply)
    st.session_state["theme_statuses"][idx] = "APPROVED"
    st.session_state["current_run_approved"] = True


def _handle_reject(idx: int) -> None:
    st.session_state["theme_statuses"][idx] = "REJECTED"


def _handle_clear_approved() -> None:
    clear_approved_replies(APPROVED_REPLIES_PATH)
    st.session_state["current_run_approved"] = False
    st.session_state["theme_statuses"] = {
        idx: ("PENDING_APPROVAL" if status == "APPROVED" else status)
        for idx, status in st.session_state["theme_statuses"].items()
    }


def _sentiment_pill_class(sentiment: str) -> str:
    return {
        "Positive": "pill-positive",
        "Mixed": "pill-mixed",
        "Negative": "pill-negative",
    }.get(sentiment, "pill-mixed")


def _status_pill_class(status: str) -> str:
    return {
        "PENDING_APPROVAL": "pill-pending",
        "APPROVED": "pill-approved",
        "REJECTED": "pill-rejected",
    }.get(status, "pill-pending")


def _load_input_dataframe(uploaded_file) -> pd.DataFrame:
    if uploaded_file is not None:
        filename = uploaded_file.name.lower()
        sep = "\t" if filename.endswith(".tsv") else ","
        raw_df = pd.read_csv(uploaded_file, sep=sep)
        return clean_reviews_dataframe(raw_df, max_rows=100)

    if Path(DEFAULT_REVIEWS_PATH).exists():
        return pd.read_csv(DEFAULT_REVIEWS_PATH)
    return load_or_generate_clean_reviews()


_init_session_state()

# Minimal Sidebar
with st.sidebar:
    st.markdown("## Customer Feedback & Response Studio")
    st.markdown(
        "Clusters 100 customer reviews into actionable themes and drafts replies for human sign-off."
    )
    st.markdown(
        '<div class="hitl-badge"><span class="hitl-dot"></span>Human-in-the-Loop Gate Active</div>',
        unsafe_allow_html=True,
    )

# Main Workspace Header
st.markdown(
    """
    <div class="hero-header">
        <h1>Customer Feedback &amp; Response Studio</h1>
        <p>Convert raw customer feedback into structured themes and review every public response before sign-off.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Optional: Upload CSV or TSV reviews",
    type=["csv", "tsv"],
    help="PII columns are automatically stripped and the first 100 reviews are normalized.",
)

current_upload_sig = (
    (uploaded_file.name, uploaded_file.size) if uploaded_file is not None else None
)
if current_upload_sig != st.session_state["last_upload_sig"]:
    st.session_state["last_upload_sig"] = current_upload_sig
    _reset_approval_state(clear_analysis=True)

button_label = (
    "Analyze Uploaded Reviews"
    if uploaded_file is not None
    else "Analyze Sample Dataset (100 Restaurant Reviews)"
)
analyze_clicked = st.button(
    button_label,
    type="primary",
    use_container_width=True,
)
if uploaded_file is None:
    st.caption("Using preloaded 100-review dataset (or upload your own CSV/TSV above)")

if analyze_clicked:
    _reset_approval_state(clear_analysis=True)
    try:
        input_df = _load_input_dataframe(uploaded_file)
        progress_bar = st.progress(0.0, text="Preparing batch analysis...")

        def _on_progress(step: int, total: int, message: str) -> None:
            progress_bar.progress(min(step / max(total, 1), 1.0), text=message)

        analysis = analyze_reviews(reviews_df=input_df, progress_callback=_on_progress)
        progress_bar.empty()

        st.session_state["analysis"] = analysis.model_dump()
        st.session_state["analysis_run_id"] += 1
        st.session_state["theme_statuses"] = {
            idx: "PENDING_APPROVAL" for idx in range(len(analysis.themes))
        }
        st.rerun()
    except Exception as exc:
        st.error(f"Analysis could not be completed: {exc}")

analysis_data = st.session_state.get("analysis")
approved_records = load_approved_replies(APPROVED_REPLIES_PATH)

if analysis_data is not None:
    analysis = ReviewAnalysis.model_validate(analysis_data)
    statuses: dict[int, str] = st.session_state.get("theme_statuses", {})
    pending_count = sum(1 for i in range(len(analysis.themes)) if statuses.get(i, "PENDING_APPROVAL") == "PENDING_APPROVAL")

    # Top Summary KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Reviews Analyzed</div><div class="kpi-value">{analysis.total_reviews}</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Recurring Themes</div><div class="kpi-value">{len(analysis.themes)}</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Pending Approval</div><div class="kpi-value">{pending_count}</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Saved Approved Replies</div><div class="kpi-value">{len(approved_records)}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Prioritized Themes & Draft Responses")
    run_id = st.session_state["analysis_run_id"]

    for idx, theme in enumerate(analysis.themes):
        current_status = statuses.get(idx, "PENDING_APPROVAL")
        sentiment_cls = _sentiment_pill_class(theme.sentiment)
        status_cls = _status_pill_class(current_status)

        with st.container():
            st.markdown(
                f"""
                <div class="theme-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                        <h4 style="margin:0; color:#0f172a;">{idx + 1}. {theme.theme_name}</h4>
                        <div>
                            <span class="pill pill-mentions">{theme.mention_count} Mentions</span>
                            <span class="pill {sentiment_cls}">{theme.sentiment}</span>
                            <span class="pill {status_cls}">{current_status}</span>
                        </div>
                    </div>
                    <div class="summary-box">{theme.key_feedback_summary}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            editor_key = f"reply_editor_{run_id}_{idx}"
            st.text_area(
                f"Draft Reply — {theme.theme_name}",
                value=theme.draft_reply,
                height=105,
                key=editor_key,
                disabled=(current_status != "PENDING_APPROVAL"),
            )

            btn_col1, btn_col2, _ = st.columns([1.1, 0.9, 4.0])
            with btn_col1:
                st.button(
                    "Approve & Save",
                    key=f"approve_btn_{run_id}_{idx}",
                    type="primary",
                    disabled=(current_status != "PENDING_APPROVAL"),
                    use_container_width=True,
                    on_click=_handle_approve,
                    args=(idx, theme.theme_name, editor_key),
                )
            with btn_col2:
                st.button(
                    "Reject",
                    key=f"reject_btn_{run_id}_{idx}",
                    disabled=(current_status != "PENDING_APPROVAL"),
                    use_container_width=True,
                    on_click=_handle_reject,
                    args=(idx,),
                )

# Approved Replies Ready for Export Panel (hidden until >= 1 reply is approved in current run)
if st.session_state.get("current_run_approved") and approved_records:
    st.divider()
    exp_left, exp_dl, exp_clr = st.columns([2.6, 1.1, 0.8], vertical_alignment="center")
    with exp_left:
        st.markdown("### Approved Replies Ready for Export")
        st.caption(
            "Only responses explicitly signed off by a human reviewer are persisted to approved_replies.json."
        )
    with exp_dl:
        export_payload = json.dumps(approved_records, indent=2, ensure_ascii=False)
        st.download_button(
            label="Download approved_replies.json",
            data=export_payload,
            file_name="approved_replies.json",
            mime="application/json",
            use_container_width=True,
        )
    with exp_clr:
        st.button(
            "Clear Approved",
            key="clear_approved_btn",
            type="secondary",
            use_container_width=True,
            on_click=_handle_clear_approved,
        )

    for item in reversed(approved_records):
        with st.expander(f"{item['theme_name']} — {item['status']} ({item['timestamp']})", expanded=False):
            st.write(item["final_reply"])
