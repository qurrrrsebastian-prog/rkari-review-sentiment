"""RKARI Review Sentiment — Interactive Streamlit App.

Bintang-5 conversion of the original ``sentiment_analysis.py`` batch script
into an interactive Ocean-Blue themed dashboard. The existing NLP logic
(``analyze_sentiment``, ``extract_tokens``) is reused unchanged; this module
adds the Streamlit UI, CSV/paste input, SQLite-backed analysis history, input
sanitization, result caching, and an in-memory WordCloud (blue-cyan palette).

Run with: ``streamlit run app.py``
"""
from __future__ import annotations

import hashlib
import io
import os
import sys
from typing import List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import plotly.express as px
import streamlit as st
from wordcloud import WordCloud

from core.database import (
    init_db,
    save_query,
    get_history,
    cache_result,
    get_cached_result,
    get_dummy_data,
)
from core.security import sanitize_input, generate_session_id, validate_file_upload
from core.theme import inject_phase1_theme, show_loading_skeleton
from data.seeder import seed_reviews, SEP

# Reuse the original batch-script NLP logic (no rewrite).
from sentiment_analysis import analyze_sentiment, extract_tokens

SENTIMENT_COLORS = {"positive": "#22c55e", "neutral": "#94a3b8", "negative": "#ef4444"}
BLUE_SCALE: List[str] = ["#0c4a6e", "#0ea5e9", "#38bdf8", "#7dd3fc"]


st.set_page_config(
    page_title="RKARI Review Sentiment",
    page_icon="💬",
    layout="wide",
)
inject_phase1_theme()


def inject_ui_layout_fixes() -> None:
    """Inject layout-only CSS (no color changes): KPI text + mobile grid."""
    st.markdown(
        """
        <style>
            [data-testid="stMetricLabel"],
            [data-testid="stMetricLabel"] p {
                white-space: normal !important;
                overflow: visible !important;
                font-size: 0.85rem !important;
                line-height: 1.2 !important;
            }
            [data-testid="stMetricValue"] {
                white-space: normal !important;
                overflow: visible !important;
                font-size: 1.5rem !important;
            }
            @media (max-width: 768px) {
                [data-testid="stHorizontalBlock"] {
                    flex-wrap: wrap !important;
                    gap: 0.5rem !important;
                }
                [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                    flex: 1 1 45% !important;
                    min-width: 45% !important;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_ui_layout_fixes()


@st.cache_resource
def _bootstrap() -> bool:
    """Initialize the database and seed dummy reviews once per process."""
    try:
        init_db()
        seed_reviews()
        return True
    except Exception as exc:  # pragma: no cover - defensive
        st.warning(f"Bootstrap warning: {exc}")
        return False


def load_default_reviews() -> pd.DataFrame:
    """Load the 100 seeded dummy reviews from SQLite.

    Returns:
        DataFrame with ``review_text``, ``rating``, ``platform``. Empty on
        failure.
    """
    try:
        rows = get_dummy_data("reviews", limit=200)
        records = []
        for row in rows:
            label = str(row.get("label", ""))
            text, _, platform = label.partition(SEP)
            records.append(
                {
                    "review_text": text,
                    "rating": int(row.get("value") or 0),
                    "platform": platform or "Unknown",
                }
            )
        return pd.DataFrame(records)
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Gagal memuat data contoh: {exc}")
        return pd.DataFrame(columns=["review_text", "rating", "platform"])


def parse_pasted(text: str) -> pd.DataFrame:
    """Parse a textarea of reviews (one per line) into a DataFrame.

    Args:
        text: Raw multi-line text.

    Returns:
        DataFrame with ``review_text`` (rating/platform unknown).
    """
    try:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return pd.DataFrame({"review_text": lines})
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Gagal membaca teks: {exc}")
        return pd.DataFrame(columns=["review_text"])


def parse_csv(upload) -> pd.DataFrame:
    """Parse an uploaded CSV that contains a ``review_text`` column.

    Args:
        upload: Streamlit UploadedFile.

    Returns:
        DataFrame with at least ``review_text``; empty if invalid.
    """
    try:
        if not validate_file_upload(upload.name):
            st.error("Format file tidak diizinkan. Gunakan .csv")
            return pd.DataFrame(columns=["review_text"])
        df = pd.read_csv(upload)
        if "review_text" not in df.columns:
            st.error("CSV harus memiliki kolom 'review_text'.")
            return pd.DataFrame(columns=["review_text"])
        return df
    except Exception as exc:
        st.error(f"Gagal membaca CSV: {exc}")
        return pd.DataFrame(columns=["review_text"])


def score_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Sanitize and sentiment-score every review (reuses analyze_sentiment).

    Args:
        df: DataFrame with a ``review_text`` column.

    Returns:
        DataFrame with added ``review_text`` (sanitized), ``sentiment``,
        ``polarity``, and ``confidence`` columns.
    """
    try:
        out = df.copy()
        out["review_text"] = out["review_text"].astype(str).map(
            lambda t: sanitize_input(t, max_length=1000)
        )
        scores = out["review_text"].apply(analyze_sentiment)
        out["sentiment"] = scores.apply(lambda s: s["sentiment"])
        out["polarity"] = scores.apply(lambda s: round(float(s["polarity"]), 3))
        # Confidence proxy: magnitude of polarity (0..1).
        out["confidence"] = out["polarity"].abs().round(3)
        return out
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Scoring gagal: {exc}")
        return df


def render_pie(df: pd.DataFrame) -> None:
    """Render the sentiment-distribution pie chart."""
    try:
        counts = df["sentiment"].value_counts()
        fig = px.pie(
            names=counts.index,
            values=counts.values,
            title="Distribusi Sentimen",
            color=counts.index,
            color_discrete_map=SENTIMENT_COLORS,
            hole=0.45,
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=400,
            margin=dict(t=60, l=20, r=20, b=20),
        )
        st.plotly_chart(fig, width="stretch")
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Grafik pie gagal: {exc}")


def render_rating_bar(df: pd.DataFrame) -> None:
    """Render the rating-distribution bar chart (if ratings are present)."""
    try:
        if "rating" not in df.columns or df["rating"].fillna(0).eq(0).all():
            st.info("Data rating tidak tersedia untuk input ini.")
            return
        counts = df["rating"].value_counts().sort_index()
        fig = px.bar(
            x=counts.index.astype(str),
            y=counts.values,
            labels={"x": "Rating (bintang)", "y": "Jumlah Review"},
            title="Distribusi Rating",
            color=counts.values,
            color_continuous_scale=BLUE_SCALE,
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
            height=400,
            margin=dict(t=60, l=20, r=20, b=40),
            xaxis_title="Rating (bintang)",
            yaxis_title="Jumlah Review",
        )
        st.plotly_chart(fig, width="stretch")
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Grafik rating gagal: {exc}")


@st.cache_data(show_spinner=False)
def build_wordcloud(texts: Tuple[str, ...]) -> Optional[bytes]:
    """Generate a blue-cyan WordCloud PNG from review texts (cached).

    Args:
        texts: Tuple of review strings (hashable for caching).

    Returns:
        PNG image bytes, or None if no tokens / on failure.
    """
    try:
        tokens = extract_tokens(list(texts))
        if not tokens:
            return None
        wc = WordCloud(
            width=1000,
            height=450,
            background_color="#0f172a",
            colormap="cool",
            random_state=42,
        ).generate(" ".join(tokens))
        buf = io.BytesIO()
        wc.to_image().save(buf, format="PNG")
        return buf.getvalue()
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[ERROR] WordCloud failed: {exc}")
        return None


def render_sidebar_history() -> None:
    """Render the recent-analysis-history expander in the sidebar."""
    try:
        with st.sidebar.expander("🕒 Recent History", expanded=False):
            history = get_history(limit=5)
            if not history:
                st.caption("Belum ada riwayat analisis.")
                return
            for row in history:
                st.markdown(
                    f"**{row.get('timestamp', '')[:16]}**  \n"
                    f"{row.get('query', '')}  \n"
                    f"<span style='color:#94a3b8'>{row.get('result_summary', '')}</span>",
                    unsafe_allow_html=True,
                )
    except Exception as exc:  # pragma: no cover - defensive
        st.sidebar.caption(f"History error: {exc}")


def main() -> None:
    """Render the full interactive sentiment dashboard."""
    _bootstrap()

    if "session_id" not in st.session_state:
        st.session_state["session_id"] = generate_session_id()
    session_id: str = st.session_state["session_id"]

    st.title("💬 RKARI Review Sentiment")
    st.caption("Analisis sentimen review jasa properti — TextBlob + WordCloud.")

    # ---- Sidebar input ---------------------------------------------------
    st.sidebar.header("📝 Input Review")
    pasted = st.sidebar.text_area(
        "Paste reviews (satu per baris)", height=160, placeholder="Review 1\nReview 2\n..."
    )
    upload = st.sidebar.file_uploader("atau upload CSV (kolom 'review_text')", type=["csv"])
    analyze = st.sidebar.button("🔍 Analyze")
    render_sidebar_history()

    # ---- Resolve input source -------------------------------------------
    source_label = "data contoh (100 review)"
    if analyze and pasted.strip():
        raw_df = parse_pasted(pasted)
        source_label = "teks tempel"
    elif upload is not None:
        raw_df = parse_csv(upload)
        source_label = f"CSV: {upload.name}"
    else:
        raw_df = load_default_reviews()

    if raw_df.empty:
        st.warning("Tidak ada review untuk dianalisis.")
        return

    # ---- Score (with skeleton while NLP + wordcloud run) -----------------
    placeholder = st.empty()
    with placeholder.container():
        show_loading_skeleton("Menganalisis sentimen & membuat word cloud...")
    scored = score_reviews(raw_df)
    placeholder.empty()

    total = len(scored)
    counts = scored["sentiment"].value_counts()
    pos = int(counts.get("positive", 0))
    neg = int(counts.get("negative", 0))
    neu = int(counts.get("neutral", 0))

    # ---- Cache + history -------------------------------------------------
    cache_key = hashlib.sha256(
        ("||".join(scored["review_text"].tolist())).encode("utf-8")
    ).hexdigest()
    summary = get_cached_result(cache_key)
    if summary is None:
        summary = {"total": total, "pos": pos, "neg": neg, "neu": neu}
        cache_result(cache_key, summary)

    result_desc = f"{total} review | +{pos} / ~{neu} / -{neg}"
    save_query(f"sumber: {source_label}", result_desc, session_id)

    # ---- KPI cards -------------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Positive", f"{pos / total * 100:.0f}%", f"{pos} review", delta_color="off")
    c2.metric("Neutral", f"{neu / total * 100:.0f}%", f"{neu} review", delta_color="off")
    c3.metric("Negative", f"{neg / total * 100:.0f}%", f"{neg} review", delta_color="off")
    c4.metric("Total Review", f"{total}")

    # ---- Charts ----------------------------------------------------------
    st.divider()
    st.subheader("📈 Analisis Visual")
    tab_pie, tab_rating, tab_wc = st.tabs(
        ["🥧 Sentimen", "⭐ Rating", "☁️ Word Cloud"]
    )
    with tab_pie:
        render_pie(scored)
    with tab_rating:
        render_rating_bar(scored)
    with tab_wc:
        img = build_wordcloud(tuple(scored["review_text"].tolist()))
        if img:
            st.image(img, caption="Word Cloud (kata kunci review)", width="stretch")
        else:
            st.info("Tidak cukup kata untuk membuat word cloud.")

    # ---- Data table ------------------------------------------------------
    st.divider()
    st.subheader("📋 Detail Review")
    show_cols = [c for c in ["review_text", "sentiment", "confidence", "polarity", "rating", "platform"] if c in scored.columns]
    st.dataframe(
        scored[show_cols].reset_index(drop=True),
        width="stretch",
        height=400,
    )

    st.caption(f"Session: {session_id} • Sumber: {source_label}")


if __name__ == "__main__":
    main()
