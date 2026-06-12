"""Sentiment analysis pipeline for RKARI rope access service reviews.

Loads customer reviews from ``data/reviews.csv``, scores each review with
TextBlob (polarity + subjectivity), assigns a sentiment label, and produces
three visual artifacts: positive/negative word clouds and a sentiment pie
chart. Finishes with a printed summary report.

Run with: ``python sentiment_analysis.py``
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections import Counter
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from textblob import TextBlob
from wordcloud import WordCloud

BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
DATA_PATH: str = os.path.join(BASE_DIR, "data", "reviews.csv")
GENERATOR_PATH: str = os.path.join(BASE_DIR, "data", "generator.py")

# Indonesian + English stopwords for keyword extraction and word clouds.
STOPWORDS: set = {
    "yang", "dan", "di", "ke", "dari", "nya", "kami", "ada", "dengan", "untuk",
    "tidak", "sudah", "lagi", "banget", "juga", "tapi", "dua", "tiga", "the",
    "and", "it", "is", "tim", "sangat", "lebih", "pakai", "sesuai", "dilakukan",
    "selesai", "datang", "masih", "sebelum", "sampai", "setiap", "lewat", "hari",
}


def analyze_sentiment(text: str) -> Dict[str, object]:
    """Score a review's sentiment with TextBlob.

    Polarity drives the label (>0.05 positive, <-0.05 negative, else
    neutral). Mixed-language Indonesian reviews commonly contain English
    loanwords ("recommended", "disappointing"), which is what TextBlob's
    lexicon picks up on.

    Args:
        text: Raw review text.

    Returns:
        Dict with ``polarity`` (-1..1), ``subjectivity`` (0..1), and
        ``sentiment`` label. Returns a neutral result on failure.
    """
    try:
        blob = TextBlob(str(text))
        polarity = float(blob.sentiment.polarity)
        subjectivity = float(blob.sentiment.subjectivity)
        if polarity > 0.05:
            label = "positive"
        elif polarity < -0.05:
            label = "negative"
        else:
            label = "neutral"
        return {"polarity": polarity, "subjectivity": subjectivity, "sentiment": label}
    except Exception as exc:
        print(f"[WARN] Sentiment scoring failed for text {text!r:.60}: {exc}")
        return {"polarity": 0.0, "subjectivity": 0.0, "sentiment": "neutral"}


def load_reviews() -> pd.DataFrame:
    """Load the review dataset, generating it first if missing.

    Returns:
        Review DataFrame.

    Raises:
        SystemExit: If the dataset cannot be loaded or generated.
    """
    try:
        if not os.path.exists(DATA_PATH):
            print("[INFO] Dataset missing — running data/generator.py ...")
            subprocess.run([sys.executable, GENERATOR_PATH], check=True)
        return pd.read_csv(DATA_PATH)
    except (OSError, subprocess.CalledProcessError, pd.errors.ParserError) as exc:
        print(f"[ERROR] Could not load reviews: {exc}")
        raise SystemExit(1)


def extract_tokens(texts: List[str]) -> List[str]:
    """Tokenize review texts and drop stopwords/short tokens.

    Args:
        texts: Review strings.

    Returns:
        Lowercased content-word tokens.
    """
    try:
        tokens: List[str] = []
        for text in texts:
            words = re.findall(r"[a-zA-Z]+", str(text).lower())
            tokens.extend(w for w in words if w not in STOPWORDS and len(w) > 2)
        return tokens
    except (TypeError, re.error) as exc:
        print(f"[WARN] Tokenization failed: {exc}")
        return []


def save_wordcloud(texts: List[str], out_path: str, colormap: str) -> None:
    """Render a word cloud from review texts and save it as PNG.

    Args:
        texts: Review strings for one sentiment class.
        out_path: Destination PNG path.
        colormap: Matplotlib colormap name.
    """
    try:
        tokens = extract_tokens(texts)
        if not tokens:
            print(f"[WARN] No tokens available for {out_path}; skipping.")
            return
        wc = WordCloud(
            width=1000,
            height=500,
            background_color="white",
            colormap=colormap,
            random_state=42,
        ).generate(" ".join(tokens))
        plt.figure(figsize=(12, 6))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[OK] Saved {out_path}")
    except (OSError, ValueError) as exc:
        print(f"[ERROR] Word cloud failed for {out_path}: {exc}")


def save_sentiment_pie(df: pd.DataFrame, out_path: str) -> None:
    """Save a pie chart of the sentiment label distribution.

    Args:
        df: Reviews with a ``sentiment_label`` column.
        out_path: Destination PNG path.
    """
    try:
        counts = df["sentiment_label"].value_counts()
        colors = {"positive": "#2ecc71", "neutral": "#95a5a6", "negative": "#e74c3c"}
        plt.figure(figsize=(8, 8))
        plt.pie(
            counts.values,
            labels=[f"{lbl} ({cnt})" for lbl, cnt in counts.items()],
            autopct="%1.1f%%",
            colors=[colors.get(lbl, "#3498db") for lbl in counts.index],
            startangle=90,
        )
        plt.title("Distribusi Sentimen Review — Jasa Rope Access Jakarta")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[OK] Saved {out_path}")
    except (KeyError, OSError, ValueError) as exc:
        print(f"[ERROR] Pie chart failed: {exc}")


def print_summary(df: pd.DataFrame) -> None:
    """Print the analysis summary report to stdout.

    Args:
        df: Reviews with sentiment columns applied.
    """
    try:
        total = len(df)
        print("\n" + "=" * 60)
        print("RINGKASAN ANALISIS SENTIMEN — JASA ROPE ACCESS JAKARTA")
        print("=" * 60)
        print(f"Total review        : {total}")
        for label in ["positive", "neutral", "negative"]:
            count = int((df["sentiment_label"] == label).sum())
            print(f"  {label:<10}        : {count} ({count / total * 100:.1f}%)")
        print(f"Rata-rata rating    : {df['rating'].mean():.2f} / 5")
        print(f"Rata-rata polarity  : {df['polarity'].mean():+.3f}")

        top_keywords = Counter(extract_tokens(df["review_text"].tolist())).most_common(10)
        print("\nTop 10 keywords:")
        for word, freq in top_keywords:
            print(f"  {word:<15} {freq}x")
        print("=" * 60)
    except (KeyError, ZeroDivisionError) as exc:
        print(f"[ERROR] Summary failed: {exc}")


def main() -> None:
    """Run the full sentiment analysis pipeline."""
    try:
        df = load_reviews()
        scores = df["review_text"].apply(analyze_sentiment)
        df["polarity"] = scores.apply(lambda s: s["polarity"])
        df["subjectivity"] = scores.apply(lambda s: s["subjectivity"])
        df["sentiment_label"] = scores.apply(lambda s: s["sentiment"])

        pos_texts = df.loc[df["sentiment_label"] == "positive", "review_text"].tolist()
        neg_texts = df.loc[df["sentiment_label"] == "negative", "review_text"].tolist()

        save_wordcloud(pos_texts, os.path.join(BASE_DIR, "wordcloud_positive.png"), "Greens")
        save_wordcloud(neg_texts, os.path.join(BASE_DIR, "wordcloud_negative.png"), "Reds")
        save_sentiment_pie(df, os.path.join(BASE_DIR, "sentiment_pie.png"))

        df.to_csv(os.path.join(BASE_DIR, "data", "reviews_scored.csv"), index=False)
        print_summary(df)
    except Exception as exc:
        print(f"[ERROR] Pipeline failed: {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
