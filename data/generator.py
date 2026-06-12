"""Generate a synthetic customer review dataset for "jasa rope access Jakarta".

Produces 100 Indonesian-language reviews with a realistic sentiment mix
(60% positive, 25% neutral, 15% negative) and saves them to
``data/reviews.csv``. Reviews intentionally mix common English loanwords
("recommended", "professional", "worth it") as Indonesian customers often
do, which also lets TextBlob detect polarity signals.
"""

from __future__ import annotations

import os
import random
from datetime import date, timedelta
from typing import Dict, List

import pandas as pd

SEED: int = 42
N_REVIEWS: int = 100

PLATFORMS: List[str] = ["Google Maps", "Instagram", "Facebook", "Website", "WhatsApp"]

POSITIVE_TEMPLATES: List[str] = [
    "Tim rope access nya sangat professional dan excellent, gedung kami bersih sempurna. Highly recommended!",
    "Pelayanan amazing, pengerjaan cleaning kaca gedung cepat dan hasilnya great. Recommended banget!",
    "Sangat puas, teknisi nya skilled dan safety equipment lengkap. Best service di Jakarta!",
    "Hasil pembersihan fasad gedung perfect, harga juga reasonable. Pasti pakai lagi.",
    "Kerja tim nya impressive, on time dan very professional. Gedung kantor jadi kinclong.",
    "Excellent service! Tim datang tepat waktu, kerja rapi, dan hasilnya outstanding.",
    "Jasa rope access terbaik yang pernah kami pakai, crew nya friendly dan hasilnya superb.",
    "Worth it banget, pengerjaan caulking dan sealant nya neat dan awesome. Top quality!",
    "Sangat recommended, sertifikasi lengkap dan standar safety nya excellent.",
    "Great experience, koordinasi mudah dan hasil pembersihan kaca brilliant.",
    "Pelayanan fantastic dari survey sampai selesai, harga transparent dan fair.",
    "Tim nya wonderful, pengecatan gedung tinggi selesai lebih cepat dari jadwal. Love it!",
]

NEUTRAL_TEMPLATES: List[str] = [
    "Pengerjaan cleaning gedung selesai sesuai jadwal yang disepakati di kontrak.",
    "Tim datang melakukan survey lokasi dulu sebelum mulai pengerjaan fasad.",
    "Proses administrasi dan penawaran harga berjalan sesuai prosedur standar.",
    "Pekerjaan perbaikan sealant dilakukan selama tiga hari di gedung kami.",
    "Jasa pembersihan kaca gedung dengan metode rope access, ada laporan harian.",
    "Crew memakai perlengkapan kerja dan mengikuti jadwal yang sudah ditentukan.",
    "Kontrak pemeliharaan gedung tahunan, pengerjaan dilakukan setiap kuartal.",
    "Pembersihan dilakukan di hari kerja, koordinasi lewat manajemen gedung.",
]

NEGATIVE_TEMPLATES: List[str] = [
    "Kecewa, jadwal pengerjaan delayed dua kali dan komunikasi nya poor.",
    "Hasil pembersihan kaca disappointing, masih ada noda dan bekas air. Bad service.",
    "Harga mahal tapi hasil tidak sesuai ekspektasi, worst experience kami.",
    "Tim datang terlambat dan pengerjaan terrible, banyak spot terlewat.",
    "Sangat kecewa, respon admin slow dan hasil akhir nya awful.",
    "Pengerjaan sloppy, ada bekas sealant berantakan di fasad gedung. Not recommended.",
    "Bad communication, invoice tidak sesuai penawaran awal. Mengecewakan.",
]

# Rating ranges per sentiment class.
RATING_RANGES: Dict[str, List[int]] = {
    "positive": [4, 5],
    "neutral": [3, 4],
    "negative": [1, 2],
}


def build_sentiment_plan(n_reviews: int = N_REVIEWS) -> List[str]:
    """Build the exact 60/25/15 sentiment distribution plan.

    Args:
        n_reviews: Total number of reviews.

    Returns:
        Shuffled list of sentiment labels, one per review.
    """
    try:
        n_pos = int(n_reviews * 0.60)
        n_neu = int(n_reviews * 0.25)
        n_neg = n_reviews - n_pos - n_neu
        plan = ["positive"] * n_pos + ["neutral"] * n_neu + ["negative"] * n_neg
        random.shuffle(plan)
        return plan
    except (TypeError, ValueError) as exc:
        print(f"[WARN] Falling back to default plan: {exc}")
        return ["positive"] * 60 + ["neutral"] * 25 + ["negative"] * 15


def generate_review(review_id: int, sentiment: str) -> Dict[str, object]:
    """Generate one review row for the given sentiment class.

    Args:
        review_id: Sequential identifier.
        sentiment: One of ``positive``, ``neutral``, ``negative``.

    Returns:
        Dict with id, review_text, rating, date, and platform.
    """
    try:
        templates = {
            "positive": POSITIVE_TEMPLATES,
            "neutral": NEUTRAL_TEMPLATES,
            "negative": NEGATIVE_TEMPLATES,
        }[sentiment]
        review_date = date(2025, 1, 1) + timedelta(days=random.randint(0, 364))
        return {
            "id": review_id,
            "review_text": random.choice(templates),
            "rating": random.choice(RATING_RANGES[sentiment]),
            "date": review_date.isoformat(),
            "platform": random.choice(PLATFORMS),
        }
    except KeyError as exc:
        print(f"[WARN] Unknown sentiment class for review {review_id}: {exc}")
        return {
            "id": review_id,
            "review_text": NEUTRAL_TEMPLATES[0],
            "rating": 3,
            "date": date(2025, 6, 1).isoformat(),
            "platform": "Website",
        }


def main() -> None:
    """Generate the review dataset and save it next to this script."""
    try:
        random.seed(SEED)
        plan = build_sentiment_plan()
        rows = [generate_review(i + 1, s) for i, s in enumerate(plan)]
        df = pd.DataFrame(rows)

        out_dir = os.path.dirname(os.path.abspath(__file__))
        out_path = os.path.join(out_dir, "reviews.csv")
        df.to_csv(out_path, index=False)
        print(f"[OK] Generated {len(df)} reviews -> {out_path}")
        print(df["rating"].value_counts().sort_index().to_string())
    except (OSError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
