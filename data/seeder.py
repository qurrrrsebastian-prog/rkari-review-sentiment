"""
Dummy review seeder for RKARI Review Sentiment. Author: Avatar Putra Sigit.

Generates 100 realistic Indonesian customer reviews about property services
(jasa kebersihan, maintenance, perawatan gedung) and stores them in the
SQLite ``dummy_data`` table via ``core.database.seed_dummy_data``.

The generic ``dummy_data`` schema is (category, value, label); each review is
encoded as:

    category = "reviews"
    value    = rating (1-5)
    label    = "review_text|||platform"

Idempotent: ``seed_reviews`` is a no-op when the category already has rows.
"""
from __future__ import annotations

import os
import random
import sys
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.database import init_db, seed_dummy_data, get_dummy_data  # noqa: E402

CATEGORY: str = "reviews"
SEP: str = "|||"

SERVICES: List[str] = [
    "pembersihan kaca gedung",
    "maintenance AC gedung",
    "perawatan fasad gedung",
    "jasa kebersihan kantor",
    "pengecatan dinding gedung",
    "waterproofing atap",
    "pekerjaan sealant dan caulking",
    "general cleaning lobby",
]
PLATFORMS: List[str] = ["Google Maps", "Instagram", "Website", "Tokopedia", "WhatsApp"]

# Templates use English loanwords (recommended/disappointing/etc) so TextBlob's
# lexicon can pick up polarity on otherwise-Indonesian text — matching the
# existing reviews.csv style.
POSITIVE: List[str] = [
    "Great experience, {svc} dikerjakan rapi dan hasilnya excellent. Highly recommended!",
    "Tim profesional banget, {svc} selesai cepat dan neat. Worth it!",
    "Hasil {svc} amazing, koordinasi mudah dan timnya friendly. Top quality!",
    "Pelayanan excellent, {svc} sesuai ekspektasi dan harga reasonable. Puas banget!",
    "Sangat puas dengan {svc}, pengerjaan fast dan clean. Definitely recommended.",
    "Hasil {svc} brilliant, gedung jadi terlihat fresh dan bersih. Great job!",
    "Pekerja sopan dan rapi, {svc} hasilnya perfect. Pasti pakai lagi, recommended.",
    "Impressive! {svc} dikerjakan dengan detail dan profesional. Awesome service.",
]
NEGATIVE: List[str] = [
    "Harga mahal tapi hasil {svc} disappointing dan tidak sesuai ekspektasi. Worst experience.",
    "Pengerjaan {svc} lambat dan hasilnya poor. Sangat kecewa, not recommended.",
    "Buruk sekali, {svc} berantakan dan timnya tidak profesional. Terrible service.",
    "Hasil {svc} mengecewakan, banyak yang harus diulang. Bad quality, kecewa berat.",
    "Komunikasi susah dan {svc} hasilnya jelek. Pengalaman terburuk, avoid this.",
    "Tidak sesuai janji, {svc} dikerjakan asal-asalan. Disappointing dan overpriced.",
    "Pelayanan bad, {svc} telat berhari-hari dan hasil tidak memuaskan. Very poor.",
]
NEUTRAL: List[str] = [
    "Hasil {svc} standard, biasa saja. Tidak istimewa tapi tidak buruk juga.",
    "Pengerjaan {svc} okay, sesuai harga. Average, nothing special.",
    "{svc} selesai tepat waktu. Hasilnya cukup, masih ada ruang untuk improve.",
    "Lumayan, {svc} dikerjakan standar. Tidak ada komplain besar maupun pujian.",
    "Pelayanan biasa, {svc} hasilnya acceptable. Mungkin coba vendor lain dulu.",
]


def _pick_rating(rng: random.Random, bucket: str) -> int:
    """Pick a plausible rating for a sentiment bucket.

    Args:
        rng: Seeded RNG.
        bucket: One of "positive", "negative", "neutral".

    Returns:
        Integer rating 1-5.
    """
    if bucket == "positive":
        return rng.choice([4, 5, 5, 5])
    if bucket == "negative":
        return rng.choice([1, 1, 2])
    return 3


def _build_rows(n: int = 100, seed: int = 42) -> List[Dict[str, object]]:
    """Build ``n`` synthetic review rows for the dummy_data table.

    Args:
        n: Number of reviews to generate.
        seed: RNG seed for reproducibility.

    Returns:
        A list of {"value": float, "label": str} dicts.
    """
    try:
        rng = random.Random(seed)
        # Roughly 55% positive, 30% negative, 15% neutral.
        buckets: List[Tuple[str, List[str]]] = (
            [("positive", POSITIVE)] * 55
            + [("negative", NEGATIVE)] * 30
            + [("neutral", NEUTRAL)] * 15
        )
        rng.shuffle(buckets)
        rows: List[Dict[str, object]] = []
        for bucket, templates in buckets[:n]:
            text = rng.choice(templates).format(svc=rng.choice(SERVICES))
            platform = rng.choice(PLATFORMS)
            rating = _pick_rating(rng, bucket)
            label = f"{text}{SEP}{platform}"
            rows.append({"value": float(rating), "label": label})
        return rows
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[ERROR] Seed row generation failed: {exc}")
        return []


def seed_reviews(force: bool = False) -> int:
    """Seed dummy review rows into SQLite if the category is empty.

    Args:
        force: When True, seed even if rows already exist.

    Returns:
        Number of rows inserted (0 if skipped or on failure).
    """
    try:
        init_db()
        if not force and get_dummy_data(CATEGORY, limit=1):
            return 0
        rows = _build_rows()
        if not rows:
            return 0
        seed_dummy_data(CATEGORY, rows)
        return len(rows)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[ERROR] seed_reviews failed: {exc}")
        return 0


if __name__ == "__main__":
    inserted = seed_reviews(force="--force" in sys.argv)
    print(f"[OK] Seeded {inserted} dummy review rows into category '{CATEGORY}'.")
