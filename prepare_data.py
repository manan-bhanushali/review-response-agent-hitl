"""Part 1: PII-Free 100-Review Loader and Normalizer."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_TSV = BASE_DIR / "Restaurant_Reviews.tsv"
RAW_CSV = BASE_DIR / "reviews_raw.csv"
CLEAN_CSV = BASE_DIR / "reviews_100_clean.csv"

PII_COLUMN_KEYWORDS = (
    "name",
    "author",
    "email",
    "mail",
    "phone",
    "mobile",
    "user",
    "customer",
    "reviewer",
    "address",
    "handle",
)

REVIEW_TEXT_CANDIDATES = (
    "review_text",
    "review",
    "text",
    "comment",
    "feedback",
    "content",
    "body",
)

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")


def strip_inline_pii(text: str) -> str:
    """Remove inline email addresses and phone numbers from review text."""
    cleaned = EMAIL_RE.sub("[REDACTED_EMAIL]", str(text))
    cleaned = PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    return " ".join(cleaned.split())


def clean_reviews_dataframe(df: pd.DataFrame, max_rows: int = 100) -> pd.DataFrame:
    """Slice to max_rows, strip PII columns, and normalize to (review_id, review_text)."""
    sliced = df.head(max_rows).copy()

    # Drop any name/author/email or other PII-bearing columns
    cols_to_drop = [
        col
        for col in sliced.columns
        if any(kw in str(col).strip().lower() for kw in PII_COLUMN_KEYWORDS)
    ]
    if cols_to_drop:
        sliced = sliced.drop(columns=cols_to_drop)

    # Identify the review text column
    lower_map = {str(col).strip().lower(): col for col in sliced.columns}
    text_col = None
    for candidate in REVIEW_TEXT_CANDIDATES:
        if candidate in lower_map:
            text_col = lower_map[candidate]
            break

    if text_col is None:
        # Fallback to first string/object column
        for col in sliced.columns:
            if sliced[col].dtype == object or pd.api.types.is_string_dtype(sliced[col]):
                text_col = col
                break
        if text_col is None and len(sliced.columns) > 0:
            text_col = sliced.columns[0]

    if text_col is None:
        raise ValueError("Could not identify a review text column in the dataset.")

    reviews = (
        sliced[text_col]
        .fillna("")
        .astype(str)
        .map(strip_inline_pii)
    )
    reviews = reviews[reviews.str.len() > 0].reset_index(drop=True)

    normalized = pd.DataFrame(
        {
            "review_id": range(1, len(reviews) + 1),
            "review_text": reviews,
        }
    )
    return normalized


def generate_synthetic_reviews(count: int = 100) -> pd.DataFrame:
    """Generate 100 realistic, zero-PII restaurant reviews across 5 core categories."""
    templates = [
        # Food quality
        "The wood-fired margherita pizza had a crispy crust and fresh basil, easily the highlight of dinner.",
        "Pasta tasted underseasoned and arrived lukewarm after sitting under the kitchen lamp too long.",
        "The grilled salmon was tender and flaky with a balanced citrus glaze.",
        "Fries were soggy and cold, though the burger patty itself had a decent sear.",
        "Tacos had bold flavors and fresh cilantro, and the portions were generous for the price.",
        # Weekend wait times
        "Wait time on Saturday night was 45 minutes even though we had a reservation.",
        "Friday evening host stand was slammed and quoted 20 minutes, which turned into 50 minutes.",
        "Sunday brunch seating moved surprisingly fast; we were seated within 10 minutes.",
        "Long weekend wait at the door with no updates from the host desk until we asked twice.",
        "Arrived at 7 PM on Saturday and waited half an hour for drinks after being seated.",
        # Billing accuracy
        "Check included an extra appetizer we never ordered and took 15 minutes to fix.",
        "Happy hour pricing did not apply automatically on the receipt, though the manager adjusted it.",
        "Bill was accurate, itemized clearly, and split cleanly between four cards without fuss.",
        "Noticed a surprise service surcharge at the bottom of the bill that was not mentioned on the menu.",
        "Cashier double-checked our discount and refunded an accidental drink charge right away.",
        # Staff hospitality
        "Our server was warm, attentive, and checked in right when our water glasses ran low.",
        "Staff seemed overwhelmed and forgot our side salad, never coming back to follow up.",
        "The host greeted us with a genuine smile and offered seating near the window.",
        "Bartender gave great mocktail recommendations and handled a busy bar with calm professionalism.",
        "Server sounded curt when we asked about gluten-free options on the menu.",
        # Ambiance
        "Warm lighting and cozy booths made it a great spot for a quiet anniversary dinner.",
        "Dining room acoustics are way too loud on weekends; we could barely hear across the table.",
        "Patio seating was spotless, breezy, and comfortable with soft background music.",
        "Tables felt crammed together and the floor near the entrance looked sticky.",
        "Great modern decor, clean restrooms, and relaxed neighborhood vibe overall.",
    ]
    rows = [
        {"review_id": idx + 1, "review_text": templates[idx % len(templates)]}
        for idx in range(count)
    ]
    return pd.DataFrame(rows)


def load_or_generate_clean_reviews(output_path: Path = CLEAN_CSV) -> pd.DataFrame:
    """Load Restaurant_Reviews.tsv or reviews_raw.csv if present, else generate 100 clean reviews."""
    if RAW_TSV.exists():
        raw_df = pd.read_csv(RAW_TSV, sep="\t")
        clean_df = clean_reviews_dataframe(raw_df, max_rows=100)
    elif RAW_CSV.exists():
        raw_df = pd.read_csv(RAW_CSV)
        clean_df = clean_reviews_dataframe(raw_df, max_rows=100)
    else:
        clean_df = generate_synthetic_reviews(count=100)

    clean_df.to_csv(output_path, index=False, encoding="utf-8")
    return clean_df


if __name__ == "__main__":
    df = load_or_generate_clean_reviews()
    print(f"Saved {len(df)} PII-free reviews to {CLEAN_CSV.name} with columns {df.columns.tolist()}")
