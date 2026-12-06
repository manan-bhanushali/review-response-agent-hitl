"""Part 2: Batch Theme Extraction Agent and Mandatory Human-in-the-Loop Gate."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal

import pandas as pd
from pydantic import BaseModel, Field

from shared.llm_client import generate_structured

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_REVIEWS_PATH = BASE_DIR / "reviews_100_clean.csv"
APPROVED_REPLIES_PATH = BASE_DIR / "approved_replies.json"
DEFAULT_BATCH_SIZE = 20


class ThemeCluster(BaseModel):
    theme_name: str = Field(..., min_length=2, description="Concise name of the recurring feedback theme.")
    mention_count: int = Field(..., ge=1, description="Number of reviews mentioning this theme.")
    sentiment: Literal["Positive", "Mixed", "Negative"] = Field(
        ..., description="Overall sentiment across mentions of this theme."
    )
    key_feedback_summary: str = Field(
        ..., min_length=10, description="Balanced summary of specific customer praise and complaints."
    )
    draft_reply: str = Field(
        ...,
        min_length=15,
        description="Polite, empathetic, non-defensive customer-facing response draft with zero PII.",
    )


class ReviewAnalysis(BaseModel):
    total_reviews: int = Field(..., ge=1, description="Total number of reviews analyzed.")
    themes: list[ThemeCluster] = Field(
        ..., min_length=1, max_length=5, description="Top 5 recurring themes across all reviews."
    )


class BatchThemeFinding(BaseModel):
    theme_label: str = Field(..., description="Short descriptive theme name.")
    mention_count: int = Field(..., ge=1, description="Exact count of reviews in this batch touching this theme.")
    sentiment: Literal["Positive", "Mixed", "Negative"]
    evidence_points: list[str] = Field(
        ..., min_length=1, description="Specific concrete observations from the batch (no PII)."
    )


class BatchExtraction(BaseModel):
    batch_index: int
    review_count: int
    findings: list[BatchThemeFinding] = Field(
        ..., min_length=1, description="All distinct recurring and minority themes found in this batch."
    )


SYSTEM_PROMPT = (
    "You are a senior Hospitality & Customer Experience Analyst. "
    "You analyze restaurant customer reviews accurately, preserve minority complaints as well as major patterns, "
    "never invent facts, never include personal names, emails, phone numbers, or PII in outputs, "
    "and write polite, empathetic, non-defensive management replies."
)


def extract_batch_themes(
    batch_df: pd.DataFrame,
    batch_index: int,
) -> BatchExtraction:
    """Extract themes and evidence from a single 20-review batch."""
    lines = [
        f"[{row['review_id']}] {row['review_text']}"
        for _, row in batch_df.iterrows()
    ]
    reviews_block = "\n".join(lines)
    prompt = (
        f"Analyze Batch #{batch_index} containing {len(batch_df)} restaurant reviews.\n"
        "Extract EVERY distinct customer feedback theme present in this batch, including both common themes "
        "(such as food quality, service speed/wait times, staff attitude, pricing/billing, cleanliness/ambiance) "
        "and smaller recurring complaints (e.g., wrong/missing orders, cash-only surprises, food temperature).\n"
        "Count mentions accurately per theme (a single review can mention more than one theme, "
        "but each theme's mention_count must not exceed the batch size).\n"
        "Exclude all personal names or PII from labels and evidence.\n\n"
        f"REVIEWS (Batch #{batch_index}):\n{reviews_block}"
    )
    result = generate_structured(
        prompt,
        BatchExtraction,
        system_instruction=SYSTEM_PROMPT,
        temperature=0.1,
    )
    result.batch_index = batch_index
    result.review_count = len(batch_df)
    return result


def synthesize_top_themes(
    batch_results: list[BatchExtraction],
    total_reviews: int,
) -> ReviewAnalysis:
    """Synthesize all batch extractions into the top 5 recurring themes."""
    serialized_batches = json.dumps(
        [b.model_dump() for b in batch_results],
        indent=2,
    )
    prompt = (
        f"You are synthesizing findings across {total_reviews} restaurant customer reviews "
        f"processed in {len(batch_results)} sequential batches of up to {DEFAULT_BATCH_SIZE} reviews.\n"
        "Merge overlapping theme labels from all batches and produce EXACTLY 5 distinct, high-impact "
        "recurring themes ordered from highest mention_count to lowest.\n\n"
        "Requirements for each ThemeCluster:\n"
        "1. theme_name: Clear, executive-ready theme title (e.g., 'Food Quality & Freshness', "
        "'Service Speed & Wait Times', 'Staff Hospitality & Attitude', 'Pricing & Billing Transparency', "
        "'Cleanliness, Atmosphere & Order Accuracy').\n"
        "2. mention_count: Realistic aggregated count across all batches (must be >= 1 and <= total_reviews).\n"
        "3. sentiment: 'Positive', 'Mixed', or 'Negative' reflecting the actual balance of batch evidence.\n"
        "4. key_feedback_summary: Concise, evidence-backed summary capturing both praise and specific minority/majority complaints.\n"
        "5. draft_reply: A warm, polite, non-defensive, accountable management reply (2-4 sentences) suitable for public customer response. "
        "NEVER blame the customer, NEVER make excuses, and NEVER include any person's name, email, or PII.\n\n"
        f"Set total_reviews to {total_reviews}.\n\n"
        f"BATCH EXTRACTIONS:\n{serialized_batches}"
    )
    analysis = generate_structured(
        prompt,
        ReviewAnalysis,
        system_instruction=SYSTEM_PROMPT,
        temperature=0.15,
    )
    analysis.total_reviews = total_reviews
    for theme in analysis.themes:
        if theme.mention_count > total_reviews:
            theme.mention_count = total_reviews
    return analysis


def analyze_reviews(
    reviews_df: pd.DataFrame | None = None,
    csv_path: Path = DEFAULT_REVIEWS_PATH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> ReviewAnalysis:
    """Run chunked batch extraction (20 reviews/batch) and synthesize top 5 themes.

    Does NOT write to approved_replies.json; all replies remain pending until human sign-off.
    """
    if reviews_df is None:
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Clean review file not found at {csv_path}. Run prepare_data.py first."
            )
        reviews_df = pd.read_csv(csv_path)

    if reviews_df.empty:
        raise ValueError("Cannot analyze an empty review dataset.")

    if "review_id" not in reviews_df.columns or "review_text" not in reviews_df.columns:
        raise ValueError("Dataset must contain 'review_id' and 'review_text' columns.")

    total_reviews = len(reviews_df)
    batches = [
        reviews_df.iloc[start : start + batch_size]
        for start in range(0, total_reviews, batch_size)
    ]
    total_steps = len(batches) + 1

    batch_results: list[BatchExtraction] = []
    for idx, chunk in enumerate(batches, start=1):
        if progress_callback:
            progress_callback(idx, total_steps, f"Extracting themes from batch {idx}/{len(batches)} ({len(chunk)} reviews)...")
        batch_results.append(extract_batch_themes(chunk, batch_index=idx))

    if progress_callback:
        progress_callback(total_steps, total_steps, "Synthesizing top 5 recurring themes and drafting replies...")

    return synthesize_top_themes(batch_results, total_reviews=total_reviews)


def load_approved_replies(output_path: Path = APPROVED_REPLIES_PATH) -> list[dict]:
    """Load existing human-approved replies from approved_replies.json."""
    if not output_path.exists():
        return []
    raw = output_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("approved_replies.json must contain a JSON array.")
    return data


def clear_approved_replies(filepath: str = "approved_replies.json") -> None:
    """Overwrite approved_replies.json with an empty JSON list [], creating it if needed."""
    target = APPROVED_REPLIES_PATH if str(filepath) == "approved_replies.json" else Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("[]\n", encoding="utf-8")


def save_approved_reply(
    theme_name: str,
    final_reply: str,
    output_path: Path = APPROVED_REPLIES_PATH,
) -> dict:
    """Mandatory HITL persistence gate: append only human-approved replies."""
    clean_theme = (theme_name or "").strip()
    clean_reply = (final_reply or "").strip()
    if not clean_theme:
        raise ValueError("theme_name must be non-empty before human approval can be saved.")
    if not clean_reply:
        raise ValueError("final_reply must be non-empty before human approval can be saved.")

    existing = load_approved_replies(output_path=output_path)
    entry = {
        "theme_name": clean_theme,
        "final_reply": clean_reply,
        "status": "APPROVED",
        "approved_by_human": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    existing.append(entry)
    output_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    return entry


if __name__ == "__main__":
    result = analyze_reviews()
    print(result.model_dump_json(indent=2))
