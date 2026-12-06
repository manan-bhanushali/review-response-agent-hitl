# Customer Feedback & Response Studio (Human-in-the-Loop)

## Problem
Hospitality and restaurant teams receive high volumes of unstructured customer reviews across food quality, weekend wait times, billing accuracy, staff hospitality, and ambiance. Manually reading hundreds of reviews slows down operational response, while naive LLM summarization risks:
1. **Middle-context drop-off** — burying minority complaints (e.g., cash-only surprises, isolated food preparation issues, or specific server wait delays) when stuffing 100+ reviews into one prompt.
2. **PII leakage** — echoing customer names, emails, or phone numbers into summaries or public replies.
3. **Unreviewed auto-posting** — publishing AI-generated replies without explicit human sign-off.

## Approach
The project implements a modular, PII-safe, Human-in-the-Loop (HITL) pipeline:

1. **PII-Free Data Loader (`prepare_data.py`)**:
   - Loads `Restaurant_Reviews.tsv` (or `reviews_raw.csv`) if present, slices the first 100 rows, strips any PII columns (`name`, `author`, `email`, `phone`, etc.), scrubs inline emails/phones, and normalizes columns to `(review_id, review_text)` in `reviews_100_clean.csv`.
   - Falls back to generating 100 realistic, zero-PII restaurant reviews if no raw dataset is present.
2. **Resilient LLM Client (`shared/llm_client.py`)**:
   - Wraps `google-genai` (`gemini-3.5-flash-lite`) with `python-dotenv` configuration and exponential backoff retry (up to 4 attempts) on `503 UNAVAILABLE`, `429` rate limits, and transient server timeouts.
   - Enforces strict JSON schema validation via Pydantic (`response_schema`).
3. **Chunked Batch Extraction & HITL Gate (`agent.py`)**:
   - Processes `reviews_100_clean.csv` in **batches of 20 reviews** (`BatchExtraction`), preserving both high-frequency themes and minority issues from every slice.
   - Synthesizes all 5 batches into the top 5 recurring themes using strict Pydantic validation (`ReviewAnalysis` / `ThemeCluster`).
   - Enforces a mandatory HITL persistence gate (`save_approved_reply(theme_name, final_reply)`) that writes **only** human-approved or human-edited replies to `approved_replies.json` with `status="APPROVED"`, `approved_by_human=True`, and an ISO-8601 UTC timestamp. Unapproved drafts are never written automatically.
4. **Executive Streamlit Studio (`app.py`)**:
   - Clean, executive-facing UI (`Customer Feedback & Response Studio`) with minimal sidebar, summary KPI cards, elevated theme review cards, editable `st.text_area` drafts, `PENDING_APPROVAL` / `APPROVED` / `REJECTED` state pills via `st.session_state`, and an export panel with `Download approved_replies.json`.

## What Failed
- **Single-prompt 100-review ingestion**: Passing all 100 reviews inside one monolithic prompt caused middle-context drop-off—dominant themes (generic food praise and overall sentiment) crowded out minority operational complaints in reviews 21–80 (such as unexpected cash-only policy surprises, unrefilled water glasses, and isolated food-handling issues). Chunking into sequential batches of 20 reviews (`DEFAULT_BATCH_SIZE = 20`) followed by cross-batch synthesis resolved this.
- **Model endpoint deprecation**: Initial testing against `gemini-2.5-flash` returned `404 NOT_FOUND` for this API key; switching `DEFAULT_MODEL` in `shared/llm_client.py` to `gemini-3.5-flash-lite` resolved model availability and latency.

## Accuracy
Evaluated via `evaluate.py` across 20 automated test cases saved to `eval_set.csv`:

| Evaluation Category | Cases | Passed | Accuracy |
| :--- | :---: | :---: | :---: |
| Theme Clustering Accuracy | 5 | 5 | 100.0% |
| Polite Non-Defensive Tone | 5 | 5 | 100.0% |
| PII Exclusion | 5 | 5 | 100.0% |
| HITL State Enforcement | 5 | 5 | 100.0% |
| **Total** | **20** | **20** | **100.0%** |

## Setup & Usage
```bash
pip install -r requirements.txt
python prepare_data.py
streamlit run app.py
```
