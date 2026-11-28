"""
Pure, testable feedback-logging logic for the tester study (docx Week 5:
"Run Round 1 tester feedback... collect all responses"). Kept free of
Streamlit, same pattern as explanations.py, so it's unit-testable without
a Streamlit runtime.
"""

import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEEDBACK_LOG_PATH = PROJECT_ROOT / "data" / "tester_feedback.jsonl"


def save_feedback(
    tester_name: str,
    issue_id: str,
    relevance: int,
    explanation_clarity: int,
    roadmap_usefulness: int,
    would_attempt: bool,
    comments: str,
    log_path: Path = FEEDBACK_LOG_PATH,
    round_number: int = 1,
    estimated_minutes: float | None = None,
    actual_seconds_on_issue: float | None = None,
) -> None:
    """Appends one feedback response as a JSON line. relevance /
    explanation_clarity / roadmap_usefulness are 1-5 ratings — kept as
    plain ints so summarizing later (mean, before/after Round 1 vs 2) is
    a one-line pandas call, matching the "percentage of testers who found
    explanations clear" comparison your docx's Week 6 asks for."""
    record = {
        "timestamp": time.time(),
        "tester_name": tester_name,
        "issue_id": issue_id,
        "relevance": relevance,
        "explanation_clarity": explanation_clarity,
        "roadmap_usefulness": roadmap_usefulness,
        "would_attempt": would_attempt,
        "comments": comments,
        # docx Week 4/6: Round 1 vs Round 2 comparison + time-to-first-
        # attempt proxy (tester's own estimate vs measured time between
        # opening the issue and submitting feedback).
        "round": round_number,
        "estimated_minutes": estimated_minutes,
        "actual_seconds_on_issue": actual_seconds_on_issue,
    }
    with open(log_path, "a") as f:
        f.write(json.dumps(record) + "\n")


def _empty_summary() -> dict:
    return {"count": 0, "avg_relevance": 0, "avg_clarity": 0, "avg_roadmap": 0,
            "pct_would_attempt": 0, "pct_clear": 0, "by_round": {}}


def _avg(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 2) if values else None


def load_feedback_summary(log_path: Path = FEEDBACK_LOG_PATH) -> dict:
    """Aggregate stats for the live 'results so far' panel AND the paper's
    Round 1 vs Round 2 table (docx Week 6). pct_clear = share of
    responses rating explanation clarity 4-5. Never raises: shown while
    testers are mid-session."""
    if not log_path.exists():
        return _empty_summary()
    records = []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        return _empty_summary()

    def stats(rs):
        n = len(rs)
        return {
            "count": n,
            "avg_relevance": round(sum(r["relevance"] for r in rs) / n, 2),
            "avg_clarity": round(sum(r["explanation_clarity"] for r in rs) / n, 2),
            "avg_roadmap": round(sum(r["roadmap_usefulness"] for r in rs) / n, 2),
            "pct_would_attempt": round(100 * sum(1 for r in rs if r["would_attempt"]) / n),
            "pct_clear": round(100 * sum(1 for r in rs if r["explanation_clarity"] >= 4) / n),
            "avg_estimated_minutes": _avg([r.get("estimated_minutes") for r in rs]),
            "avg_actual_seconds": _avg([r.get("actual_seconds_on_issue") for r in rs]),
        }

    summary = stats(records)
    rounds = sorted({r.get("round", 1) for r in records})
    summary["by_round"] = {str(k): stats([r for r in records if r.get("round", 1) == k]) for k in rounds}
    return summary