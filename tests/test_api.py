"""
Tests for interface/api_server.py using Flask's test client (no real
server, no network). Exists because a response-shape change
({issues, suggestion} instead of a bare list) once silently broke the
frontend; these lock the contract the JS depends on.
"""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("flask")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "interface"))
import api_server  # noqa: E402
import feedback  # noqa: E402


@pytest.fixture
def client():
    api_server.app.config["TESTING"] = True
    return api_server.app.test_client()


def test_meta_has_skills_and_repos(client):
    data = client.get("/api/meta").get_json()
    assert data["total_issues"] > 0
    assert len(data["skills"]) > 0 and len(data["repos"]) > 0


def test_issues_response_shape_is_object_with_issues_list(client):
    data = client.get("/api/issues?skills=documentation").get_json()
    assert isinstance(data, dict) and isinstance(data["issues"], list)


def test_issue_cards_carry_github_url_and_explanation(client):
    issues = client.get("/api/issues?skills=documentation").get_json()["issues"]
    assert issues, "expected at least one documentation issue"
    first = issues[0]
    assert first["github_url"].startswith("https://github.com/")
    assert first["github_url"].endswith(first["issue_id"].rsplit("#", 1)[-1])
    assert first["_explanation"]
    assert isinstance(first["_features_referenced"], list)


def test_zero_results_returns_actionable_suggestion(client):
    # graph IO/formats only exists in networkx; restricting to matplotlib
    # forces a zero-result case with a known one-filter fix.
    data = client.get("/api/issues?skills=graph IO/formats&repos=matplotlib/matplotlib").get_json()
    assert data["issues"] == []
    assert data["suggestion"]["relax"] == "repos"
    assert data["suggestion"]["would_yield"] >= 1


def test_skill_counts_are_contextual(client):
    all_counts = client.get("/api/skill-counts").get_json()
    mpl_only = client.get("/api/skill-counts?repos=matplotlib/matplotlib").get_json()
    assert mpl_only["dataframe/series ops"] <= all_counts["dataframe/series ops"]
    assert mpl_only["graph IO/formats"] == 0


def test_unknown_roadmap_issue_is_404(client):
    r = client.post("/api/roadmap", json={"issue_id": "nope#1", "skills": []})
    assert r.status_code == 404


def test_feedback_requires_fields(client):
    r = client.post("/api/feedback", json={"tester_name": "x"})
    assert r.status_code == 400


def test_feedback_round_and_time_fields_and_summary(tmp_path):
    log = tmp_path / "fb.jsonl"
    base = dict(tester_name="a", issue_id="r#1", relevance=4, roadmap_usefulness=4,
                would_attempt=True, comments="", log_path=log)
    feedback.save_feedback(explanation_clarity=5, round_number=1, estimated_minutes=30, actual_seconds_on_issue=90, **base)
    feedback.save_feedback(explanation_clarity=2, round_number=1, **base)
    feedback.save_feedback(explanation_clarity=4, round_number=2, **base)
    s = feedback.load_feedback_summary(log)
    assert s["count"] == 3
    assert s["by_round"]["1"]["count"] == 2 and s["by_round"]["1"]["pct_clear"] == 50
    assert s["by_round"]["2"]["pct_clear"] == 100
    assert s["by_round"]["1"]["avg_estimated_minutes"] == 30