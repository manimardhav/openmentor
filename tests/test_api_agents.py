"""API tests for the agent-backed endpoints (offline mode: no Groq, no GitHub)."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("GROQ_API_KEY", "dummy")
os.environ["OPENMENTOR_OFFLINE"] = "1"
sys.path.insert(0, str(ROOT / "interface"))
import api_server  # noqa: E402


@pytest.fixture()
def client():
    api_server.app.config["TESTING"] = True
    return api_server.app.test_client()


def test_roadmap_endpoint_returns_trace_files_and_critic(client):
    issue = next(i for i in api_server.ALL_ISSUES if i["matched_skills"])
    r = client.post("/api/roadmap", json={"issue_id": issue["issue_id"], "skills": issue["matched_skills"][:1], "experience": 0.3})
    assert r.status_code == 200
    d = r.get_json()
    assert d["roadmap"] and d["critic"]["verdict"] in ("pass", "warn")
    assert [t["agent"] for t in d["trace"]][0] == "MatcherAgent"
    assert isinstance(d["likely_files"], list)


def test_profile_endpoint_text_only(client):
    r = client.post("/api/profile", json={"text": "I fix typos in docs and write pytest tests"})
    d = r.get_json()
    assert r.status_code == 200 and {"documentation", "testing/CI"} <= set(d["skills"])
    assert d["trace"][0]["agent"] == "ProfileAgent"


def test_profile_endpoint_survives_bad_github_user(client):
    r = client.post("/api/profile", json={"github_username": "user-that-should-not-exist-zzzzzz-9", "text": "pytest"})
    assert r.status_code == 200 and "testing/CI" in r.get_json()["skills"]


def test_evidence_endpoint(client):
    d = client.get("/api/evidence").get_json()
    assert d["eval"] and d["dataset"]["issues_ranked"] > 0


def test_issues_carry_model_drivers_and_likely_files(client):
    skill = next(i for i in api_server.ALL_ISSUES if i["matched_skills"])["matched_skills"][0]
    d = client.get(f"/api/issues?skills={skill}").get_json()
    assert d["issues"] and "suitability_drivers" in d["issues"][0] and "likely_files" in d["issues"][0]
    assert d["issues"][0]["_explanation"].startswith("Newcomer-suitability")
