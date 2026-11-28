"""Tests for the multi-agent pipeline: locator quality, critic behaviour, graceful degradation,
and the retry-with-correction loop (with the LLM mocked — no network needed)."""
import json
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("GROQ_API_KEY", "dummy")

sys.path.insert(0, str(ROOT / "scoring"))
from file_locator import _TEST_FILE  # noqa: E402
from agents.pipeline import Orchestrator, CriticAgent, LocatorAgent, ProfileAgent, RoadmapAgent  # noqa: E402


@pytest.fixture(scope="module")
def issues():
    return json.loads((ROOT / "data" / "ranked_issues.json").read_text())


@pytest.fixture()
def orch(issues, monkeypatch):
    monkeypatch.setenv("OPENMENTOR_OFFLINE", "1")
    return Orchestrator(issues)


def _tagged(issues, repo=None):
    return next(i for i in issues if i["matched_skills"] and (repo is None or i["repo_name"] == repo))


def test_locator_returns_real_repo_files_never_test_files(issues):
    for repo in {i["repo_name"] for i in issues}:
        i = next(x for x in issues if x["repo_name"] == repo)
        for f in LocatorAgent().run(i["issue_id"], repo):
            assert not _TEST_FILE.search(f["file"]), f["file"]


def test_pipeline_runs_offline_and_traces_every_agent(orch, issues):
    i = _tagged(issues)
    res = orch.run_for_issue(i["issue_id"], i["matched_skills"][:1], 0.3)
    agents = [t["agent"] for t in res["trace"]]
    assert agents[:3] == ["MatcherAgent", "LocatorAgent", "ExplainerAgent"]
    assert "RoadmapAgent" in agents and "CriticAgent" in agents
    assert res["roadmap_mode"] == "template"
    assert res["critic"]["verdict"] == "pass"
    assert 3 <= res["critic"]["steps"] <= 5


def test_explanation_only_uses_stored_fields(orch, issues):
    i = _tagged(issues)
    res = orch.run_for_issue(i["issue_id"], i["matched_skills"][:1], 0.3)
    assert set(res["features_referenced"]) <= {"matched_skills", "suitability_drivers", "likely_files", "first_contribution_label"}


def test_critic_flags_invented_file(issues):
    i = _tagged(issues)
    bad = "1. **Fix** | Edit totally_made_up_module.py to patch it. | ~10 min\n2. **Test** | add test | ~5 min\n3. **PR** | open PR | ~5 min"
    out = CriticAgent().run(bad, i, [])
    assert out["verdict"] == "warn" and "totally_made_up_module.py" in out["unverified"]


def test_critic_accepts_locator_file(issues):
    i = _tagged(issues)
    files = LocatorAgent().run(i["issue_id"], i["repo_name"])
    if not files:
        pytest.skip("no locator output for this issue")
    ok = f"1. **Open** | Look at {files[0]['file']} | ~10 min\n2. **Test** | t | ~5 min\n3. **PR** | p | ~5 min"
    assert CriticAgent().run(ok, i, files)["verdict"] == "pass"


def test_llm_hallucination_triggers_revision_loop(issues, monkeypatch):
    """Mock LLM: first answer invents a file, second answer is clean. The Critic must reject
    the first, the Orchestrator must send the exact problem back, and accept the second."""
    monkeypatch.delenv("OPENMENTOR_OFFLINE", raising=False)
    calls = []

    def fake_call_groq(messages, temperature, max_tokens=1500):
        calls.append(messages)
        if len(calls) == 1:
            return "1. **Fix** | Edit invented_helper.py | ~10 min\n2. **Test** | t | ~5 min\n3. **PR** | p | ~5 min"
        return "1. **Reproduce** | Reproduce the bug | ~10 min\n2. **Test** | t | ~5 min\n3. **PR** | p | ~5 min"

    monkeypatch.setitem(sys.modules, "groq_client", types.SimpleNamespace(call_groq=fake_call_groq))
    monkeypatch.setitem(sys.modules, "config", types.SimpleNamespace(ROADMAP_TEMPERATURE=0.4))
    i = _tagged(issues)
    res = Orchestrator(issues).run_for_issue(i["issue_id"], i["matched_skills"][:1], 0.3)
    assert len(calls) == 2 and res["revisions_used"] == 1
    assert "invented_helper.py" in calls[1][-1]["content"]      # exact problem fed back
    assert res["critic"]["verdict"] == "pass" and res["roadmap_mode"] == "llm"


def test_llm_failure_degrades_to_template(issues, monkeypatch):
    monkeypatch.delenv("OPENMENTOR_OFFLINE", raising=False)

    def boom(*a, **k):
        raise RuntimeError("network down")

    monkeypatch.setitem(sys.modules, "groq_client", types.SimpleNamespace(call_groq=boom))
    monkeypatch.setitem(sys.modules, "config", types.SimpleNamespace(ROADMAP_TEMPERATURE=0.4))
    i = _tagged(issues)
    res = Orchestrator(issues).run_for_issue(i["issue_id"], [], 0.3)
    assert res["roadmap_mode"] == "template" and res["roadmap"]


def test_profile_agent_text_only_maps_to_taxonomy():
    p = ProfileAgent().run(text="I write pytest tests and work with pandas dataframes and docs")
    assert {"testing/CI", "dataframe/series ops"} <= set(p["skills"]) and p["source"] == "text"


def test_profile_agent_parses_github_response(monkeypatch):
    """GitHub is mocked (realistic payload shape): checks repo-description -> skill tagging,
    fork filtering, language ranking and the level estimate bounds."""
    import io
    import urllib.request

    payloads = {
        "/users/dev1": {"created_at": "2021-01-01T00:00:00Z", "public_repos": 3},
        "/users/dev1/repos": [
            {"name": "pytest-helpers", "description": "pytest fixtures and ci helpers", "language": "Python", "fork": False, "topics": ["testing"]},
            {"name": "docs-site", "description": "documentation with sphinx", "language": "Python", "fork": False, "topics": []},
            {"name": "forked-big-lib", "description": "dataframe parquet pyarrow", "language": "C", "fork": True, "topics": []},
        ],
    }

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout=0):
        path = req.full_url.split("api.github.com")[1].split("?")[0]
        return Resp(json.dumps(payloads[path]).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    p = ProfileAgent().run(github_username="dev1")
    assert {"testing/CI", "documentation"} <= set(p["skills"])
    assert "data IO/serialization" not in p["skills"]          # forks are ignored
    assert p["languages"] == ["Python"] and p["level_is_estimate"] and 0.1 <= p["level"] <= 0.8


def test_profile_agent_explains_rate_limit(monkeypatch):
    import urllib.error
    import urllib.request

    def deny(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, 403, "rate limited", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", deny)
    p = ProfileAgent().run(github_username="x", text="pytest")
    assert "rate limit" in p["evidence"][0] and "testing/CI" in p["skills"]
