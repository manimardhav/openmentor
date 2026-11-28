"""The profile box must understand how people describe themselves (not just issue-text phrases)."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
for sub in ("", "scoring", "interface", "llm"): sys.path.insert(0, str(ROOT / sub))
os.environ.setdefault("GROQ_API_KEY", "dummy")
from skill_matching import tag_profile_skills
from agents.pipeline import ProfileAgent

def test_self_description_maps_to_skills():
    got = tag_profile_skills("graph algorithms,plotting,Cpython")
    assert {"graph algorithms", "plotting/charts", "Cython/C extensions"} <= got

def test_common_tool_names_are_understood():
    assert "dataframe/series ops" in tag_profile_skills("I use pandas and numpy daily")
    assert "testing/CI" in tag_profile_skills("I write pytest tests")
    assert "SQL/ORM/databases" in tag_profile_skills("some SQL and Postgres")
    assert "graph algorithms" in tag_profile_skills("networkx")

def test_unrelated_text_matches_nothing_and_agent_returns_a_clean_answer():
    assert tag_profile_skills("I enjoy cooking and football") == set()
    r = ProfileAgent().run("", "plotting and pytest")
    assert {"plotting/charts", "testing/CI"} <= set(r["skills"]) and r["level"] == 0.3
