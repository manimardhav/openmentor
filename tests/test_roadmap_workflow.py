"""The roadmap a beginner sees = Critic-checked issue-specific steps inside a full contribution workflow."""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scoring")); sys.path.insert(0, str(ROOT / "interface"))
os.environ.setdefault("GROQ_API_KEY", "dummy")
from agents.pipeline import Orchestrator, wrap_workflow, FILE_RE

RANKED = json.loads((ROOT / "data" / "ranked_issues.json").read_text())

def test_wrapped_roadmap_has_setup_core_and_review(monkeypatch):
    monkeypatch.setenv("OPENMENTOR_OFFLINE", "1")
    r = Orchestrator(RANKED).run_for_issue(RANKED[0]["issue_id"], [], 0.3)
    nums = [int(l.split(".")[0]) for l in r["roadmap"].splitlines() if l[:1].isdigit()]
    assert nums == list(range(1, len(nums) + 1)) and 6 <= len(nums) <= 8
    assert "Set up the project" in r["roadmap"] and "Respond to review" in r["roadmap"]
    assert r["critic"]["verdict"] == "pass" and 3 <= r["critic"]["steps"] <= 5   # critic judged only the core

def test_generic_steps_name_no_files():
    assert not FILE_RE.findall(wrap_workflow("1. **A** | do a thing | ~5 min"))
