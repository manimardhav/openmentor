"""The hallucination/faithfulness evaluation must be able to FAIL: tests that it detects planted problems."""
import copy
import json
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("GROQ_API_KEY", "dummy")

from agents import evaluate_hallucination as eh  # noqa: E402


@pytest.fixture(scope="module")
def issues():
    return json.loads((ROOT / "data" / "ranked_issues.json").read_text())


def test_explanations_faithful_on_real_data(issues):
    checked, bad = eh.explanation_audit(issues)
    assert checked == 3 * len(issues) and bad == []


def test_auditor_detects_invented_file(issues):
    i = copy.deepcopy(next(x for x in issues if x["likely_files"]))
    i["likely_files"][0]["file"] = "no/such/file_zzz.py"          # explanation will cite it; not in repo graph
    _, bad = eh.explanation_audit([i])
    assert bad and any("not in likely_files/repo graph" in p for _, ps in bad for p in ps)


def test_auditor_detects_wrong_number(issues):
    i = copy.deepcopy(issues[0])
    i["newcomer_suitability"] = 0.999
    # explanation is built from the field, so tamper AFTER building via a stale copy:
    orig = eh.explain_issue
    eh.explain_issue = lambda issue, skills: ("Newcomer-suitability 1%: x.", [])
    try:
        _, bad = eh.explanation_audit([i])
    finally:
        eh.explain_issue = orig
    assert bad


def test_part_b_counts_hallucinations_and_critic_fixes_them(issues, monkeypatch):
    monkeypatch.delenv("OPENMENTOR_OFFLINE", raising=False)
    state = {"grounded_calls": 0}

    def fake(messages, temperature, max_tokens=1500):
        if messages[0]["content"] == eh.UNGROUNDED_SYSTEM:
            return "1. **Edit** | change totally_fake_a.py | ~5 min\n2. **t** | t | ~5 min\n3. **p** | p | ~5 min"
        state["grounded_calls"] += 1
        # every first grounded draft hallucinates; the revision (which carries a correction) is clean
        if any("Problem with that roadmap" in m["content"] for m in messages):
            return "1. **a** | a | ~5 min\n2. **b** | b | ~5 min\n3. **c** | c | ~5 min"
        return "1. **Edit** | change totally_fake_b.py | ~5 min\n2. **t** | t | ~5 min\n3. **p** | p | ~5 min"

    monkeypatch.setitem(sys.modules, "groq_client", types.SimpleNamespace(call_groq=fake))
    monkeypatch.setitem(sys.modules, "config", types.SimpleNamespace(ROADMAP_TEMPERATURE=0.4))
    rows = eh.roadmap_hallucination(issues, n=3, seed=1, sleep=0)
    ok = [r for r in rows if "error" not in r]
    assert len(ok) == 3
    assert all(r["ungrounded"][1] == 1 and r["grounded"][1] == 1 and r["final"][1] == 0 for r in ok)
    md = eh.summarise(rows)
    assert "3/3 = 1.00" in md and "0/3 = 0.00" in md
