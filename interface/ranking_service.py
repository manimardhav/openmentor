"""
ranking_service.py — pure Python logic shared by the Streamlit app
(interface/app.py) and the new custom web frontend's API server
(interface/api_server.py), so both UIs stay backed by exactly one
implementation of filtering/ranking instead of two copies that could
drift apart.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "llm"))
sys.path.insert(0, str(PROJECT_ROOT / "scoring"))

from config import REAL_RANKED_ISSUES_PATH, MOCK_RANKED_ISSUES_PATH  # noqa: E402
from skill_matching import SKILL_TAXONOMY, match_score  # noqa: E402
from ranking import difficulty_fit  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from explanations import explain_score, explain_issue  # noqa: E402


def load_all_issues() -> tuple[list[dict], str]:
    path = REAL_RANKED_ISSUES_PATH if REAL_RANKED_ISSUES_PATH.exists() else MOCK_RANKED_ISSUES_PATH
    with open(path) as f:
        issues = json.load(f)
    return issues, path.name


def get_meta(all_issues: list[dict]) -> dict:
    """Everything the frontend needs to build its filter controls and
    hero stats, computed once from the full unfiltered set."""
    core_skills = sorted(SKILL_TAXONOMY.keys())
    skill_counts = {s: sum(1 for i in all_issues if s in i.get("matched_skills", [])) for s in core_skills}
    repos = sorted(set(i.get("repo_name", "") for i in all_issues))
    tagged = sum(1 for i in all_issues if i.get("matched_skills"))
    return {
        "skills": [{"name": s, "count": skill_counts[s]} for s in core_skills],
        "repos": repos,
        "total_issues": len(all_issues),
        "pct_tagged": round(100 * tagged / len(all_issues)) if all_issues else 0,
    }


def live_rescore(issue: dict, contributor_skills: list[str], experience_level: float) -> dict:
    """Recomputes skill_match_score and final_rank_score LIVE against a
    specific viewer's selected skills and experience. Leaves
    difficulty_score alone — that's a property of the issue, not the
    viewer. Returns a shallow copy so the original stored issue is
    untouched."""
    issue = dict(issue)
    if not contributor_skills:
        return issue
    skill_score = match_score(set(contributor_skills), issue.get("body", ""), metric="cosine")
    fit = difficulty_fit(issue.get("difficulty_score", 0), experience_level)
    issue["skill_match_score"] = round(skill_score, 3)
    issue["final_rank_score"] = round(0.5 * fit + 0.5 * skill_score, 3)
    return issue


def get_contextual_skill_counts(
    all_issues: list[dict],
    repos: list[str] | None = None,
    difficulty_min: float = 0.0,
    difficulty_max: float = 1.0,
    confidence_tags: list[str] | None = None,
) -> dict:
    """Skill counts scoped to the CURRENTLY selected repo/difficulty/
    confidence filters, not the global dataset. This is what the
    'every filter has an issue' complaint was really about: the sidebar
    showed global counts, so a skill could look like it has 50 issues
    when the repo/difficulty filters you'd already set left zero of them.
    Recomputing this on every filter change lets the picker itself show
    you, live, what's actually reachable before you even pick a skill."""
    repos = repos if repos is not None else sorted(set(i.get("repo_name", "") for i in all_issues))
    confidence_tags = confidence_tags if confidence_tags is not None else ["high-confidence", "exploratory"]

    pool = [
        i for i in all_issues
        if i.get("repo_name") in repos
        and difficulty_min <= i.get("difficulty_score", 0) <= difficulty_max
        and i.get("confidence_tag") in confidence_tags
    ]
    core_skills = sorted(SKILL_TAXONOMY.keys())
    return {s: sum(1 for i in pool if s in i.get("matched_skills", [])) for s in core_skills}


def filter_and_rank(
    all_issues: list[dict],
    repos: list[str] | None = None,
    difficulty_min: float = 0.0,
    difficulty_max: float = 1.0,
    confidence_tags: list[str] | None = None,
    contributor_skills: list[str] | None = None,
    experience_level: float = 0.3,
    min_matches: int = 1,
    show_all: bool = False,
) -> list[dict]:
    """One function implementing exactly the same filter chain as the
    Streamlit app: repo -> difficulty range -> confidence tag -> (if
    skills given and show_all is False) skill-overlap-count >= min_matches
    -> live rescore -> sort. Each returned issue also carries its
    templated explanation and its overlap_count against the given
    skills, so the frontend doesn't need to recompute either."""
    repos = repos if repos is not None else sorted(set(i.get("repo_name", "") for i in all_issues))
    confidence_tags = confidence_tags if confidence_tags is not None else ["high-confidence", "exploratory"]
    contributor_skills = contributor_skills or []

    filtered = [
        i for i in all_issues
        if i.get("repo_name") in repos
        and difficulty_min <= i.get("difficulty_score", 0) <= difficulty_max
        and i.get("confidence_tag") in confidence_tags
    ]

    rescored = [live_rescore(i, contributor_skills, experience_level) for i in filtered]
    for i in rescored:
        i["_overlap_count"] = len(set(i.get("matched_skills", [])) & set(contributor_skills))
        if "suitability_drivers" in i:   # deployed pipeline output -> model-faithful explanation
            i["_explanation"], i["_features_referenced"] = explain_issue(i, contributor_skills)
        else:                            # legacy ranked file (mock data / old tests)
            i["_explanation"], i["_features_referenced"] = explain_score(i)
        # issue_id is "repo_name#raw_github_number" (see run_pipeline.py's
        # module docstring for why) — split it back out to build a real
        # link a contributor can actually click through and act on.
        # Without this, the tool shows you a match but gives you nowhere
        # to go do anything about it.
        raw_number = i["issue_id"].rsplit("#", 1)[-1]
        i["github_url"] = f"https://github.com/{i.get('repo_name', '')}/issues/{raw_number}"

    if contributor_skills and not show_all:
        rescored = [i for i in rescored if i["_overlap_count"] >= min_matches]
        rescored.sort(key=lambda i: (i["_overlap_count"], i["final_rank_score"]), reverse=True)
    else:
        rescored.sort(key=lambda i: i["final_rank_score"], reverse=True)

    if rescored:
        # "Best match" badge: cheap, visible signal for the top 3 so a
        # first-time visitor isn't left scanning a flat list wondering
        # where to start.
        for rank, i in enumerate(rescored[:3]):
            i["_best_match_rank"] = rank + 1

    return rescored


def suggest_relaxation(all_issues: list[dict], **filter_kwargs) -> dict | None:
    """When a filter combination returns zero results, this tries
    relaxing exactly ONE filter at a time (in a fixed priority order) and
    reports the first relaxation that actually produces results, plus how
    many. This directly answers 'every filter combination should lead
    somewhere useful for the user' — instead of a dead end, the person
    gets a specific, one-click actionable next step rather than having to
    guess which of 5 filters is the culprit.
    """
    relaxations = [
        ("min_matches", {"min_matches": 1}, "Lower 'minimum skills to match' to 1"),
        ("confidence_tags", {"confidence_tags": ["high-confidence", "exploratory"]}, "Include both confidence tags"),
        ("difficulty", {"difficulty_min": 0.0, "difficulty_max": 1.0}, "Widen difficulty range to 0.0-1.0"),
        ("repos", {"repos": sorted(set(i.get("repo_name", "") for i in all_issues))}, "Include all repositories"),
        ("show_all", {"show_all": True}, "Show all issues, including ones with no direct skill overlap"),
    ]
    for key, override, label in relaxations:
        trial_kwargs = {**filter_kwargs, **override}
        result = filter_and_rank(all_issues, **trial_kwargs)
        if result:
            return {"relax": key, "label": label, "would_yield": len(result), "params": override}
    return None