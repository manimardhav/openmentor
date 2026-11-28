"""
OpenMentor — demo interface (Week 3 deliverable: roadmap + explanation
per issue, now wired in).

v2 changes from the Week 2 placeholder:
1. Skill picker now reads from scoring.skill_matching.SKILL_TAXONOMY (the
   taxonomy actually used to compute skill_match_score / matched_skills),
   not shared/skill_taxonomy.json (a different, generic list the scoring
   code never sees). Previously the sidebar and the ranking used two
   different vocabularies, so "overlaps your skills" was structurally
   almost-always empty. See run_pipeline.py's module docstring for the
   full writeup — this is the interface-side half of that fix; the
   LLM-extraction-side half (prompts/extraction.py still reads the old
   taxonomy) is a separate, team-level decision, not changed here.
2. Per-issue templated explanation, built directly from top_features
   (no LLM call, so it's guaranteed grounded — see docx Week 3 "Added"
   item: log which features are referenced in each explanation).
3. Per-issue LLM roadmap, generated on demand (button, not on every
   rerun — a Groq call per issue on every page load would be slow and
   wasteful) via llm/generate_roadmap.py, cached in session_state so
   re-render doesn't re-call the model.
4. Explanation + roadmap generation events are appended to
   data/explanation_log.jsonl so explanation quality can later be
   checked against the features that actually drove the ranking
   (the Week 3 "Added" item), and so Week 4's survey can be cross-
   referenced against what each tester actually saw.
5. "Browse by skill" tab: shows every issue tagged under a chosen skill,
   independent of the contributor's own profile — so someone can explore
   what kinds of work exist in an area before committing to it, not just
   see the (possibly short) list that happens to overlap their profile.

Data source:
- Uses data/ranked_issues.json if Person A has produced it.
- Falls back to data/mock_ranked_issues.json otherwise, so this runs
  standalone today.

Ranking shown here is still placeholder in one sense: issues are sorted
by final_rank_score already computed upstream by Person A's scoring
pipeline. This screen does no re-scoring against the live skill
selection — that would duplicate Person A's job and drift out of sync
with it. It DOES use the live skill selection for the "overlap" badge
and for what's fed into the roadmap prompt.
"""

import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LLM_DIR = PROJECT_ROOT / "llm"
SCORING_DIR = PROJECT_ROOT / "scoring"
sys.path.insert(0, str(LLM_DIR))
sys.path.insert(0, str(SCORING_DIR))

from config import REAL_RANKED_ISSUES_PATH, MOCK_RANKED_ISSUES_PATH  # noqa: E402
from skill_matching import SKILL_TAXONOMY, match_score  # noqa: E402
from ranking import difficulty_fit  # noqa: E402
from generate_roadmap import generate_roadmap_for_issue  # noqa: E402
from groq_client import LLMCallError  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from explanations import explain_score, log_explanation_event  # noqa: E402
from feedback import save_feedback, load_feedback_summary  # noqa: E402


def load_issues() -> tuple[list[dict], str]:
    path = REAL_RANKED_ISSUES_PATH if REAL_RANKED_ISSUES_PATH.exists() else MOCK_RANKED_ISSUES_PATH
    with open(path) as f:
        issues = json.load(f)
    return issues, path.name


REPO_ICONS = {
    "matplotlib/matplotlib": "📊",
    "pandas-dev/pandas": "🐼",
    "huggingface/datasets": "🤗",
    "networkx/networkx": "🕸️",
}
DEFAULT_REPO_ICON = "📦"


def repo_icon(repo_name: str) -> str:
    return REPO_ICONS.get(repo_name, DEFAULT_REPO_ICON)


def github_url(issue: dict) -> str:
    """Builds the real, clickable GitHub issue URL. issue_id is stored as
    'repo_name#NNNN' (see run_pipeline.py's module docstring — this
    composite key exists specifically because the raw GitHub issue number
    collides across our repos), so the real number is everything after
    the last '#'. Without this, the tool could recommend an issue but
    gave the user no way to actually go open and work on it."""
    raw_id = str(issue.get("issue_id", "")).split("#")[-1]
    repo = issue.get("repo_name", "")
    return f"https://github.com/{repo}/issues/{raw_id}"


def render_hero(issues: list[dict], core_skills: list[str]) -> None:
    """Real numbers pulled from the actual loaded data, not hardcoded copy —
    so this stays correct automatically as repos/skills are added."""
    total_issues = len(issues)
    repos = sorted(set(i.get("repo_name", "") for i in issues))
    matched_pct = round(100 * sum(1 for i in issues if i.get("matched_skills")) / total_issues) if total_issues else 0
    repo_badges = " ".join(f"{repo_icon(r)}" for r in repos)

    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-title">OpenMentor</div>
            <div class="hero-tagline">
                Real GitHub issues from {len(repos)} open-source projects {repo_badges},
                ranked by difficulty and matched to your skills — with a
                generated roadmap to get you started.
            </div>
            <div class="hero-stats">
                <div><span class="hero-stat-num">{total_issues}</span><span class="hero-stat-label">issues indexed</span></div>
                <div><span class="hero-stat-num">{len(repos)}</span><span class="hero-stat-label">repositories</span></div>
                <div><span class="hero-stat-num">{len(core_skills)}</span><span class="hero-stat-label">skill tags tracked</span></div>
                <div><span class="hero-stat-num">{matched_pct}%</span><span class="hero-stat-label">issues skill-tagged</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_issue_card(issue: dict, contributor_skills: list[str], context: str) -> None:
    """Renders one issue card: score line, overlap badge, explanation, and
    on-demand roadmap. Shared by both the 'Recommended for you' and
    'Browse by skill' views so they never drift apart.

    `context` must be a string that's unique to WHERE this card is being
    drawn from (e.g. "recommended" or "browse::3D plotting") — Streamlit
    runs the code for every tab on every rerun (it only hides the inactive
    tab visually), so if the same issue appears in two tabs in the same
    run, its "Generate roadmap" button would get the same widget key twice
    and crash with StreamlitDuplicateElementKey. The cache key used for
    st.session_state (roadmap_key, below) deliberately does NOT include
    context, so a roadmap generated from one tab is still shown, cached,
    in the other — only the on-screen widget's key needs to be unique."""
    issue_id = issue.get("issue_id", "")
    overlap = set(issue.get("matched_skills", [])) & set(contributor_skills)

    tag = issue.get("confidence_tag", "")
    tag_class = "pill-high" if tag == "high-confidence" else "pill-exploratory"

    with st.container(border=True):
        col1, col2 = st.columns([4, 1])
        with col1:
            st.markdown(f"**[{issue['title']}]({github_url(issue)}) ↗**")
            st.markdown(
                f'<div class="repo-line">{repo_icon(issue.get("repo_name",""))} {issue.get("repo_name","")}</div>',
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(f'<span class="pill {tag_class}">{tag}</span>', unsafe_allow_html=True)

        st.write(issue["body"])

        st.markdown(
            f'<div class="score-line">'
            f'<span class="score-num">{issue.get("final_rank_score", 0):.2f}</span> rank score &nbsp;·&nbsp; '
            f'difficulty {issue.get("difficulty_score", 0):.2f} &nbsp;·&nbsp; '
            f'skill match {issue.get("skill_match_score", 0):.2f}'
            f'</div>',
            unsafe_allow_html=True,
        )

        if issue.get("matched_skills"):
            chips = "".join(f'<span class="chip">{s}</span>' for s in sorted(issue["matched_skills"]))
            st.markdown(f'<div class="chip-row">{chips}</div>', unsafe_allow_html=True)

        if contributor_skills:
            if overlap:
                overlap_chips = "".join(f'<span class="chip chip-match">{s}</span>' for s in sorted(overlap))
                st.markdown(
                    f'<div class="overlap-line">Matches {len(overlap)} of your '
                    f'{len(contributor_skills)} selected skills: {overlap_chips}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="overlap-line overlap-none">No direct overlap with your selected skills.</div>',
                    unsafe_allow_html=True,
                )

        explanation, features_used = explain_score(issue)
        st.caption(explanation)
        log_explanation_event(issue_id, contributor_skills, features_used, event="explanation_shown")

        roadmap_key = f"roadmap::{issue_id}::{','.join(sorted(contributor_skills))}"
        if roadmap_key in st.session_state:
            st.markdown('<div class="roadmap-label">Roadmap</div>', unsafe_allow_html=True)
            st.write(st.session_state[roadmap_key]["roadmap"])
            if st.session_state[roadmap_key]["remaining_warnings"]:
                st.caption(
                    "⚠ Unresolved grounding warnings: "
                    + "; ".join(st.session_state[roadmap_key]["remaining_warnings"])
                )
        else:
            if st.button("Generate roadmap", key=f"btn::{context}::{roadmap_key}"):
                with st.spinner("Generating roadmap..."):
                    try:
                        result = generate_roadmap_for_issue(issue, contributor_skills)
                        st.session_state[roadmap_key] = result
                        log_explanation_event(
                            issue_id, contributor_skills,
                            features_used, event="roadmap_generated",
                        )
                        st.rerun()
                    except LLMCallError as e:
                        st.error(f"Roadmap generation failed: {e}")


def live_rescore(issue: dict, contributor_skills: list[str], experience_level: float) -> dict:
    """Recomputes skill_match_score and final_rank_score LIVE against this
    specific viewer's selected skills and experience — this is the fix for
    'Recommended for you looked the same for everyone': the file on disk
    only ever stored one hardcoded demo profile's scores. difficulty_score
    itself is left alone (it's a property of the issue, not the viewer —
    recomputing it would mean reloading the trained model on every
    Streamlit rerun, which is Person A's job, not this screen's).
    Returns a shallow-copied issue dict so the original in `issues` is
    untouched (needed since the same issue is re-scored differently in
    the Browse tab, where no profile may be selected)."""
    issue = dict(issue)
    if not contributor_skills:
        return issue  # nothing to re-score against; keep the stored values
    skill_score = match_score(set(contributor_skills), issue.get("body", ""), metric="cosine")
    fit = difficulty_fit(issue.get("difficulty_score", 0), experience_level)
    issue["skill_match_score"] = round(skill_score, 3)
    issue["final_rank_score"] = round(0.5 * fit + 0.5 * skill_score, 3)
    return issue


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"]  { font-family: 'IBM Plex Sans', sans-serif; }

.stApp { background-color: #F6F7F9; color: #1B2430; }

h1 {
    font-family: 'IBM Plex Sans', sans-serif;
    font-weight: 600;
    border-bottom: 3px solid #1F7A4D;
    padding-bottom: 0.3rem;
    display: inline-block;
}

section[data-testid="stSidebar"] { background-color: #EDEFF3; border-right: 1px solid #D6DAE1; }

div[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid #D6DAE1 !important;
    border-radius: 6px !important;
    background-color: #FFFFFF;
    box-shadow: none !important;
}

.pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    padding: 2px 8px;
    border-radius: 4px;
    white-space: nowrap;
}
.pill-high { background-color: #E4F2E9; color: #1F7A4D; border: 1px solid #1F7A4D; }
.pill-exploratory { background-color: #FBEEDF; color: #C77D22; border: 1px solid #C77D22; }

.score-line {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    color: #4B5563;
    margin: 0.4rem 0;
}
.score-num { color: #3457D5; font-weight: 500; }

.chip-row { margin: 0.3rem 0; }
.chip {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    padding: 2px 7px;
    margin: 2px 4px 2px 0;
    border-radius: 4px;
    background-color: #EEF1F6;
    color: #4B5563;
    border: 1px solid #D6DAE1;
}
.chip-match { background-color: #E4F2E9; color: #1F7A4D; border-color: #1F7A4D; }

.overlap-line { font-size: 0.85rem; margin: 0.3rem 0; color: #1F7A4D; }
.overlap-none { color: #8A6D3B; }

.roadmap-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    font-weight: 500;
    color: #3457D5;
    margin-top: 0.5rem;
    border-left: 3px solid #3457D5;
    padding-left: 8px;
}

.stButton button {
    background-color: #3457D5;
    color: white;
    border: none;
    border-radius: 5px;
}
.stButton button:hover { background-color: #2A45AD; color: white; }

/* Hero section */
.hero {
    background: linear-gradient(135deg, #1B2430 0%, #2A3547 100%);
    border-radius: 10px;
    padding: 2.2rem 2rem;
    margin-bottom: 1.5rem;
    color: #F6F7F9;
}
.hero-title {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 2.1rem;
    font-weight: 600;
    margin: 0 0 0.4rem 0;
    border: none;
}
.hero-tagline {
    font-size: 1rem;
    color: #B8C2D1;
    margin-bottom: 1.4rem;
}
.hero-stats { display: flex; gap: 1.8rem; flex-wrap: wrap; }
.hero-stat-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.5rem;
    font-weight: 500;
    color: #6FCF97;
    display: block;
}
.hero-stat-label { font-size: 0.78rem; color: #B8C2D1; }

/* More breathing room around cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    padding: 0.6rem 0.2rem;
    margin-bottom: 1.1rem;
}
div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlockBorderWrapper"] { margin-bottom: 1.1rem; }

.repo-line { font-size: 0.85rem; color: #4B5563; margin-top: -0.3rem; }

.stTabs [data-baseweb="tab"] { font-family: 'IBM Plex Sans', sans-serif; font-weight: 500; }
</style>
"""


def main():
    st.set_page_config(page_title="OpenMentor", layout="centered")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    core_skills = sorted(SKILL_TAXONOMY.keys())
    all_issues, source_name = load_issues()

    render_hero(all_issues, core_skills)

    with st.sidebar:
        st.header("Your skill profile")
        skill_counts_sidebar = {}
        for skill in core_skills:
            skill_counts_sidebar[skill] = sum(1 for i in all_issues if skill in i.get("matched_skills", []))
        contributor_skills = st.multiselect(
            "Select the skills you have",
            options=core_skills,
            default=[],
            format_func=lambda s: f"{s} ({skill_counts_sidebar[s]} issues)",
            help="Counts show how many of the 200 loaded issues carry that tag — "
                 "picking several low-count skills together, or combining with narrow "
                 "repo/difficulty/confidence filters, can easily reach zero results.",
        )
        experience_level = st.slider(
            "Your experience level (0 = new contributor, 1 = experienced)",
            min_value=0.0, max_value=1.0, value=0.3, step=0.05,
        )
        st.caption(
            "Recommended-for-you filters down to issues that overlap your "
            "selected skills, then ranks them live against your skills and "
            "experience level above."
        )

        st.divider()
        st.header("Filters")
        all_repos = sorted(set(i.get("repo_name", "") for i in all_issues))
        selected_repos = st.multiselect(
            "Repository",
            options=all_repos,
            default=all_repos,
            format_func=lambda r: f"{repo_icon(r)} {r}",
        )
        difficulty_range = st.slider(
            "Difficulty range", min_value=0.0, max_value=1.0, value=(0.0, 1.0), step=0.05,
        )
        confidence_options = st.multiselect(
            "Confidence tag",
            options=["high-confidence", "exploratory"],
            default=["high-confidence", "exploratory"],
        )
        st.caption(f"Data source: `{source_name}`")

    issues = [
        i for i in all_issues
        if i.get("repo_name") in selected_repos
        and difficulty_range[0] <= i.get("difficulty_score", 0) <= difficulty_range[1]
        and i.get("confidence_tag") in confidence_options
    ]
    if not issues:
        st.warning("No issues match the current filters — widen the repo, difficulty, or confidence filters in the sidebar.")
        return

    ranked = sorted(issues, key=lambda i: i.get("final_rank_score", 0), reverse=True)

    tab_recommended, tab_browse, tab_feedback = st.tabs(["Recommended for you", "Browse by skill", "Feedback"])

    with tab_recommended:
        if not contributor_skills:
            st.info("Select at least one skill in the sidebar to see recommendations.")
        else:
            live_ranked = [live_rescore(i, contributor_skills, experience_level) for i in issues]
            for i in live_ranked:
                i["_overlap_count"] = len(set(i.get("matched_skills", [])) & set(contributor_skills))

            min_matches = 1
            if len(contributor_skills) > 1:
                min_matches = st.slider(
                    "Minimum number of your selected skills an issue must match",
                    min_value=1, max_value=len(contributor_skills), value=1,
                    help="At 1, an issue matching ANY of your selected skills qualifies "
                         "(broadest). Raise it to require an issue to combine more of "
                         "your skills at once (narrower, more relevant matches).",
                )

            overlapping = [i for i in live_ranked if i["_overlap_count"] >= min_matches]
            overlapping.sort(key=lambda i: (i["_overlap_count"], i["final_rank_score"]), reverse=True)
            live_ranked.sort(key=lambda i: i["final_rank_score"], reverse=True)

            show_all = st.checkbox(
                "Show all issues ranked by fit, including ones with no direct skill overlap",
                value=False,
                help="Off by default so picking skills actually narrows the list down, "
                     "instead of just reordering all 200.",
            )
            shown = live_ranked if show_all else overlapping

            if not overlapping and not show_all:
                thin_skills = [s for s in contributor_skills if skill_counts_sidebar.get(s, 0) < 10]
                thin_note = (
                    f" Note: {', '.join(thin_skills)} only have a handful of issues total "
                    f"in this dataset, so they're easy to zero out with other filters."
                    if thin_skills else ""
                )
                st.warning(
                    f"None of the {len(issues)} filtered issues have a skill tag matching "
                    f"your selection ({', '.join(contributor_skills)}).{thin_note} Try a "
                    f"broader skill, a lower 'minimum matches' value, or check 'Show all "
                    f"issues' above."
                )
            else:
                st.subheader(f"Ranked issues ({len(shown)})")
                for issue in shown:
                    render_issue_card(issue, contributor_skills, context="recommended")

    with tab_browse:
        st.caption(
            "Every skill tag, independent of your selected profile above — "
            "browse what kinds of issues exist in an area, e.g. to scope out "
            "a skill before adding it to your profile. Sorted by the "
            "issue's own (non-personalized) difficulty/skill-match balance."
        )
        skill_counts = {}
        for skill in core_skills:
            skill_counts[skill] = sum(1 for i in issues if skill in i.get("matched_skills", []))
        untagged_count = sum(1 for i in issues if not i.get("matched_skills"))

        skill_options = [f"{s} ({skill_counts[s]})" for s in core_skills if skill_counts[s] > 0]
        chosen = st.selectbox("Choose a skill to browse", options=skill_options)
        chosen_skill = chosen.rsplit(" (", 1)[0] if chosen else None

        if chosen_skill:
            matching = [i for i in ranked if chosen_skill in i.get("matched_skills", [])]
            st.subheader(f"{chosen_skill} ({len(matching)} issues)")
            for issue in matching:
                render_issue_card(issue, contributor_skills, context=f"browse::{chosen_skill}")

        if untagged_count:
            st.caption(f"{untagged_count} issues matched no skill tag and aren't shown in this view.")

    with tab_feedback:
        st.caption(
            "For testers: after trying a recommendation, tell us what you thought. "
            "This is what goes into the paper's Results section."
        )
        issue_options = {f"{i['title']} ({i.get('repo_name', '')})": i["issue_id"] for i in ranked}

        with st.form("feedback_form", clear_on_submit=True):
            tester_name = st.text_input("Your name (or a nickname — just needs to be consistent across your responses)")
            chosen_issue_label = st.selectbox("Which issue did you look at?", options=list(issue_options.keys()))
            relevance = st.slider("How relevant was this recommendation to your skills? (1 = not at all, 5 = very)", 1, 5, 3)
            explanation_clarity = st.slider("How clear was the explanation for why it was ranked this way? (1-5)", 1, 5, 3)
            roadmap_usefulness = st.slider("How useful was the generated roadmap? (1-5, skip if you didn't generate one)", 1, 5, 3)
            would_attempt = st.radio("Would you actually attempt this issue?", options=["Yes", "No"], horizontal=True)
            comments = st.text_area("Anything that confused you, or that you'd change?")

            submitted = st.form_submit_button("Submit feedback")
            if submitted:
                if not tester_name.strip():
                    st.error("Please enter a name or nickname first.")
                else:
                    save_feedback(
                        tester_name=tester_name.strip(),
                        issue_id=issue_options[chosen_issue_label],
                        relevance=relevance,
                        explanation_clarity=explanation_clarity,
                        roadmap_usefulness=roadmap_usefulness,
                        would_attempt=(would_attempt == "Yes"),
                        comments=comments.strip(),
                    )
                    st.success("Thanks — your feedback was recorded.")

        summary = load_feedback_summary()
        if summary["count"] > 0:
            st.divider()
            st.subheader(f"Results so far ({summary['count']} responses)")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Avg relevance", f"{summary['avg_relevance']}/5")
            c2.metric("Avg explanation clarity", f"{summary['avg_clarity']}/5")
            c3.metric("Avg roadmap usefulness", f"{summary['avg_roadmap']}/5")
            c4.metric("Would attempt", f"{summary['pct_would_attempt']}%")


if __name__ == "__main__":
    main()