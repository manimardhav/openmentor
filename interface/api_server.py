"""
api_server.py — the backend for the custom (non-Streamlit) OpenMentor
frontend (web/index.html). Reuses every existing tested module
(ranking_service, explanations, feedback, llm/generate_roadmap) rather
than reimplementing any scoring/LLM logic — this file is thin routing
only.

Why a backend exists at all, given the rest of the data (ranked_issues.json)
is static: roadmap generation needs your GROQ_API_KEY, which must never
reach the browser. This process holds the key server-side; the browser
only ever talks to these endpoints, never to Groq directly.

Run with: python3 interface/api_server.py
Then open: http://localhost:5001
"""

import csv
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

INTERFACE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(INTERFACE_DIR))
sys.path.insert(0, str(INTERFACE_DIR.parent / "llm"))

from ranking_service import load_all_issues, get_meta, filter_and_rank, get_contextual_skill_counts, suggest_relaxation  # noqa: E402
from explanations import log_explanation_event  # noqa: E402
from feedback import save_feedback, load_feedback_summary  # noqa: E402
sys.path.insert(0, str(INTERFACE_DIR.parent))
from agents.pipeline import Orchestrator  # noqa: E402

app = Flask(__name__, static_folder=str(INTERFACE_DIR / "web"), static_url_path="")
CORS(app)  # local-only tool; permissive CORS is fine here, not a public deployment

ALL_ISSUES, SOURCE_NAME = load_all_issues()
ORCH = Orchestrator(ALL_ISSUES)  # the multi-agent pipeline (agents/pipeline.py)
_roadmap_cache: dict = {}  # issue_id + skills + level -> result, so re-viewing doesn't re-call Groq


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/meta")
def api_meta():
    meta = get_meta(ALL_ISSUES)
    meta["source_name"] = SOURCE_NAME
    return jsonify(meta)


@app.route("/api/skill-counts")
def api_skill_counts():
    """Contextual skill counts scoped to the currently selected repo/
    difficulty/confidence filters — lets the sidebar show live, accurate
    counts as those filters change, instead of static global numbers that
    don't reflect what's actually reachable."""
    args = request.args
    repos = args.get("repos", "").split(",") if args.get("repos") else None
    confidence_tags = args.get("confidence", "").split(",") if args.get("confidence") else None
    counts = get_contextual_skill_counts(
        ALL_ISSUES,
        repos=repos,
        difficulty_min=float(args.get("difficulty_min", 0.0)),
        difficulty_max=float(args.get("difficulty_max", 1.0)),
        confidence_tags=confidence_tags,
    )
    return jsonify(counts)


@app.route("/api/issues")
def api_issues():
    args = request.args
    repos = args.get("repos", "").split(",") if args.get("repos") else None
    confidence_tags = args.get("confidence", "").split(",") if args.get("confidence") else None
    skills = args.get("skills", "").split(",") if args.get("skills") else []

    filter_kwargs = dict(
        repos=repos,
        difficulty_min=float(args.get("difficulty_min", 0.0)),
        difficulty_max=float(args.get("difficulty_max", 1.0)),
        confidence_tags=confidence_tags,
        contributor_skills=skills,
        experience_level=float(args.get("experience", 0.3)),
        min_matches=int(args.get("min_matches", 1)),
        show_all=args.get("show_all", "false").lower() == "true",
    )
    issues = filter_and_rank(ALL_ISSUES, **filter_kwargs)
    for i in issues:
        log_explanation_event(i["issue_id"], skills, i.get("_features_referenced", []), event="explanation_shown")

    response = {"issues": issues}
    if not issues:
        # Instead of a dead end, tell the frontend exactly which single
        # filter to relax and how many results that would produce, so the
        # person gets a specific one-click next step.
        response["suggestion"] = suggest_relaxation(ALL_ISSUES, **filter_kwargs)
    return jsonify(response)


@app.route("/api/roadmap", methods=["POST"])
def api_roadmap():
    """Runs the full agent pipeline for one issue (Matcher -> Locator -> Explainer ->
    Roadmap <-> Critic) and returns the roadmap plus the evidence and the agent trace."""
    body = request.get_json(force=True)
    issue_id = body.get("issue_id")
    skills = sorted(body.get("skills", []))
    level = float(body.get("experience", 0.3))
    cache_key = f"{issue_id}::{','.join(skills)}::{level}"
    if cache_key in _roadmap_cache:
        return jsonify(_roadmap_cache[cache_key])
    try:
        result = ORCH.run_for_issue(issue_id, skills, level)
    except KeyError:
        return jsonify({"error": f"Unknown issue_id: {issue_id}"}), 404
    except Exception as e:  # never show a tester a stack trace
        return jsonify({"error": f"Pipeline error: {type(e).__name__}: {e}"}), 500
    _roadmap_cache[cache_key] = result
    log_explanation_event(issue_id, skills, result.get("features_referenced", []), event="roadmap_generated")
    return jsonify(result)


@app.route("/api/profile", methods=["POST"])
def api_profile():
    """ProfileAgent: infer skills (+ a rough level) from a GitHub username and/or free text."""
    body = request.get_json(force=True)
    return jsonify(ORCH.build_profile(body.get("github_username", ""), body.get("text", "")))


@app.route("/api/evidence")
def api_evidence():
    """Numbers shown on the Evidence tab — read from the files the evaluation scripts wrote,
    never hard-coded, so the page can't drift from the results."""
    data_dir = INTERFACE_DIR.parent / "data"
    out = {"eval": [], "locator": "", "dataset": {}}
    p = data_dir / "eval_results.csv"
    if p.exists():
        with open(p) as f:
            out["eval"] = list(csv.DictReader(f))
    if (data_dir / "locator_eval.md").exists():
        out["locator"] = (data_dir / "locator_eval.md").read_text()
    out["dataset"] = {"issues_ranked": len(ALL_ISSUES),
                      "repos": sorted({i["repo_name"] for i in ALL_ISSUES})}
    return jsonify(out)


@app.route("/api/feedback", methods=["POST"])
def api_feedback():
    body = request.get_json(force=True)
    required = ["tester_name", "issue_id", "relevance", "explanation_clarity", "roadmap_usefulness", "would_attempt"]
    missing = [f for f in required if f not in body]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    save_feedback(
        tester_name=body["tester_name"],
        issue_id=body["issue_id"],
        relevance=body["relevance"],
        explanation_clarity=body["explanation_clarity"],
        roadmap_usefulness=body["roadmap_usefulness"],
        would_attempt=body["would_attempt"],
        comments=body.get("comments", ""),
        round_number=int(body.get("round", 1)),
        estimated_minutes=body.get("estimated_minutes"),
        actual_seconds_on_issue=body.get("actual_seconds_on_issue"),
    )
    return jsonify({"status": "ok"})


@app.route("/api/event", methods=["POST"])
def api_event():
    """Behavioural log for the time-to-first-attempt metric (docx Week 4):
    the frontend posts 'issue_opened' when a tester clicks through to
    GitHub, so opening time is recorded server-side with a timestamp."""
    body = request.get_json(force=True)
    log_explanation_event(body.get("issue_id", ""), body.get("skills", []), [], event=body.get("event", "unknown"))
    return jsonify({"status": "ok"})


@app.route("/api/feedback/summary")
def api_feedback_summary():
    return jsonify(load_feedback_summary())


if __name__ == "__main__":
    print(f"Loaded {len(ALL_ISSUES)} issues from {SOURCE_NAME}")
    # OPENMENTOR_HOST=0.0.0.0 lets other machines on the same Wi-Fi open http://<your-ip>:5001
    # (testers then use YOUR laptop's server; their feedback lands in YOUR data/tester_feedback.jsonl)
    app.run(host=os.getenv("OPENMENTOR_HOST", "127.0.0.1"), port=int(os.getenv("OPENMENTOR_PORT", "5001")), debug=False)