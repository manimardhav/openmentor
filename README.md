# OpenMentor

An open-source contribution recommender system. OpenMentor ranks GitHub 
issues by difficulty and skill-match for a given contributor, then 
generates a personalized roadmap and plain-language explanation for each 
recommendation using an LLM.

## Team & Roles

- **Member 1** — Difficulty Scoring & Skill Matching Engineer
- **Member 2** — LLM Integration, Interface & Testing Lead
- **Member 3** — Repository & Dependency Graph Engineer

## Project Structure
openmentor/
├── data/ # Shared datasets: graph metrics, issue data, ranked outputs
├── scoring/ # Difficulty scoring & skill-matching logic (Member 1)
├── llm/ # Prompt templates & roadmap generation (Member 2)
├── interface/ # Streamlit demo interface (Member 2)
├── shared/ # Agreed data schemas used across all three roles
└── tests/ # Tests

## Data Contract

See `shared/schemas.md` for the exact shape of data passed between stages:

`graph_metrics.csv` + `issues.csv` (Member 3) → `ranked_issues.json` 
(Member 1) → roadmap + explanation generation (Member 2)

## Setup

```bash
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:
GROQ_API_KEY=your_key_here

**Everything to run, validate and push is in [`RUNBOOK.md`](RUNBOOK.md).**

## Running the app (tonight's checklist)

```bash
pip install -r requirements.txt
# .env needs GROQ_API_KEY=...   (optional: GITHUB_TOKEN=... to avoid GitHub rate limits)
python preflight.py                 # data + Groq + live agent pipeline + GitHub + port check
python interface/api_server.py      # then open http://localhost:5001
```

`OPENMENTOR_OFFLINE=1` forces template roadmaps (no LLM) — useful as a fallback if Wi-Fi dies mid-session.

## Architecture: six agents (agents/pipeline.py)

| Agent | Job | Uses an LLM? |
|---|---|---|
| ProfileAgent | GitHub username / free text -> skill tags + rough level | no |
| MatcherAgent | ranks issues for the profile (deployed model + live skill match) | no |
| LocatorAgent | predicts likely files from issue text and the repo's file graph (45.9% file-hit@3 vs 2.6% random) | no |
| ExplainerAgent | explanation built only from stored fields and the model's own feature contributions | no |
| RoadmapAgent | writes a 3-5 step roadmap from the issue + candidate files | **yes** (template fallback) |
| CriticAgent | verifies every file the roadmap names against issue text / predictions / real repo files; sends it back for revision | no |

Deployed ranking model: `scoring/suitability_model.py` — logistic regression on creation-time content
features predicting P(resolved by a first-time contributor); trained and served on the same inputs.

## Reproducing the paper's numbers (run from the project root)

```bash
python graph/build_dependency_graph_multilang.py --only helm/helm,vuejs/core,expressjs/express   # needs graph/clones/
python graph/recompute_centrality.py            # refresh centrality in issues.csv from graph_metrics.csv
python llm/run_pipeline.py                      # -> data/ranked_issues.json (all 9 repos)
(cd scoring && python evaluate_paper.py)        # -> data/eval_results.{csv,md}  (Results table)
(cd scoring && python spot_check_tags.py > tag_audit.csv)   # manual tag-precision audit
python interface/api_server.py                  # web demo for testers (http://127.0.0.1:5001)
python interface/analyze_study.py               # -> data/study_results.md (Round 1 vs Round 2)
(cd scoring && python evaluate_locator.py)      # -> data/locator_eval.md (file locator accuracy)
pytest tests                                    # 44+ tests incl. data-integrity regressions
```

See `STUDY_PROTOCOL.md` for how to run the 5-person tester study.

## Running the LLM roadmap generator (demo, uses mock data)

```bash
cd llm
python generate_roadmap.py
```