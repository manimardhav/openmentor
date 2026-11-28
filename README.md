# OpenMentor

**A multi-agent AI framework that helps first-time contributors find, understand and start an open-source issue.**

OpenMentor recommends GitHub issues that match a contributor's skills, predicts **which files** an issue will touch
(using the repository's source-code dependency graph), and writes a **step-by-step roadmap** whose file references are
**verified** against the repository before they are shown.

> Paper: *OpenMentor: A Multi-Agent AI Framework for Personalized Open-Source Contributor Onboarding*
> (see the paper PDF submitted with this repository).

---

## What is in this repository

| Part | What it does | Where |
|---|---|---|
| Data collection | 9,000 issues from 9 repositories (Python, JS/TS, Go), linked pull requests, resolver, files changed | `graph/`, `data/issues.csv`, `data/ground_truth.csv` |
| Dependency graph | File-level import graph (2,650 files, 13,662 edges), centrality metrics | `graph/`, `data/graph_edges.csv`, `data/graph_metrics.csv` |
| Ranking model | Newcomer-suitability model (logistic regression), skill matching, exact per-issue explanations | `scoring/`, `interface/explanations.py` |
| Six agents | Profile, Matcher, Locator, Explainer, Roadmap (LLM), Critic | `agents/pipeline.py` |
| Roadmap generation | LLM prompt, output validation, grounding check against the repo's real file list | `llm/` |
| Web app | Flask API + single-page UI (skills, filters, explanations, roadmap, feedback form) | `interface/api_server.py`, `interface/web/` |
| Evaluation | Ranking, locator, explanation faithfulness, roadmap hallucination, ground-truth audit | `scoring/`, `agents/evaluate_hallucination.py` |
| Tests | 74 automated tests | `tests/` |

## Key results (all reproducible, see below)

| Result | Value | File |
|---|---|---|
| File locator: a file changed by the real fix is in the top 3 predictions | **45.9 %** vs 2.6 % random (2,067 closed issues) | `data/locator_eval.md` |
| Ranking, leave-one-repository-out: macro AUC | **0.640** (95 % CI 0.620-0.657); random 0.500 | `data/paper_metrics.md` |
| Ranking: precision@20 | **0.322**; random 0.167, GFI-label baseline 0.128, newest-first 0.250 | `data/paper_metrics.md` |
| Ranking: precision@5 | 0.378; **newest-first is higher (0.467)** at the very top of the list | `data/paper_metrics.md` |
| Explanations faithful to the stored model outputs | 1,272 / 1,272 | `data/hallucination_eval.md` (Part A) |
| Roadmap file-name hallucination (ungrounded vs grounded vs grounded + critic) | see table | `data/hallucination_eval.md` (Part B) |
| Ground-truth audit (human ratings) | filled sheet | `data/gt_audit_sheet.csv` |

## Quick start (about 5 minutes)

```bash
git clone https://github.com/manimardhav/openmentor.git
cd openmentor
python3 -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
OPENMENTOR_OFFLINE=1 python interface/api_server.py    # then open http://127.0.0.1:5001
```

No API key is needed for this: roadmaps then use a deterministic **template** (the interface labels them as such).
For **live LLM roadmaps**, create a `.env` file (copy `.env.example`) and add a free key from <https://console.groq.com/keys>:

```
GROQ_API_KEY=your_key_here
GITHUB_TOKEN=optional_token_here
```

Then run `python interface/api_server.py`. The roadmap model is `openai/gpt-oss-120b` served through Groq.
A first Streamlit prototype is kept in `interface/app.py` (single LLM call, no locator or critic; not evaluated in the paper).

## Reproduce the paper's numbers (one command)

```bash
python run_all_checks.py          # about 2 minutes, no key needed
python run_all_checks.py --llm    # also runs the live roadmap hallucination test (needs GROQ_API_KEY, 15-30 min)
```

It runs the tests, the ranking tables, the locator, the ground-truth checks and the explanation audit, compares each
result with the number printed in the paper (`OK` / `DIFF` / `FAIL`) and writes `data/final_results_report.md`.
Individual commands are listed in [`RUNBOOK.md`](RUNBOOK.md).

## Repository map

```
agents/        six agents + roadmap hallucination evaluation
graph/         data collection and dependency-graph scripts (see graph/README.md)
scoring/       features, model, baselines, evaluation scripts (see scoring/README.md)
llm/           roadmap prompts, Groq client, output validators
interface/     Flask API, web UI, Streamlit prototype, feedback and study analysis
shared/        data schemas and the 23-skill taxonomy (schemas.md)
tests/         74 automated tests
data/          datasets, ranked issues, evaluation outputs (see below)
RUNBOOK.md     every command, step by step
STUDY_PROTOCOL.md   protocol for the tester study
CHANGES.md     change log
```

## Data

* `data/issues.csv` - 9,000 issues (1,631 open, 7,369 closed) from nine repositories, collected through the GitHub REST API.
  A secret-detection step removes credentials found in issue text.
* `data/ground_truth.csv` - for closed issues, the resolving pull request and whether its author is first-time **within our sample**.
* `data/ranked_issues.json` - 424 open issues scored by the model; this is what the app shows.
* `data/gt_audit_sheet.csv` - a human audit sample of the ground truth (columns `human_pr_correct`, `human_first_time`).
* Rebuilding the data from scratch needs a GitHub token and clones of the nine repositories (large, optional): see `graph/README.md`.

## Limitations (also stated in the paper)

* The newcomer label is a **proxy** ("first-time within our sample window"); a small human audit found it only fairly reliable.
* A plain **newest-first** ordering beats the model at the very top of the list; the model is better over the whole ranking.
* Dependency **centrality did not improve ranking**; the dependency graph is used for locating files.
* Roadmap hallucination was measured on a small sample and checks **file names only**, not whether the steps are correct.
* No large user study yet; `STUDY_PROTOCOL.md` describes the tester study.

## Authors

Manasa Chandupatla, Surisetty Maruthi Ram Prakash, Swargam Mani Mardhav, Srikar Prasad Terala.
Department of Artificial Intelligence and Machine Learning, Malla Reddy University, Hyderabad, India.

## License

See `LICENSE` (add one before publishing; for example MIT).
