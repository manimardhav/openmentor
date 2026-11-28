# OpenMentor RUNBOOK

## 0. THE FINAL CHECK: one command (start here)
Always work in a FRESH folder: delete any old `openmentor_complete_fixed` folder, unzip the newest zip, then:
```bash
cd openmentor_complete_fixed          # the folder that contains README.md
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                  # then paste your keys into .env (section 1)
ls scoring/paper_metrics.py run_all_checks.py     # both must exist; if not, you are in an OLD folder
python run_all_checks.py              # ~2 min, no key needed -> data/final_results_report.md
python run_all_checks.py --llm        # + live roadmap hallucination test (needs GROQ_API_KEY, 15-30 min)
```
Expected: `74 passed` and every line `[OK]`. A line marked `[DIFF]` or `[FAIL]` means the paper and the code disagree:
do NOT edit numbers by hand, send `data/final_results_report.md` to your assistant.
The one manual item is the human ground-truth audit (section 4).

# OpenMentor — Runbook (everything to run, check, validate and push)

Run every command from the project root unless a `cd` is shown. Windows users: use Git Bash or
replace `source venv/bin/activate` with `venv\Scripts\activate`.

## 0. The picture in one minute

| Layer | What it does | Where |
|---|---|---|
| Data | 9 repos × 1000 issues, graphs, ground truth | `data/*.csv`, `graph/` |
| Ranking model | P(first-time contributor resolves the issue) from content features | `scoring/suitability_model.py` |
| Agents | Profile → Matcher → Locator → Explainer → Roadmap ⇄ Critic | `agents/pipeline.py` |
| Web app | Skills, issues, likely files, roadmap, trace, evidence tab, feedback | `interface/` |
| Evidence | Ranking eval, locator eval, hallucination eval, ground-truth audit, tag audit | `scoring/`, `agents/` |
| Study | 5 testers × 2 rounds, analysis script | `STUDY_PROTOCOL.md`, `interface/analyze_study.py` |

> **Which zip?** `openmentor_complete_fixed.zip` is a COMPLETE, standalone project (it already includes Member 1's
> branch work and all of mine). Unzip it anywhere and follow section 1. You do NOT need the git steps in
> section 7 to run it — those are only for pushing to GitHub.

## 1. Setup (once)

```bash
python3 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                # Windows: copy .env.example .env
```
Now open the new `.env` file in any text editor (it sits next to README.md; it is hidden on Mac/Linux:
`ls -a` shows it) and paste your keys after the `=` signs. No spaces, no quotes:

```
GROQ_API_KEY=gsk_your_real_key_here
GITHUB_TOKEN=ghp_your_real_token_here
```
* `GROQ_API_KEY` : free at https://console.groq.com/keys . Needed for LIVE LLM roadmaps and the roadmap hallucination test.
* `GITHUB_TOKEN` : GitHub > Settings > Developer settings > Personal access tokens. Optional (avoids rate limits).
* `.env` is git-ignored. Never commit it, paste it in chat, or put it in the paper or zip you share.
* No keys? Everything still runs with `OPENMENTOR_OFFLINE=1` (template roadmaps instead of LLM roadmaps).

## 2. Run the app

```bash
python preflight.py                         # must show no FAIL (tests Groq, GitHub, data, port)
python interface/api_server.py              # open http://localhost:5001
OPENMENTOR_OFFLINE=1 python interface/api_server.py     # fallback: template roadmaps, no LLM
OPENMENTOR_HOST=0.0.0.0 python interface/api_server.py  # friends on the same Wi-Fi: http://<your-ip>:5001
```
(Find your IP: `ipconfig` on Windows, `ifconfig | grep inet` on Mac/Linux.) All feedback is saved on the
machine running the server: `data/tester_feedback.jsonl`.

## 3. Validation commands

| What you are checking | Command | Pass looks like |
|---|---|---|
| Whole code base | `pytest -q tests` | `63 passed, 1 skipped` (or more) |
| Data integrity (ids, repos, graph edges, centrality) | `pytest -q tests/test_data_integrity.py` | all pass |
| **Ranking quality** (leave-one-repo-out, CIs, baselines) | `cd scoring && python evaluate_paper.py` | writes `data/eval_results.md`; DEPLOYED row ≈ 0.30 / 0.32 / 0.28 at P@10/20/50 |
| **File locator accuracy** | `cd scoring && python evaluate_locator.py` | file-hit@3 ≈ 0.46 vs ≈ 0.03 random |
| **Explanation faithfulness** (no key needed) | `python agents/evaluate_hallucination.py --part A` | `1272 faithful, 0 with a problem` |
| **Roadmap hallucination** (needs Groq; 3 conditions) | `python agents/evaluate_hallucination.py --part B --n 30` | table: ungrounded vs grounded vs grounded+Critic |
| **Ground truth, automated** | `cd scoring && python audit_ground_truth.py` | `AUTOMATED CHECKS: ALL PASS` |
| **Ground truth, human audit** | see section 4 | kappa and PR-link precision |
| **Skill-tag precision** | `cd scoring && python spot_check_tags.py --n 5 > ../data/tag_audit.csv` | fill `correct` 1/0, then average |
| Live agent pipeline on 3 repos | `python preflight.py` | `[PASS] live agent pipeline` |
| Study results | `python interface/analyze_study.py` | per-round table in `data/study_results.md` |

Rebuild the data only if you changed the graph or scoring code:
```bash
python graph/build_dependency_graph_multilang.py --only helm/helm,vuejs/core,expressjs/express   # needs graph/clones/
python graph/recompute_centrality.py
python llm/run_pipeline.py          # regenerates data/ranked_issues.json (the app reads this)
```

## 4. Ground-truth human audit (2 people, ~1 hour)

```bash
cd scoring && python audit_ground_truth.py --sample 60     # writes data/gt_audit_sheet.csv
```
Each person copies the sheet, opens `issue_url` and `pr_url` per row, and fills `human_pr_correct`
(is this PR really the fix?) and `human_first_time` (was the author new to THAT repo then?). 1 / 0 / blank if unsure.
```bash
python audit_ground_truth.py --score ../data/gt_audit_sheet_personA.csv
```
Report PR-link precision, accuracy/precision/recall and Cohen's kappa of the newcomer label. If kappa < 0.4,
soften every claim that depends on the label and say so in Limitations.

## 5. Tester study (tonight)

Follow `STUDY_PROTOCOL.md`: 5 testers named T1–T5, Round 1 (2 issues each) → fix 2–3 confusions → Round 2
(different issues). Then `python interface/analyze_study.py`. Do not write "significant" (n = 5).
Back up the log: `cp data/tester_feedback.jsonl data/tester_feedback_backup_$(date +%F).jsonl`.

## 6. "Is everything up to date?" checklist

- [ ] `git fetch origin && git log --oneline origin/main..origin/scoring-member1` shows nothing new that you have not merged
- [ ] `pytest -q tests` green
- [ ] `python preflight.py` has no FAIL
- [ ] `data/ranked_issues.json` regenerated after any scoring change (`python llm/run_pipeline.py`)
- [ ] `.env` is NOT in `git status`
- [ ] README / CHANGES.md describe what the code does

## 7. Git: merge Member 1's branch + this work, then push

**Why not just push the zip to main?** Member 1 already pushed `scoring-member1` (unique_id migration, leakage-aware
evaluation, path fixes, "needs Member 2 review"). Overwriting main with files from the old zip would
discard or conflict with that work. So: start from his branch, add this work on top, review by Pull Request.

```bash
cp -r openmentor openmentor_backup            # safety copy of your folder (includes uncommitted edits)
cd openmentor
git fetch origin
git checkout -f -b integration/week4-8 origin/scoring-member1     # his branch already contains main
unzip -o ../openmentor_complete.zip -d .      # overlay onto the checked-out branch (the zip has no .git)
git rm --cached data/explanation_log.jsonl    # runtime log must not be tracked
git add -A
git status                                     # CHECK: no .env, no tester_feedback, no graph/clones
pytest -q tests                                # must pass before you commit
git commit -m "Agents, locator, suitability model, evaluation + audit tooling; integrate scoring-member1"
git push -u origin integration/week4-8
```
Then on GitHub: **Compare & pull request** → base `main`, compare `integration/week4-8`. Ask Member 1
(Srikar) and Member 3 (Ram) to review: his commits appear in the PR. After they approve → **Merge**.
(Prefer "Create a merge commit" so his authorship is preserved.)

Direct to main instead (only if the team agrees, no review):
```bash
git checkout main && git pull origin main
git merge --no-ff integration/week4-8 -m "Merge week 4-8 completion"
git push origin main
```
Never `git push --force` to main.

**Friends checking the output:**
```bash
git clone https://github.com/manimardhav/openmentor.git && cd openmentor
git checkout integration/week4-8          # or main after the merge
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt
OPENMENTOR_OFFLINE=1 python interface/api_server.py     # works without any API key
```
Share the Groq key privately (never in git); each person can also use their own free Groq key in `.env`.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| Roadmap shows "template (LLM unavailable)" | `.env` key missing/wrong or no internet: run `python preflight.py` |
| Blank issue list | no skills ticked: use *Fill my skills automatically* or tick one |
| Profile import says "rate limit" | add `GITHUB_TOKEN` to `.env`, or describe yourself in the text box |
| `ModuleNotFoundError` | `pip install -r requirements.txt` inside the venv |
| Port 5001 busy | stop the old server, or `OPENMENTOR_PORT=5002 python interface/api_server.py` |
| `ranked_issues.json` looks old | `python llm/run_pipeline.py` |

## Paper metrics
```bash
cd scoring && python paper_metrics.py   # -> data/paper_metrics.md (Tables III-IV, Fig. 3)
```
