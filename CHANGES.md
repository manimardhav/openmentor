# Changes made in the Week 4-8 completion pass

> **Integration note.** This work is built ON TOP OF `origin/scoring-member1` (Member 1's unique_id migration,
> leakage-aware evaluation, loader/path fixes). His versions of `issue_loader`, `features`, `ground_truth_loader`,
> `baselines`, `graph_metrics_loader`, etc. are kept unchanged. Where we overlapped (`skill_matching.py`,
> `llm/run_pipeline.py`) his file was extended, not replaced: new skills were added to BOTH
> `shared/skill_taxonomy.json` and `SKILL_KEYWORDS`; `run_pipeline.py` keeps his anchored paths and no-chdir
> structure, with the scoring step and output record updated. Member 1's commit "needs Member 2 review" —
> review `llm/run_pipeline.py` in the PR.

| Area | Change | Why |
|---|---|---|
| graph/build_dependency_graph_multilang.py | Absolute repo root; Go imports resolved via go.mod; `@vue/*` workspace aliases; `--only` merge mode; ignore-dir check relative to repo | express/helm/vue had **0 edges** (relative-vs-absolute path bug) |
| graph/language_config.py | Ignore `__tests__`, `__mocks__`, `testdata` | keep test files out of the graph |
| graph/recompute_centrality.py (new) | Recompute `centrality_of_affected_files` offline | centrality was 0 for 3 repos |
| data/graph_*.csv, data/issues.csv | Regenerated for express/helm/vue | see above |
| scoring/issue_loader.py | `id` = `unique_id` (`repo#number`), adds `repo_name`, `number` | numeric ids collide across repos (977/9000) |
| scoring/ground_truth_loader.py, baselines.py | Use `unique_id` | relevant sets were built on colliding ids |
| llm/run_pipeline.py | Removed id->repo dict (the mislabel bug); 3rd confidence tier folded into "exploratory" | 50 datasets issues were labelled networkx |
| scoring/skill_matching.py | +6 evidence-based tags | tag coverage 59% -> 86% (weak repos 27-42% -> 74-95%) |
| scoring/evaluate_paper.py (new) | OOF / leave-one-repo-out evaluation, macro P@k, bootstrap CI, lift | old ablation (k<=5, in-sample) is not paper-grade |
| scoring/spot_check_tags.py (new) | Manual tag-precision audit sheet | coverage != precision |
| interface/analyze_study.py (new) | Round1 vs Round2 table, paired deltas, exact sign-flip test | paper Results |
| tests/test_data_integrity.py (new) | 8 regression tests | would have caught every bug above |
| .gitignore | Un-ignore ranked_issues.json; ignore tester_feedback.jsonl | teammates never received the ranked file |

## Round 2: agents, locator, new ranking model

| Area | Change | Evidence |
|---|---|---|
| agents/pipeline.py (new) | Profile, Matcher, Locator, Explainer, Roadmap, Critic agents + Orchestrator with trace | tests/test_agents.py (incl. mocked-LLM revision loop) |
| scoring/file_locator.py, evaluate_locator.py (new) | Predict files from issue text (TF-IDF over file-path tokens, test files excluded) | file-hit@3 45.9% vs 2.6% random (2,067 closed issues) |
| scoring/content_features.py, suitability_model.py (new) | Deployed model: content features -> P(newcomer resolves), exact per-issue explanations | LORO P@50 0.284 [0.236,0.324] vs 0.167 random |
| scoring/features.py, train_difficulty_model.py | `mode` = oracle / deployable / creation | removes train/serve skew |
| llm/run_pipeline.py | Deployed model; `likely_files`, `suitability_drivers`; real issue age; confidence = property of the issue | |
| interface/api_server.py, explanations.py, web/index.html | Agent roadmap endpoint with trace, `/api/profile`, `/api/evidence`; profile import, likely-file chips, Critic badge, trace, Evidence tab | 13/13 jsdom UI checks |
| preflight.py (new) | Pre-session check incl. LIVE Groq/GitHub paths | run on your machine |

Negative results kept in the Evidence tab on purpose: predicted-file centrality (0.87x random) and the
time-to-close proxy (about 1.0-1.3x) did not help.

## Known limitations (state these in the paper)
1. The retrospective "oracle" features (centrality / file count of the resolving PR) exist only for closed
   issues, so they appear in the ablation table only; the DEPLOYED model never uses them. Centrality
   *predicted* from text did not improve ranking.
2. Ground truth `resolved_by_newcomer` is a PROXY for newcomer-suitability; 264 closed issues have unknown
   status and are excluded; only 53/7,369 closed issues carry a GFI label.
3. Locator accuracy is measured on closed issues whose fix touched a non-test file in the HEAD dependency
   graph (renamed/deleted files are invisible). Express has only 7 source files.
4. Skill taxonomy is keyword-based: coverage 86%, PRECISION unmeasured (use scoring/spot_check_tags.py).
5. Experience level inferred from GitHub is a rough heuristic, shown as editable.
6. Live Groq and GitHub paths were NOT testable in the development sandbox: run preflight.py.
7. Tester study: n=5, convenience sample, two rounds; no significance claims possible.
8. Only the 1,000 most recent issues per repo were collected; "newest-first" is a strong baseline for that reason.

## Fix pass (Nov 2026)
- llm/config.py + llm/groq_client.py: GROQ_API_KEY optional at import, so `OPENMENTOR_OFFLINE=1` really works with no key (it crashed before, contradicting this RUNBOOK). A live roadmap with no key now raises a clear LLMCallError and falls back to the template.
- Added `.env.example`.
- interface/web/index.html: long unbroken text (code, URLs) now wraps instead of stretching the issue card.
- agents/pipeline.py + interface/web/index.html: roadmap is now 6-8 steps in 3 phases (claim + set up / issue-specific fix / respond to review); the Critic still judges only the 3-5 issue-specific steps. +2 tests (71 total).
- agents/evaluate_hallucination.py: `--sleep` (default 5 s) to avoid Groq 429 errors, `--resume`, checkpoint after every issue, Ctrl-C summarises what finished, Part A section is kept when running `--part B`.

## Reproducibility (Nov 2026)
- scoring/paper_metrics.py (NEW): reproduces the AUC / precision tables and bootstrap CIs of the paper (Tables III-IV, Fig. 3) -> data/paper_metrics.md. Earlier these came from an ad-hoc script not in the repo, and several baseline rows (oldest-first, 5-feature proxy, newest-first AUC) were stale; the paper now matches this script and data/eval_results.md.

## Profile box fix (Nov 2026)
- The profile text box used the ISSUE-text tagger, so natural phrases ("plotting", "networkx", "pandas", "Cpython") matched nothing and the box appeared useless. New `scoring/skill_matching.tag_profile_skills` + `PROFILE_ALIASES` map how people describe themselves to the same 23 skills; ProfileAgent uses it.
- Enter key in the profile fields applies the profile; clearer wording and a hint when nothing matches.
- GitHub lookup: uses certifi's CA bundle (fixes `URLError` / SSL failures on python.org macOS builds) and reports the real reason.
- +3 tests (74 total).

## One-command verification (Nov 2026)
- run_all_checks.py (NEW): runs tests, evaluate_paper, paper_metrics, locator, ground-truth checks and explanation faithfulness, compares each with the paper's numbers (OK/DIFF/FAIL) and writes data/final_results_report.md. `--llm` adds the live roadmap hallucination test.
