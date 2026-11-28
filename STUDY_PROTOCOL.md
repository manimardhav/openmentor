# OpenMentor tester study — protocol (5 testers, 2 rounds)

**Goal:** formative usability evidence (is the shortlist relevant, is the explanation
clear, is the roadmap useful), not statistical proof. State this in the paper.

## Before you start
1. `python interface/api_server.py`, open the web UI. Do a dry run yourself first.
2. Use pseudonymous tester names (T1..T5) in the form; keep the name->person map OFF the repo.
3. Tell testers what is logged (ratings, comments, time spent) and get verbal/written consent.
4. Recruit a MIX, otherwise the result only describes classmates: aim for >=2 who have
   never contributed to open source and, if possible, 1 real maintainer/contributor + your mentor.

## Round 1 (≈20 min per tester)
1. Tester picks 2-4 skills they genuinely have and an experience level.
2. They browse the shortlist and open **2 issues** of their choice (the UI logs `issue_opened`).
3. For each: read explanation, click "Generate roadmap", then fill the feedback form
   (Round = 1). Ask for an honest estimate of how long they'd need to attempt it.
4. 5-minute debrief: what confused you? Write it down verbatim.

## Between rounds (same day is fine, but do it deliberately)
Fix the top 2-3 confusions from the debrief. **Write down exactly what you changed** (this goes
in the paper), and do not tune anything else, otherwise before/after is not interpretable.

## Round 2
Same 5 testers, **different issues than Round 1** (learning effect), Round = 2. Same form.

## Run the analysis
`python interface/analyze_study.py` -> `data/study_results.md`.

## How to report it honestly
* Name the metric "**engagement time**" (open issue -> submit feedback). It is NOT time-to-first-PR.
* n=5 paired: the smallest attainable exact p-value is 0.0625, so never write "significant".
  Report means, per-tester deltas and the direction/consistency (e.g. "4 of 5 testers rated
  clarity higher in Round 2").
* Report that testers are a convenience sample and (if so) know the authors.
* Do not drop or re-run "bad" sessions; report all of them.
