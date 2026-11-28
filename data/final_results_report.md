# OpenMentor final results report

```
[OK  ] automated tests -- 74 passed (42s)
[OK  ] deployed precision@10/20/50 -- found 0.300/0.322/0.284; paper 0.300/0.322/0.284
[OK  ] newest-first precision@10 -- found 0.322; paper 0.322
[OK  ] Table III: Deployed model (LORO) -- P@5/10/20 Hit@5 AUC CI = 0.378 0.300 0.322 0.889 0.640 0.620 0.657
[OK  ] Table III: Time-to-close proxy -- P@5/10/20 Hit@5 AUC CI = 0.333 0.233 0.206 0.778 0.633 0.617 0.651
[OK  ] Table III: Text length + label -- P@5/10/20 Hit@5 AUC CI = 0.289 0.267 0.217 0.778 0.473 0.453 0.495
[OK  ] Table III: GFI label -- P@5/10/20 Hit@5 AUC CI = 0.089 0.122 0.128 0.333 0.515 0.493 0.540
[OK  ] Table III: Newest first -- P@5/10/20 Hit@5 AUC CI = 0.467 0.322 0.250 1.000 0.512 0.487 0.538
[OK  ] Table III: Oldest first -- P@5/10/20 Hit@5 AUC CI = 0.089 0.144 0.128 0.333 0.488 0.467 0.510
[OK  ] locator file-hit@3 vs random -- found 0.459 vs 0.026; paper 0.459 vs 0.026 (n=2067)
[OK  ] ground-truth automated checks -- ALL PASS
[OK  ] newcomer-resolved / known -- found 1158/7105; paper 1158/7105
[OK  ] explanation faithfulness -- 1272/1272 faithful
[SKIP] roadmap hallucination (Part B) -- run with --llm to measure it
[SKIP] ground-truth human audit -- manual: fill data/gt_audit_sheet.csv then run: cd scoring && python audit_ground_truth.py --score ../data/gt_audit_sheet.csv

Summary: 13 OK, 2 skipped, 0 problem(s) -- everything that can be checked automatically matches the paper.
```
