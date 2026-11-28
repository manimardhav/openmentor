# Hallucination and faithfulness evaluation

## A. Explanation faithfulness (deterministic)

1272 explanations generated (424 issues × 3 skill profiles); **1272 faithful, 0 with a problem** (100.0% faithful).

## B. Roadmap file-reference hallucination

Issues evaluated: 33 of 33 sampled (0 skipped on errors)

| Condition | Issues with >=1 hallucinated file [95% CI] | Hallucinated / total file refs |
|---|---|---|
| 1. Ungrounded prompt | 31/33 = 0.94 [0.80, 0.98] | 84/172 = 0.49 |
| 2. Grounded prompt, first draft | 15/33 = 0.45 [0.30, 0.62] | 16/79 = 0.20 |
| 3. Grounded + Critic revision (shipped) | 2/33 = 0.06 [0.02, 0.20] | 2/64 = 0.03 |

Roadmaps needing >=1 Critic revision: 15/33

A hallucinated file is one named in the roadmap that is not in the issue text, not in the Locator's candidates and not a real repository file (the CriticAgent's rule). Per-issue details: `data/hallucination_details.json`. Intervals are wide at this sample size: report them, don't round them away.
