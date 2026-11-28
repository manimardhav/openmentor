"""
suitability_model.py — the DEPLOYED ranking model.

Predicts P(an issue gets resolved by a first-time contributor) from CREATION-TIME CONTENT
features only (content_features.py), so training, offline evaluation and serving use the
same inputs. Offline evidence (evaluate_paper.py, leave-one-repo-out, 9 repos, 7,105
closed issues): precision@50 = 0.284 [0.236, 0.324] vs 0.167 for random ranking (1.7x).

Why logistic regression and not a bigger model? (interview answer)
  * small, noisy proxy labels + only 10 interpretable features -> a linear model is hard
    to overfit and we can DERIVE EXACT explanations from it (coefficient x standardized
    value), so every explanation shown to a user is faithful to the model by construction;
  * leave-one-repo-out generalisation is the target, and simple models transfer better;
  * the evaluation compares against a time-to-close proxy, a centrality-based model and
    simple heuristics, so the choice is evidence-based, not assumed.

`difficulty_score` shown in the UI is defined as 1 - (within-repo percentile of P): the
issues the model thinks a newcomer is MOST likely to resolve are "easiest".
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from content_features import content_feature_row, CONTENT_COLUMNS
from ground_truth_loader import load_ground_truth

# human wording for each feature when it pushes the score up / down
PHRASES = {
    "text_length":              ("a detailed description", "a very short description"),
    "first_contribution_label": ("a newcomer-friendly label", "no newcomer-friendly label"),
    "has_code_block":           ("a code sample to start from", "no code sample"),
    "has_traceback":            ("an error trace pointing at the problem", "no error trace"),
    "is_doc":                   ("being a documentation task", "not being a documentation task"),
    "is_enhancement":           ("being a feature request", "not being a feature request"),
    "is_bug":                   ("being a bug report", "not being a bug report"),
    "n_labels":                 ("clear triage labels", "few labels"),
    "n_urls":                   ("linked references", "few linked references"),
    "mentioned_paths":          ("naming specific files", "naming no specific files"),
}


class SuitabilityModel:
    def __init__(self):
        self.pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        self.cols = CONTENT_COLUMNS

    def fit(self, issues: list) -> "SuitabilityModel":
        gt = load_ground_truth()[["unique_id", "resolved_by_newcomer"]].dropna()
        label = {u: (v is True or v == True) for u, v in zip(gt.unique_id, gt.resolved_by_newcomer)}  # noqa: E712
        rows = [(content_feature_row(i), label[i["id"]]) for i in issues if i["id"] in label]
        X = pd.DataFrame([r for r, _ in rows])[self.cols].values
        y = np.array([l for _, l in rows], dtype=int)
        self.pipe.fit(X, y)
        self.n_train, self.base_rate = len(y), float(y.mean())
        return self

    def features(self, issues: list) -> pd.DataFrame:
        return pd.DataFrame([content_feature_row(i) for i in issues])[self.cols]

    def predict(self, issues: list) -> np.ndarray:
        return self.pipe.predict_proba(self.features(issues).values)[:, 1]

    def drivers(self, issues: list, top: int = 2) -> list[dict]:
        """Exact per-issue contributions: coefficient x standardized feature value, in the
        model's own log-odds units. Returns, per issue, the strongest positive and negative
        drivers (|contribution| > 0.05) in plain words."""
        scaler, lr = self.pipe.named_steps["standardscaler"], self.pipe.named_steps["logisticregression"]
        Z = scaler.transform(self.features(issues).values) * lr.coef_[0]
        out = []
        for z in Z:
            order = np.argsort(-np.abs(z))
            up, down = [], []
            for j in order:
                f = self.cols[j]
                if abs(z[j]) < 0.05:
                    break
                (up if z[j] > 0 else down).append({"feature": f, "effect": round(float(z[j]), 2),
                                                   "text": PHRASES[f][0] if z[j] > 0 else PHRASES[f][1]})
            out.append({"raises": up[:top], "lowers": down[:top]})
        return out


def within_group_percentile(values: np.ndarray, groups: list) -> np.ndarray:
    s = pd.Series(values)
    return s.groupby(pd.Series(groups)).rank(pct=True, method="average").to_numpy()
