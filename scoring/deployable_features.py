"""
deployable_features.py — the "centrality predicted from text" variant, used ONLY by the
offline ablation in evaluate_paper.py (a documented NEGATIVE result: 0.87x random).

These features exist when an issue is opened (unlike the resolving-PR centrality in
features.py), so they are the honest way to test whether graph centrality can help rank
OPEN issues. They did not help, so the deployed model (suitability_model.py) does not use them.
"""
import pandas as pd

from file_locator import predicted_centrality, mentioned_paths


def build_deployable_dataframe(issues: list) -> pd.DataFrame:
    return pd.DataFrame([{
        "centrality_dep": predicted_centrality(i.get("repo_name", ""), i.get("title", ""), i.get("body", "")),
        "mentioned_paths_dep": mentioned_paths(i.get("body", "")),
    } for i in issues])
