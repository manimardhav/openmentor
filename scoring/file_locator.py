"""
file_locator.py — predicts WHICH FILES an issue will touch, from its text alone.

WHY THIS EXISTS (the key methodological fix)
--------------------------------------------
The difficulty model originally used `centrality` and `referenced_files`,
both derived from the PR that RESOLVED an issue. An open issue has no such PR,
so both were 0 for 100% of open issues at recommendation time (train/serve
skew + outcome leakage in the retrospective evaluation).

This module closes that gap. It builds, per repository, a TF-IDF index over
the tokens of every source-file path in the dependency graph, then ranks files
by cosine similarity to the issue's title+body. The top-k predicted files give:
    predicted_centrality   = max betweenness among the top-k predicted files
    mentioned_paths        = how many file-like paths the issue text itself names
Both exist the moment an issue is opened, for open AND closed issues, so the
SAME feature definition is used in training, evaluation and serving.

Interview framing: "why path tokens and not embeddings or file contents?"
  * reproducible from graph_metrics.csv alone (no repo clone needed at serve time)
  * transparent: the user can see WHICH tokens matched (we return them)
  * a measured baseline (see evaluate_locator.py) rather than an assumption.
"""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

DATA = Path(__file__).resolve().parent.parent / "data"

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SPLIT = re.compile(r"[^A-Za-z0-9]+")
_STOP = {"py", "js", "ts", "tsx", "jsx", "go", "init", "index", "src", "lib", "mod", "cmd", "pkg", "packages", "test", "tests"}
_FILE_LIKE = re.compile(r"[\w./-]+\.(?:py|pyx|js|jsx|ts|tsx|go|rb|java|c|h|cpp|hpp|rs|php|cs|kt)\b")


def tokenize(text: str) -> list[str]:
    """Splits snake_case, kebab-case, dotted.paths and camelCase into lowercase words."""
    toks = []
    for part in _SPLIT.split(_CAMEL.sub(" ", text or "")):
        p = part.lower()
        if len(p) >= 3 and p not in _STOP and not p.isdigit():
            toks.append(p)
    return toks


_TEST_FILE = re.compile(r"(?:^|/)(?:test_[^/]*|[^/]*_test\.(?:go|py)|[^/]*\.(?:test|spec)\.[jt]sx?|conftest\.py)$")


class RepoIndex:
    def __init__(self, files: pd.DataFrame):
        # test files are never "the place to start fixing"; keep them out of predictions
        files = files[~files["file_path"].str.contains(_TEST_FILE)]
        self.files = files.reset_index(drop=True)
        self.paths = self.files["file_path"].tolist()
        self.betweenness = self.files["betweenness"].to_numpy(dtype=float)
        self.vec = TfidfVectorizer(analyzer=tokenize, sublinear_tf=True)
        self.matrix = self.vec.fit_transform(self.paths)

    def predict(self, text: str, k: int = 3) -> list[dict]:
        q = self.vec.transform([text or ""])
        if q.nnz == 0:
            return []
        sims = (self.matrix @ q.T).toarray().ravel()
        order = np.argsort(-sims, kind="stable")[:k]
        q_tokens = set(tokenize(text))
        out = []
        for i in order:
            if sims[i] <= 0:
                break
            matched = sorted(q_tokens & set(tokenize(self.paths[i])))
            out.append({
                "file": self.paths[i],
                "score": round(float(sims[i]), 3),
                "betweenness": round(float(self.betweenness[i]), 5),
                "matched_terms": matched[:6],
            })
        return out


@lru_cache(maxsize=1)
def _indices() -> dict:
    gm = pd.read_csv(DATA / "graph_metrics.csv")
    gm["file_path"] = gm["file_path"].str.replace("\\", "/", regex=False)
    return {repo: RepoIndex(g) for repo, g in gm.groupby("repo_name")}


def predict_files(repo: str, title: str, body: str, k: int = 3) -> list[dict]:
    idx = _indices().get(repo)
    if idx is None:
        return []
    # the title is the strongest signal: repeat it so it outweighs boilerplate in the body
    return idx.predict(f"{title} {title} {(body or '')[:1500]}", k=k)


def predicted_centrality(repo: str, title: str, body: str, k: int = 3, cap: float = 0.05) -> float:
    """Normalised [0,1] like features.centrality_feature (same cap)."""
    preds = predict_files(repo, title, body, k)
    if not preds:
        return 0.0
    return min(max(p["betweenness"] for p in preds), cap) / cap


def mentioned_paths(text: str, cap: int = 10) -> float:
    """Distinct file-like paths the issue text itself names, normalised to [0,1]."""
    return min(len(set(_FILE_LIKE.findall(text or ""))), cap) / cap
