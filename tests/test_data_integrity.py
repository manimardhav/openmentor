"""
Data-integrity regression tests.

These exist because of a real bug: GitHub issue numbers are only unique
WITHIN a repo (977 of 9,000 rows collide across the 9 repos). Code that keyed
on the bare number silently attached huggingface/datasets issue text to
networkx ids in ranked_issues.json. Every test here would have caught it.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def issues():
    return pd.read_csv(DATA / "issues.csv", low_memory=False)


@pytest.fixture(scope="module")
def ranked():
    path = DATA / "ranked_issues.json"
    if not path.exists():
        pytest.skip("ranked_issues.json not generated yet (run llm/run_pipeline.py)")
    return json.loads(path.read_text())


def test_unique_id_is_actually_unique(issues):
    assert not issues["unique_id"].duplicated().any()


def test_unique_id_matches_repo_and_number(issues):
    expected = issues["repo_name"] + "#" + issues["issue_id"].astype(str)
    assert (issues["unique_id"] == expected).all()


def test_ranked_ids_unique(ranked):
    ids = [r["issue_id"] for r in ranked]
    assert len(ids) == len(set(ids))


def test_ranked_issue_matches_source_row(issues, ranked):
    """THE regression test: the title/repo stored for every ranked issue must
    equal the row in issues.csv with the same unique_id."""
    by_uid = issues.set_index("unique_id")
    bad = []
    for r in ranked:
        row = by_uid.loc[r["issue_id"]]
        if row["repo_name"] != r["repo_name"] or str(row["title"]).strip()[:40] != r["title"].strip()[:40]:
            bad.append(r["issue_id"])
    assert not bad, f"{len(bad)} ranked issues don't match their source row, e.g. {bad[:3]}"


def test_ranked_covers_every_repo_with_open_issues(issues, ranked):
    open_repos = set(issues.loc[issues["state"] == "open", "repo_name"])
    assert open_repos <= {r["repo_name"] for r in ranked}


def test_ground_truth_ids_exist_in_issues(issues):
    gt = pd.read_csv(DATA / "ground_truth.csv", low_memory=False)
    assert set(gt["unique_id"]) <= set(issues["unique_id"])


def test_every_repo_has_dependency_edges():
    """express/helm/vue once had 0 edges (absolute-vs-relative path bug)."""
    edges = pd.read_csv(DATA / "graph_edges.csv")
    for repo in pd.read_csv(DATA / "graph_metrics.csv")["repo_name"].unique():
        assert (edges["repo_name"] == repo).sum() > 0, f"no dependency edges for {repo}"


def test_centrality_has_signal_in_every_repo(issues):
    has_files = issues[~issues["affected_files"].isin(["NONE_FOUND"]) & issues["affected_files"].notna()].copy()
    has_files["c"] = pd.to_numeric(has_files["centrality_of_affected_files"], errors="coerce").fillna(0)
    share = has_files.groupby("repo_name")["c"].apply(lambda s: (s > 0).mean())
    assert (share > 0.2).all(), f"repos with ~dead centrality: {share[share <= 0.2].to_dict()}"
