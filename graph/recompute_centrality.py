"""
recompute_centrality.py — re-derive `centrality_of_affected_files` in
data/issues.csv from data/graph_metrics.csv, with NO GitHub API calls.

WHY: enrich_issue_links.py computed centrality once, at enrichment time. When
the dependency graph for a repo is rebuilt (as happened for express/helm/vue
after the absolute-path bug fix in build_dependency_graph_multilang.py), the
stored centrality values go stale. `affected_files` are already stored in
issues.csv, so we can recompute offline with the exact same rule:

    centrality = max(betweenness of each affected file that is in the graph,
                     0.0 for files not in the graph)

Rows whose affected_files is the NONE_FOUND sentinel are left untouched.

Usage (from graph/):
    python recompute_centrality.py                      # all repos
    python recompute_centrality.py --only helm/helm,vuejs/core
"""

import argparse
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
NOT_FOUND = "NONE_FOUND"


def recompute(only: set | None = None) -> pd.DataFrame:
    issues = pd.read_csv(DATA / "issues.csv", dtype=str, keep_default_na=False)
    gm = pd.read_csv(DATA / "graph_metrics.csv")
    gm["file_path"] = gm["file_path"].str.replace("\\", "/", regex=False)
    index = {repo: dict(zip(g.file_path, g.betweenness)) for repo, g in gm.groupby("repo_name")}

    changed = 0
    for i, row in issues.iterrows():
        if only and row["repo_name"] not in only:
            continue
        af = row["affected_files"]
        if af in ("", NOT_FOUND):
            continue
        repo_idx = index.get(row["repo_name"], {})
        scores = [repo_idx.get(f.strip(), 0.0) for f in af.split(";") if f.strip()]
        new = str(round(max(scores) if scores else 0.0, 6))
        if new != row["centrality_of_affected_files"]:
            issues.at[i, "centrality_of_affected_files"] = new
            changed += 1
    issues.to_csv(DATA / "issues.csv", index=False)
    print(f"Updated centrality on {changed} rows.")
    return issues


def coverage_report(issues: pd.DataFrame) -> pd.DataFrame:
    """Share of issues-with-affected-files whose centrality is > 0 — i.e.
    where the centrality feature actually carries signal."""
    has = issues[~issues["affected_files"].isin(["", NOT_FOUND])].copy()
    has["c"] = pd.to_numeric(has["centrality_of_affected_files"], errors="coerce").fillna(0)
    rep = has.groupby("repo_name").agg(issues_with_files=("c", "size"),
                                       centrality_gt0=("c", lambda s: int((s > 0).sum())))
    rep["coverage_pct"] = (100 * rep.centrality_gt0 / rep.issues_with_files).round(1)
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    only = {r for r in ap.parse_args().only.split(",") if r}
    print(coverage_report(recompute(only)).to_string())
