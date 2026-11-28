"""
evaluate_locator.py — does the text->files locator actually find the files a
real fix touched?

Population: closed issues whose resolving PR changed at least one file that is
a node in that repo's dependency graph (so a correct answer is possible).
Metrics (k = 1, 3, 5):
  file-hit@k : any of the top-k predicted files is a file the PR changed
  dir-hit@k  : any top-k predicted file shares a DIRECTORY with a changed file
               (a weaker but still useful "you should be looking around here")
Baseline: k files drawn uniformly at random from the repo's graph (expected
value computed analytically over many draws).

Run from scoring/:  python evaluate_locator.py
Writes ../data/locator_eval.md
"""

import numpy as np
import pandas as pd

from file_locator import predict_files, _indices

DATA = "../data/"
KS = [1, 3, 5]
RNG = np.random.default_rng(0)


def main():
    iss = pd.read_csv(DATA + "issues.csv", low_memory=False)
    iss = iss[(iss.state == "closed") & ~iss.affected_files.isin(["NONE_FOUND"]) & iss.affected_files.notna()]
    idx = _indices()

    rows = []
    for _, r in iss.iterrows():
        repo = r.repo_name
        if repo not in idx:
            continue
        nodes = set(idx[repo].paths)
        actual = {f.strip() for f in str(r.affected_files).split(";") if f.strip()}
        actual_in_graph = actual & nodes
        if not actual_in_graph:
            continue
        actual_dirs = {a.rsplit("/", 1)[0] for a in actual_in_graph}
        preds = predict_files(repo, str(r.title), str(r.body), k=max(KS))
        files = [p["file"] for p in preds]
        row = {"repo": repo}
        for k in KS:
            top = files[:k]
            row[f"file_hit@{k}"] = int(any(f in actual_in_graph for f in top))
            row[f"dir_hit@{k}"] = int(any(f.rsplit("/", 1)[0] in actual_dirs for f in top))
            # random baseline: P(at least one of k random files hits) = 1 - C(N-m,k)/C(N,k)
            N, m = len(nodes), len(actual_in_graph)
            p_none = np.prod([(N - m - i) / (N - i) for i in range(k)]) if N - m >= k else 0.0
            row[f"rand_file_hit@{k}"] = 1 - p_none
            dirs_all = [p.rsplit("/", 1)[0] for p in idx[repo].paths]
            hit_dir_files = sum(1 for d in dirs_all if d in actual_dirs)
            p_none_d = np.prod([(N - hit_dir_files - i) / (N - i) for i in range(k)]) if N - hit_dir_files >= k else 0.0
            row[f"rand_dir_hit@{k}"] = 1 - p_none_d
        rows.append(row)

    df = pd.DataFrame(rows)
    n = len(df)
    lines = [f"Evaluated on {n} closed issues whose resolving PR touched >=1 graph file.\n",
             "| k | file-hit@k | random | dir-hit@k | random |", "|---|---|---|---|---|"]
    for k in KS:
        lines.append(f"| {k} | {df[f'file_hit@{k}'].mean():.3f} | {df[f'rand_file_hit@{k}'].mean():.3f} "
                     f"| {df[f'dir_hit@{k}'].mean():.3f} | {df[f'rand_dir_hit@{k}'].mean():.3f} |")
    per = df.groupby("repo")[["file_hit@3", "rand_file_hit@3", "dir_hit@3"]].mean().round(3)
    per["n"] = df.groupby("repo").size()
    lines += ["", "Per repo (k=3):", "", per.to_markdown()]
    out = "\n".join(lines)
    open(DATA + "locator_eval.md", "w").write(out)
    print(out)


if __name__ == "__main__":
    main()
