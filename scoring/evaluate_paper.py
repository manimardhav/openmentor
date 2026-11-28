"""
evaluate_paper.py — the evaluation that goes in the paper's Results section.

WHY THIS REPLACES ablation_study.py's numbers
---------------------------------------------
ablation_study.py reports precision@{1,3,5} over ALL 9,000 issues. For a paper
that is not defensible:
  * k<=5 over 1,158 relevant issues is mostly noise (hit@1 is a coin flip);
  * open issues are ranked too, but ground truth only exists for CLOSED ones;
  * the difficulty model was scored on the same data it was trained on.

PROTOCOL (what a reviewer will want to see)
-------------------------------------------
* Population: CLOSED issues only (the only ones with ground truth).
* Relevant = resolved_by_newcomer (a PROXY for "newcomer-suitable"; stated as
  a limitation).
* Ranking is done WITHIN each repo (a contributor picks a repo, then looks
  at its issues); we report the macro-average over repos.
* Difficulty-model scores are strictly OUT-OF-FOLD: either 5-fold stratified
  CV (random split) or leave-one-repo-out (LORO, train on 8 repos, rank the
  9th) — LORO is the stronger "does it generalise to an unseen project" test.
* Metric: precision@k (k in 10, 20, 50), plus LIFT = precision / the repo's
  base rate (what random ranking would get in expectation). Lift > 1 means
  better than chance. 95% bootstrap CIs (resampling issues within repo).
* Baselines: random (expected value = base rate), oldest-first, newest-first,
  GFI-label-first, plus feature ablations (centrality-only, text-only).

AVAILABILITY AT RECOMMENDATION TIME (critical for validity)
-----------------------------------------------------------
`centrality` and `referenced_files` are derived from the PR that RESOLVED an
issue. An OPEN issue (what the app recommends) has no such PR, so both are 0
for 100% of open issues. Methods using them are therefore RETROSPECTIVE
ablations only ("oracle" features) and are labelled "No" in the
'available for open issues' column. `issue_age_days` is also excluded from the
deployment-valid model (for closed issues it is measured to a fixed date, not
to the moment of recommendation).

Run from scoring/:   python evaluate_paper.py
Writes:  ../data/eval_results.csv  and  ../data/eval_results.md
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from issue_loader import load_issues
from graph_metrics_loader import load_graph_metrics
from features import build_feature_dataframe, FEATURE_COLUMNS
from ground_truth_loader import load_ground_truth
from deployable_features import build_deployable_dataframe
from content_features import content_feature_row, CONTENT_COLUMNS
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

KS = [10, 20, 50]
N_BOOT = 500
RNG = np.random.default_rng(42)


def build_frame() -> pd.DataFrame:
    issues = load_issues()
    feats = build_feature_dataframe(issues, load_graph_metrics())  # row-aligned with `issues`
    meta = pd.DataFrame({
        "issue_id": [i["id"] for i in issues],
        "repo": [i["repo_name"] for i in issues],
        "state": [i["state"] for i in issues],
        "days_to_close": [i["days_to_close"] for i in issues],
        "had_gfi_label": [any("good first issue" in l.lower() or "first-contribution" in l.lower() for l in i["labels"]) for i in issues],
    })
    cf = pd.DataFrame([content_feature_row(i) for i in issues]).add_suffix("_c")
    dep = build_deployable_dataframe(issues)
    df = pd.concat([meta, feats.drop(columns=["issue_id"]), dep, cf], axis=1)
    gt = load_ground_truth()[["unique_id", "resolved_by_newcomer"]].rename(columns={"unique_id": "issue_id"})
    df = df.merge(gt, on="issue_id", how="inner")  # inner => closed issues that have ground truth
    # 264 closed issues have UNKNOWN newcomer status (NaN). NaN is truthy, so
    # .astype(bool) would silently count them as "relevant" — exclude them instead.
    n_unknown = int(df["resolved_by_newcomer"].isna().sum())
    df = df[df["resolved_by_newcomer"].notna()].copy()
    print(f"Excluded {n_unknown} closed issues with unknown newcomer status.")
    df["relevant"] = (df["resolved_by_newcomer"] == True).astype(int)  # noqa: E712
    df["hard"] = (df["days_to_close"] > df["days_to_close"].median()).astype(int)
    return df.reset_index(drop=True)


def oof_difficulty(df: pd.DataFrame, mode: str) -> np.ndarray:
    """Out-of-fold P(hard). Label = days_to_close above the median (same
    definition as train_difficulty_model.py)."""
    pred = np.zeros(len(df))
    X, y = df[FEATURE_COLUMNS].values, df["hard"].values
    if mode == "cv":
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
            pred[te] = LogisticRegression(max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    elif mode == "loro":
        for repo in df["repo"].unique():
            te = (df["repo"] == repo).values
            pred[te] = LogisticRegression(max_iter=1000).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return pred


def oof_direct(df: pd.DataFrame) -> np.ndarray:
    """Leave-one-repo-out P(relevant): same features, but trained DIRECTLY on
    the evaluation target (resolved_by_newcomer) instead of the difficulty
    proxy. Reported alongside the proxy so the paper can say whether the
    detour through 'difficulty' helps or hurts."""
    pred = np.zeros(len(df))
    X, y = df[FEATURE_COLUMNS].values, df["relevant"].values
    for repo in df["repo"].unique():
        te = (df["repo"] == repo).values
        pred[te] = LogisticRegression(max_iter=1000).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return pred


CREATION_TIME_FEATURES = ["text_length", "first_contribution_label"]
DEPLOYABLE_FEATURES = ["text_length", "first_contribution_label", "centrality_dep", "mentioned_paths_dep"]


def oof_creation_time(df: pd.DataFrame) -> np.ndarray:
    """Leave-one-repo-out P(hard) using ONLY features that exist when the
    issue is open: text length and the first-contribution label."""
    pred = np.zeros(len(df))
    X, y = df[CREATION_TIME_FEATURES].values, df["hard"].values
    for repo in df["repo"].unique():
        te = (df["repo"] == repo).values
        pred[te] = LogisticRegression(max_iter=1000).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return pred


def oof_deployable(df: pd.DataFrame) -> np.ndarray:
    """LORO P(hard) with the DEPLOYED feature set: text length, label, and the two
    features computed from the issue text by the file locator (predicted centrality,
    mentioned paths). Same definitions as at serving time."""
    pred = np.zeros(len(df))
    X, y = df[DEPLOYABLE_FEATURES].values, df["hard"].values
    for repo in df["repo"].unique():
        te = (df["repo"] == repo).values
        pred[te] = LogisticRegression(max_iter=1000).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return pred


CONTENT_FEATURES = [c + "_c" for c in CONTENT_COLUMNS]


def oof_content(df: pd.DataFrame, target: str) -> np.ndarray:
    """LORO probability from CREATION-TIME CONTENT features (issue type, code block,
    traceback, links, labels, length, mentioned paths). target='relevant' trains directly
    on newcomer outcome (the DEPLOYED model); target='hard' trains the time-to-close proxy.
    Feature list was fixed before evaluation and evaluated once (no feature search)."""
    pred = np.zeros(len(df))
    X, y = df[CONTENT_FEATURES].values, df[target].values
    for repo in df["repo"].unique():
        te = (df["repo"] == repo).values
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[~te], y[~te])
        pred[te] = m.predict_proba(X[te])[:, 1]
    return pred


def prec_at_k(scores: np.ndarray, rel: np.ndarray, k: int) -> float:
    k = min(k, len(scores))
    top = np.argsort(-scores, kind="stable")[:k]
    return rel[top].mean()


def evaluate(df: pd.DataFrame, score_col: str, k: int) -> dict:
    """Macro-average precision@k over repos, with a bootstrap CI and lift.
    For score_col == 's_random' the point estimate is the analytic expectation
    (each repo's base rate): a single random shuffle is just noise."""
    per_repo, bases = [], []
    groups = {r: g for r, g in df.groupby("repo")}
    for g in groups.values():
        if score_col == "s_random":
            per_repo.append(g["relevant"].mean())
        else:
            per_repo.append(prec_at_k(g[score_col].values, g["relevant"].values, k))
        bases.append(g["relevant"].mean())
    point, base = float(np.mean(per_repo)), float(np.mean(bases))

    boots = []
    for _ in range(N_BOOT):
        vals = []
        for g in groups.values():
            idx = RNG.integers(0, len(g), len(g))
            s = g[score_col].values[idx]
            r = g["relevant"].values[idx]
            vals.append(r.mean() if score_col == "s_random" else prec_at_k(s, r, k))
        boots.append(np.mean(vals))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"p@k": point, "ci_lo": lo, "ci_hi": hi, "base_rate": base, "lift": point / base if base else np.nan}


def main():
    df = build_frame()
    print(f"Closed issues with ground truth: {len(df)} across {df.repo.nunique()} repos; "
          f"relevant (resolved by newcomer): {df.relevant.sum()} ({100*df.relevant.mean():.1f}%)")

    # higher score = ranked earlier ("recommend this first")
    df["s_difficulty_cv"] = -oof_difficulty(df, "cv")        # easy first
    df["s_difficulty_loro"] = -oof_difficulty(df, "loro")    # easy first, unseen repo
    df["s_content_direct"] = oof_content(df, "relevant")      # DEPLOYED: P(newcomer resolves)
    df["s_content_hard"] = -oof_content(df, "hard")           # time-to-close proxy, easy first
    df["s_deployed_loro"] = -oof_deployable(df)               # DEPLOYED model, easy first
    df["s_pred_centrality_low"] = -df["centrality_dep"]
    df["s_creation_loro"] = -oof_creation_time(df)            # deployment-valid, easy first
    df["s_direct_loro"] = oof_direct(df)                      # P(relevant), unseen repo
    df["s_random"] = RNG.random(len(df))
    df["s_oldest_first"] = df["issue_age_days"]
    df["s_newest_first"] = -df["issue_age_days"]
    df["s_gfi_label_first"] = df["had_gfi_label"].astype(float) + 1e-6 * RNG.random(len(df))
    df["s_centrality_low_first"] = -df["centrality"]
    df["s_text_short_first"] = -df["text_length"]
    df["s_files_few_first"] = -df["referenced_files"]

    methods = {
        "OpenMentor DEPLOYED: content features -> P(newcomer resolves) (LORO)": "s_content_direct",
        "OpenMentor content features -> slow-to-close proxy, easy first (LORO)": "s_content_hard",
        "NEGATIVE RESULT: predicted-file centrality + text + label (LORO)": "s_deployed_loro",
        "OpenMentor creation-time model: text + label only (LORO)": "s_creation_loro",
        "Ablation: low PREDICTED centrality first": "s_pred_centrality_low",
        "OpenMentor difficulty model, all 5 features (5-fold OOF)": "s_difficulty_cv",
        "OpenMentor difficulty model, all 5 features (LORO)": "s_difficulty_loro",
        "OpenMentor direct newcomer model, all 5 features (LORO)": "s_direct_loro",
        "Ablation: low-centrality-first": "s_centrality_low_first",
        "Ablation: short-text-first": "s_text_short_first",
        "Ablation: few-files-first": "s_files_few_first",
        "Baseline: GFI/first-contribution label": "s_gfi_label_first",
        "Baseline: oldest-first": "s_oldest_first",
        "Baseline: newest-first": "s_newest_first",
        "Baseline: random": "s_random",
    }

    rows = []
    for name, col in methods.items():
        for k in KS:
            rows.append({"method": name, "k": k, **evaluate(df, col, k)})
    res = pd.DataFrame(rows)

    # methods whose inputs exist for an OPEN issue
    DEPLOYABLE = {"s_content_direct", "s_content_hard", "s_deployed_loro", "s_pred_centrality_low", "s_creation_loro", "s_gfi_label_first", "s_oldest_first", "s_newest_first",
                  "s_text_short_first", "s_random"}

    res["usable_on_open_issues"] = res["method"].map(lambda m: methods[m] in DEPLOYABLE)
    res.to_csv("../data/eval_results.csv", index=False)

    # markdown table, one row per method, columns = k
    lines = ["| Method | Usable on open issues? | " + " | ".join(f"P@{k} [95% CI] (lift)" for k in KS) + " |",
             "|---|---|" + "---|" * len(KS)]
    for name in methods:
        cells = []
        for k in KS:
            r = res[(res.method == name) & (res.k == k)].iloc[0]
            cells.append(f"{r['p@k']:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] ({r.lift:.2f}x)")
        lines.append(f"| {name} | {'Yes' if methods[name] in DEPLOYABLE else 'No (uses resolving-PR info)'} | " + " | ".join(cells) + " |")
    base = res.iloc[0].base_rate
    lines.append(f"\nMacro-average base rate (what random ranking yields in expectation): {base:.3f}")
    md = "\n".join(lines)
    open("../data/eval_results.md", "w").write(md)
    print("\n" + md)

    # per-repo detail for the headline method (useful for a per-repo table / limitations)
    print("\nPer-repo P@10 (LORO difficulty model) vs base rate:")
    for repo, g in df.groupby("repo"):
        print(f"  {repo:<26} P@10={prec_at_k(g.s_difficulty_loro.values, g.relevant.values, 10):.2f}  "
              f"base={g.relevant.mean():.2f}  n={len(g)}")


if __name__ == "__main__":
    main()
