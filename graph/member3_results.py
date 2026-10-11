"""
member3_results.py -- Member 3: Week 6 metrics + Week 7 charts, in ONE standalone file.

Lives in graph/ and ONLY reads ../data/issues.csv. It does not import or change
anything in scoring/, llm/ or interface/.

Run from inside graph/ :     python member3_results.py

Writes to ../data/results/ :
  metrics_overall.csv, metrics_by_experience.csv, metrics_per_repo.csv,
  failure_cases.csv, scored_closed_issues.csv
and to ../data/results/figures/ :
  fig1_system_comparison.png, fig2_first_time_vs_returning.png,
  fig3_centrality_contribution.png

Method notes (copy into the paper):
  * relevant issue = closed issue whose resolver was a first-time contributor
  * issues are ranked WITHIN each repo (issue numbers repeat across repos -> unique_id)
  * trained model uses 5-fold cross-validated predictions (no self-scoring)
  * ranking direction: easiest predicted issue first
  * metrics are computed per repo, then macro-averaged
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

DATA = Path("../data")
OUT = DATA / "results"
FIG = OUT / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

K_VALUES = [5, 10, 20]
SEED = 42
FEATURES = ["centrality", "text_length", "issue_age_days", "first_contribution_label", "referenced_files"]
HAND_WEIGHTS = {"centrality": 0.35, "text_length": 0.15, "issue_age_days": 0.15,
                "first_contribution_label": -0.20, "referenced_files": 0.25}
BROAD_GFI = ["good first issue", "first-contribution", "good first contribution", "beginner", "newcomer"]

TRAINED = "OpenMentor (trained model, 5-fold CV)"
HAND = "OpenMentor (hand-weighted, all features)"
CENT_ONLY = "Ablation: centrality only"
NO_CENT = "Ablation: no centrality"
GFI_S = "Baseline: GFI label (strict)"
GFI_B = "Baseline: GFI label (broad)"
AGE = "Baseline: oldest issue first"
RAND = "Baseline: random"
SYSTEMS = [TRAINED, HAND, CENT_ONLY, NO_CENT, GFI_S, GFI_B, AGE, RAND]


# ----------------------------------------------------------------- data + features
def clean_num(s):
    return pd.to_numeric(s.replace("NONE_FOUND", np.nan), errors="coerce")


def build_table():
    raw = pd.read_csv(DATA / "issues.csv")
    df = raw[(raw["state"] == "closed") & raw["resolver_is_first_time"].notna()].copy()
    df["newcomer"] = df["resolver_is_first_time"].astype(str).str.lower().eq("true").astype(int)

    created = pd.to_datetime(raw["created_at"], utc=True)
    ref = created.max()
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)

    cent = clean_num(df["centrality_of_affected_files"]).fillna(0.0)
    text = (df["title"].fillna("").astype(str) + " " + df["body"].fillna("").astype(str)).str.strip()
    labels = df["labels"].fillna("").str.lower()
    n_files = df["affected_files"].fillna("").astype(str).apply(
        lambda v: 0 if v.strip() in ("", "NONE_FOUND") else len([x for x in v.split(";") if x.strip()]))

    df["centrality"] = cent.clip(upper=0.05) / 0.05
    df["text_length"] = text.str.len().clip(upper=2000) / 2000
    df["issue_age_days"] = ((ref - df["created_at"]).dt.days.clip(lower=0).clip(upper=365)) / 365
    df["first_contribution_label"] = labels.apply(
        lambda s: 1.0 if ("first-contribution" in s or "good first issue" in s or "help wanted" in s) else 0.0)
    df["referenced_files"] = n_files.clip(upper=10) / 10
    df["days_to_close"] = clean_num(df["days_to_close"])
    df["gfi_strict"] = labels.str.contains("good first issue").astype(int)
    df["gfi_broad"] = labels.apply(lambda s: int(any(w in s for w in BROAD_GFI)))
    return df.reset_index(drop=True)


def add_scores(df):
    """HIGHER score = ranked EARLIER (shown first)."""
    df[HAND] = -sum(HAND_WEIGHTS[f] * df[f] for f in FEATURES)
    df[CENT_ONLY] = -df["centrality"]
    df[NO_CENT] = -sum(HAND_WEIGHTS[f] * df[f] for f in FEATURES if f != "centrality")

    ok = df["days_to_close"].notna()
    y = (df.loc[ok, "days_to_close"] > df.loc[ok, "days_to_close"].median()).astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    proba = cross_val_predict(LogisticRegression(max_iter=1000), df.loc[ok, FEATURES], y,
                              cv=skf, method="predict_proba")[:, 1]
    df[TRAINED] = -0.5
    df.loc[ok, TRAINED] = -proba

    df[GFI_S] = df["gfi_strict"]
    df[GFI_B] = df["gfi_broad"]
    df[AGE] = -df["created_at"].astype("int64")
    df[RAND] = np.random.default_rng(SEED).random(len(df))
    return df


# ----------------------------------------------------------------- metrics
def precision_at_k(ranked, relevant, k):
    top = ranked[:k]
    return sum(i in relevant for i in top) / len(top) if top else 0.0


def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def hit_at_k(ranked, relevant, k):
    return 1.0 if set(ranked[:k]) & relevant else 0.0


def ranked_ids(sub, col):
    tie = np.random.default_rng(SEED).random(len(sub))
    return sub.assign(_t=tie).sort_values([col, "_t"], ascending=[False, True])["unique_id"].tolist()


def evaluate(df, relevant_col, systems=SYSTEMS):
    rows = []
    for system in systems:
        per_repo = []
        for repo, sub in df.groupby("repo_name"):
            relevant = set(sub.loc[sub[relevant_col] == 1, "unique_id"])
            if not relevant or sub[relevant_col].nunique() < 2:
                continue
            ranked = ranked_ids(sub, system)
            rec = {}
            for k in K_VALUES:
                rec[f"precision@{k}"] = precision_at_k(ranked, relevant, k)
                rec[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
                rec[f"hit_rate@{k}"] = hit_at_k(ranked, relevant, k)
            rec["auc"] = roc_auc_score(sub[relevant_col], sub[system])
            per_repo.append(rec)
        res = pd.DataFrame(per_repo).mean().round(3)
        res["system"] = system
        rows.append(res)
    table = pd.DataFrame(rows).set_index("system")
    table["base_rate"] = round(df[relevant_col].mean(), 3)
    return table


def failure_cases(df, system, n_top=5):
    sc = df.copy()
    sc["rank_in_repo"] = sc.groupby("repo_name")[system].rank(ascending=False, method="first")
    sc["rank_pct"] = (sc["rank_in_repo"] / sc.groupby("repo_name")["unique_id"].transform("count")).round(3)
    fp = sc[(sc["rank_in_repo"] <= n_top) & (sc["newcomer"] == 0)].assign(
        failure_type="top-5 but NOT resolved by a newcomer")
    fn = sc[(sc["rank_pct"] > 0.9) & (sc["newcomer"] == 1)].assign(
        failure_type="resolved by a newcomer but ranked in bottom 10%")
    cols = ["failure_type", "repo_name", "unique_id", "title", "rank_in_repo", "rank_pct",
            "days_to_close", "centrality", "referenced_files"]
    return pd.concat([fp, fn])[cols].sort_values(["failure_type", "repo_name", "rank_in_repo"])


# ----------------------------------------------------------------- charts
def fig1(overall):
    ax = overall[["precision@5", "hit_rate@5", "auc"]].plot(kind="barh", figsize=(9, 5))
    ax.axvline(overall["base_rate"].iloc[0], color="grey", ls="--", lw=1, label="newcomer base rate")
    ax.set_xlabel("score (macro-average over repositories)")
    ax.set_title("OpenMentor vs. baselines (relevant = resolved by first-time contributor)")
    ax.invert_yaxis(); ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "fig1_system_comparison.png", dpi=200); plt.close()


def fig2(split):
    keep = split[split["system"].isin([TRAINED, GFI_S, AGE, RAND])]
    ax = keep.pivot(index="system", columns="group", values="auc").plot(kind="bar", figsize=(9, 5))
    ax.axhline(0.5, color="grey", ls="--", lw=1); ax.set_ylabel("AUC (0.5 = chance)")
    ax.set_title("Ranking quality by contributor experience")
    plt.xticks(rotation=30, ha="right"); plt.tight_layout()
    plt.savefig(FIG / "fig2_first_time_vs_returning.png", dpi=200); plt.close()


def fig3(df):
    ok = df["days_to_close"].notna()
    y = (df.loc[ok, "days_to_close"] > df.loc[ok, "days_to_close"].median()).astype(int)
    coef = pd.Series(LogisticRegression(max_iter=1000).fit(df.loc[ok, FEATURES], y).coef_[0], index=FEATURES).sort_values()
    sub = df[df["referenced_files"] > 0].copy()
    sub["q"] = pd.qcut(sub["centrality"].rank(method="first"), 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    rate = sub.groupby("q", observed=True)["newcomer"].mean() * 100
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    coef.plot(kind="barh", ax=axes[0], color=["#c0392b" if v < 0 else "#2471a3" for v in coef])
    axes[0].set_title("(a) Learned difficulty weights"); axes[0].set_xlabel("logistic-regression coefficient")
    rate.plot(kind="bar", ax=axes[1], color="#2471a3")
    axes[1].set_title("(b) Newcomer-resolved rate by centrality quartile")
    axes[1].set_ylabel("% resolved by first-time contributor"); axes[1].set_xlabel("")
    plt.setp(axes[1].get_xticklabels(), rotation=0)
    plt.tight_layout(); plt.savefig(FIG / "fig3_centrality_contribution.png", dpi=200); plt.close()
    print("\nNewcomer-resolved rate by centrality quartile (%):")
    print(rate.round(1).to_string())


def main():
    pd.set_option("display.width", 200)
    df = add_scores(build_table())
    print(f"Closed issues evaluated: {len(df)} | newcomer-resolved: {df['newcomer'].sum()} ({df['newcomer'].mean():.1%})")

    overall = evaluate(df, "newcomer")
    overall.to_csv(OUT / "metrics_overall.csv")
    print("\n=== OVERALL (relevant = resolved by first-time contributor) ===")
    print(overall[["precision@5", "recall@5", "hit_rate@5", "precision@10", "auc", "base_rate"]].to_string())

    df["returning"] = 1 - df["newcomer"]
    returning = evaluate(df, "returning")
    split = pd.concat({"first_time": overall, "returning": returning}, names=["group"]).reset_index()
    split.to_csv(OUT / "metrics_by_experience.csv", index=False)
    print("\n=== FIRST-TIME vs RETURNING ===")
    print(split[["group", "system", "precision@5", "hit_rate@5", "auc"]].to_string(index=False))

    per_repo = []
    for repo, sub in df.groupby("repo_name"):
        t = evaluate(sub, "newcomer", [TRAINED, RAND])
        t.insert(0, "repo", repo)
        per_repo.append(t)
    pd.concat(per_repo).to_csv(OUT / "metrics_per_repo.csv")

    failure_cases(df, TRAINED).to_csv(OUT / "failure_cases.csv", index=False)
    df.drop(columns=["body", "labels", "affected_files"], errors="ignore").to_csv(OUT / "scored_closed_issues.csv", index=False)

    fig1(overall); fig2(split); fig3(df)
    print(f"\nTables saved in {OUT.resolve()}\nFigures saved in {FIG.resolve()}")


if __name__ == "__main__":
    main()