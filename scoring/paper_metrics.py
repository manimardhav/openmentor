"""
paper_metrics.py -- reproduces the AUC / precision tables of the paper (Table III, Table IV, Figure 3).

Run from this folder:   python paper_metrics.py        -> prints the tables and writes data/paper_metrics.md
Everything is macro-averaged over the nine repositories; relevant = resolved by a first-time contributor.
All learned scores are out-of-fold (leave-one-repository-out), so no issue is scored by a model that saw it.
AUC confidence intervals: 95% percentile interval of 300 bootstrap resamples of issues within each repository
(seed 42). "Random" is reported at its expectation (AUC 0.5, precision = base rate), not as one shuffle.
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_paper as E
warnings.filterwarnings("ignore")

df = E.build_frame()
rng = np.random.default_rng(42)
df["s_deployed"] = E.oof_content(df, "relevant")
df["s_proxy"] = -E.oof_difficulty(df, "loro")
df["s_text_label"] = -E.oof_creation_time(df)
df["s_gfi"] = df["had_gfi_label"].astype(float) + 1e-6 * rng.random(len(df))
df["s_newest"] = -df["issue_age_days"]
df["s_oldest"] = df["issue_age_days"]
METHODS = [("Deployed model (LORO)", "s_deployed"), ("Time-to-close proxy, 5 features (LORO)", "s_proxy"),
           ("Text length + label (LORO)", "s_text_label"), ("GFI label", "s_gfi"),
           ("Newest first", "s_newest"), ("Oldest first", "s_oldest")]
groups = dict(list(df.groupby("repo")))
auc = lambda s, r: roc_auc_score(r, s) if 0 < r.sum() < len(r) else np.nan

def hit(s, r, k=5):
    return float(r[np.argsort(-s, kind="stable")[:k]].max() > 0)

rows = []
for name, col in METHODS:
    row = {"method": name}
    for k in (5, 10, 20):
        row[f"P@{k}"] = np.mean([E.prec_at_k(g[col].values, g["relevant"].values, k) for g in groups.values()])
    row["Hit@5"] = np.mean([hit(g[col].values, g["relevant"].values) for g in groups.values()])
    per = [auc(g[col].values, g["relevant"].values) for g in groups.values()]
    row["AUC"] = np.nanmean(per)
    boots = []
    for _ in range(300):
        v = []
        for g in groups.values():
            idx = rng.integers(0, len(g), len(g)); v.append(auc(g[col].values[idx], g["relevant"].values[idx]))
        boots.append(np.nanmean(v))
    row["AUC_lo"], row["AUC_hi"] = np.percentile(boots, [2.5, 97.5])
    rows.append(row)
base = np.mean([g["relevant"].mean() for g in groups.values()])
t3 = pd.DataFrame(rows)
rep = pd.DataFrame([{"repo": r.split("/")[1], "base_rate": g["relevant"].mean(),
                     "AUC": auc(g["s_deployed"].values, g["relevant"].values),
                     "P@10": E.prec_at_k(g["s_deployed"].values, g["relevant"].values, 10),
                     "newest_AUC": auc(g["s_newest"].values, g["relevant"].values),
                     "newest_P@10": E.prec_at_k(g["s_newest"].values, g["relevant"].values, 10)}
                    for r, g in groups.items()]).sort_values("AUC", ascending=False)
out = (f"# Paper metrics (Tables III and IV)\n\nBase rate (macro): {base:.3f}. Random: AUC 0.500, P@k = base rate.\n\n"
       "## Table III: macro-average over nine repositories\n\n" + t3.round(3).to_markdown(index=False) +
       "\n\n## Table IV: deployed model per repository\n\n" + rep.round(3).to_markdown(index=False) + "\n")
(Path(__file__).resolve().parent.parent / "data" / "paper_metrics.md").write_text(out)
print(out)
