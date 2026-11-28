"""
audit_ground_truth.py — how trustworthy is the ground truth the whole evaluation rests on?

The labels come from two documented HEURISTICS (graph/enrich_issue_links.py, pull_issues.py):
  * linked_pr = the last PR that cross-references the issue before it closed
  * resolver_is_first_time = an approximation of "the fixer was new to the repo"
Nobody has verified them by hand. This script does two things.

1) AUTOMATED CHECKS (no human needed)            python audit_ground_truth.py
   internal consistency, label rates per repo, share of unknown labels, GT vs issues.csv.

2) HUMAN AUDIT (what a reviewer will ask for)
   python audit_ground_truth.py --sample 40      -> ../data/gt_audit_sheet.csv
        stratified sample (balanced across repos and newcomer / non-newcomer). For each row
        open the issue_url and pr_url and fill in TWO columns:
          human_pr_correct : 1 if that PR really is the fix for the issue, 0 if not, blank if unsure
          human_first_time : 1 if the PR author was a first-time contributor to THAT repo at
                             the time (check their earlier merged PRs / the "First-time
                             contributor" badge on the PR), 0 if not, blank if unsure
   python audit_ground_truth.py --score ../data/gt_audit_sheet.csv
        PR-link precision, accuracy / precision / recall of the newcomer label against your
        human labels, and Cohen's kappa (agreement beyond chance). Report these in the paper.

Use two people on the same sheet if you can: their agreement is itself a result.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def automated_checks():
    gt = pd.read_csv(DATA / "ground_truth.csv", low_memory=False)
    iss = pd.read_csv(DATA / "issues.csv", low_memory=False)
    problems = []

    if gt["unique_id"].duplicated().any():
        problems.append("duplicate unique_id in ground_truth.csv")
    missing = set(gt["unique_id"]) - set(iss["unique_id"])
    if missing:
        problems.append(f"{len(missing)} ground-truth ids not in issues.csv")

    j = gt.merge(iss[["unique_id", "state", "resolver_is_first_time", "labels", "days_to_close"]],
                 on="unique_id", suffixes=("", "_iss"))
    if (j["state"] != "closed").any():
        problems.append("ground truth contains non-closed issues")
    both = j.dropna(subset=["resolved_by_newcomer", "resolver_is_first_time"])
    if (both["resolved_by_newcomer"].astype(bool) != both["resolver_is_first_time"].astype(bool)).any():
        problems.append("resolved_by_newcomer disagrees with issues.csv resolver_is_first_time")
    if (pd.to_numeric(j["days_to_close"], errors="coerce") < 0).any():
        problems.append("negative days_to_close")

    # GFI label flag vs the actual labels column. The team's flag counts only "good first issue"
    # (NOT the separate "first-contribution" label used by matplotlib), so check against that.
    has_label = j["labels"].fillna("").str.lower().str.contains("good first issue")
    mism = int((has_label != j["had_gfi_label"].astype(bool)).sum())
    if mism:
        problems.append(f"{mism} rows where had_gfi_label disagrees with the labels column")

    print(f"Ground truth: {len(gt)} closed issues in {gt['repo_name'].nunique()} repos")
    per = gt.groupby("repo_name").agg(
        n=("unique_id", "size"),
        newcomer_rate=("resolved_by_newcomer", lambda s: round((s == True).sum() / max(s.notna().sum(), 1), 3)),  # noqa: E712
        unknown=("resolved_by_newcomer", lambda s: int(s.isna().sum())),
        gfi_labelled=("had_gfi_label", "sum"),
    )
    print(per.to_string())
    print(f"\nOverall: newcomer-resolved {(gt['resolved_by_newcomer'] == True).sum()} / "  # noqa: E712
          f"{gt['resolved_by_newcomer'].notna().sum()} known ({gt['resolved_by_newcomer'].notna().mean():.1%} known)")
    print("\nAUTOMATED CHECKS:", "ALL PASS" if not problems else "")
    for p in problems:
        print("  FAIL:", p)
    return not problems


def make_sheet(n: int, seed: int = 7):
    gt = pd.read_csv(DATA / "ground_truth.csv", low_memory=False).dropna(subset=["resolved_by_newcomer"])
    iss = pd.read_csv(DATA / "issues.csv", low_memory=False)[["unique_id", "issue_id", "linked_pr", "resolver"]]
    j = gt.merge(iss, on="unique_id", suffixes=("", "_i"))
    j = j[j["linked_pr"].notna() & (j["linked_pr"].astype(str) != "NONE_FOUND")]
    rng = np.random.default_rng(seed)
    per_cell = max(1, n // (j["repo_name"].nunique() * 2))
    parts = []
    for (_, flag), g in j.groupby(["repo_name", "resolved_by_newcomer"]):
        parts.append(g.sample(min(per_cell, len(g)), random_state=int(rng.integers(1e9))))
    s = pd.concat(parts).sample(frac=1, random_state=seed).head(n)
    out = pd.DataFrame({
        "unique_id": s["unique_id"],
        "issue_url": "https://github.com/" + s["repo_name"] + "/issues/" + s["issue_id"].astype(str),
        "pr_url": "https://github.com/" + s["repo_name"] + "/pull/" + s["linked_pr"].astype(str).str.replace(r"\.0$", "", regex=True),
        "pr_author": s["resolver"],
        "label_resolved_by_newcomer": s["resolved_by_newcomer"].astype(int),  # the label under test (hide from rater if you want a blind audit)
        "human_pr_correct": "", "human_first_time": "",
    })
    path = DATA / "gt_audit_sheet.csv"
    out.to_csv(path, index=False)
    print(f"Wrote {len(out)} rows to {path}. Fill human_pr_correct and human_first_time (1/0/blank).")


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum(((a == k).mean() * (b == k).mean()) for k in (0, 1))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def score(path: str):
    d = pd.read_csv(path)
    pr = pd.to_numeric(d["human_pr_correct"], errors="coerce").dropna()
    print(f"PR-link precision: {pr.mean():.3f}  ({int(pr.sum())}/{len(pr)} verified as the real fix; {d['human_pr_correct'].isna().sum()} unsure)")
    h = d.dropna(subset=["human_first_time"]).copy()
    h["human_first_time"] = pd.to_numeric(h["human_first_time"], errors="coerce")
    h = h.dropna(subset=["human_first_time"])
    y, p = h["human_first_time"].astype(int).values, h["label_resolved_by_newcomer"].astype(int).values
    tp, fp, fn, tn = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    print(f"\nNewcomer label vs human (n={len(h)}): TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"  accuracy {((tp + tn) / max(len(h), 1)):.3f} | precision {tp / max(tp + fp, 1):.3f} | recall {tp / max(tp + fn, 1):.3f} | Cohen's kappa {kappa(y, p):.3f}")
    print("\nReading it: kappa < 0.4 = the heuristic label is weak; say so in Limitations and soften claims.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, help="write a manual audit sheet with N rows")
    ap.add_argument("--score", help="score a filled-in audit sheet")
    a = ap.parse_args()
    if a.sample:
        make_sheet(a.sample)
    elif a.score:
        score(a.score)
    else:
        raise SystemExit(0 if automated_checks() else 1)
