#!/usr/bin/env python
"""
rate_audit.py -- fill in the ground-truth audit sheet in the terminal, one issue at a time.

Run from the project root (the folder with README.md), inside your activated venv:
    python scoring/rate_audit.py            # opens each pull request in your browser as you go
    python scoring/rate_audit.py --no-open  # print the links only

For each row it shows the issue and the pull request our data says fixed it. Open the pull request page and answer:
  Q1  Is this pull request the real fix for the issue?          1 = yes   0 = no   Enter = can't tell
  Q2  Was the PR author new to this repository when they made it?  1 = yes   0 = no   Enter = can't tell
Hints for Q2: GitHub labels first PRs with a "First-time contributor" badge next to the author's name;
otherwise look at the author's profile / the repo's contributor list.
Your answers are saved after EVERY row, so you can type q to stop and run it again later to continue.
Afterwards:  cd scoring && python audit_ground_truth.py --score ../data/gt_audit_sheet.csv
"""
import argparse, sys, webbrowser
from pathlib import Path
import pandas as pd

SHEET = Path(__file__).resolve().parent.parent / "data" / "gt_audit_sheet.csv"
OK = {"1", "0", ""}

def ask(prompt):
    while True:
        a = input(prompt).strip().lower()
        if a in OK or a == "q":
            return a
        print("   please type 1, 0, just Enter (can't tell), or q (quit)")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--no-open", action="store_true"); a = ap.parse_args()
    if not SHEET.exists():
        sys.exit(f"No sheet at {SHEET}. Create it first:  cd scoring && python audit_ground_truth.py --sample 60")
    df = pd.read_csv(SHEET, dtype=str).fillna("")
    for c in ("human_pr_correct", "human_first_time", "answered"):
        if c not in df.columns: df[c] = ""
    todo = [i for i in df.index if df.at[i, "answered"] != "yes"]
    print(f"{len(df)-len(todo)} of {len(df)} rows already answered; {len(todo)} to go. Type q at any question to stop and save.\n")
    for n, i in enumerate(todo, 1):
        r = df.loc[i]
        print("=" * 78); print(f"[{len(df)-len(todo)+n}/{len(df)}] {r['unique_id']}")
        print(f"  issue : {r['issue_url']}\n  PR    : {r['pr_url']}   (author: {r['pr_author']})")
        if not a.no_open:
            webbrowser.open(r["pr_url"])
        q1 = ask("  Q1 is this PR the real fix?            [1/0/Enter/q] > ")
        if q1 == "q": break
        q2 = ask("  Q2 was the author new to this repo?    [1/0/Enter/q] > ")
        if q2 == "q": break
        df.at[i, "human_pr_correct"], df.at[i, "human_first_time"], df.at[i, "answered"] = q1, q2, "yes"
        df.to_csv(SHEET, index=False)
    df.to_csv(SHEET, index=False)
    done = (df["answered"] == "yes").sum()
    print(f"\nSaved. {done} of {len(df)} rows answered ({len(df)-done} left).")
    if done:
        print("Score it with:  cd scoring && python audit_ground_truth.py --score ../data/gt_audit_sheet.csv")

if __name__ == "__main__":
    main()