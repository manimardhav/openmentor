#!/usr/bin/env python
"""
recheck_q2.py -- redo ONLY question 2 of the audit with a COUNTING question (no 0/1 judgment).

Run from the project root (folder with README.md), venv active:
    python scoring/recheck_q2.py

For each row you already rated, it opens the author's list of MERGED pull requests in that repository
(newest first, with dates). You answer ONE thing:

    How many merged PRs by this author are OLDER than the PR we are checking?

  * Find the PR number shown in the terminal in that list (or compare its date with the other dates).
  * Count the entries that are DATED BEFORE it (they sit BELOW it in the list).
  * Type that number.   0  = this was their first merged PR here  (so the author WAS new)
                        1, 2, 3 ... = they had contributed before (so the author was NOT new)
  * Enter = can't tell / page empty (keeps your old answer)      s = skip this row      q = save and quit

The script converts your count into the 1/0 for you: count 0 -> human_first_time = 1, count >= 1 -> 0.
Bots (names ending in [bot]) are set to 0 automatically. Progress is saved after every row.
Afterwards:  cd scoring && python audit_ground_truth.py --score ../data/gt_audit_sheet.csv
"""
import argparse, sys, webbrowser
from pathlib import Path
import pandas as pd

SHEET = Path(__file__).resolve().parent.parent / "data" / "gt_audit_sheet.csv"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--no-open", action="store_true"); a = ap.parse_args()
    if not SHEET.exists(): sys.exit(f"No sheet at {SHEET}")
    df = pd.read_csv(SHEET, dtype=str).fillna("")
    if "q2_count" not in df.columns: df["q2_count"] = ""
    todo = [i for i in df.index if df.at[i, "answered"] == "yes" and df.at[i, "q2_count"] == ""]
    print(f"{len(todo)} rows to re-check (rows you rated before and not yet re-checked).\n")
    for n, i in enumerate(todo, 1):
        r = df.loc[i]; repo = r["unique_id"].split("#")[0]; author = r["pr_author"]; num = r["pr_url"].rstrip("/").split("/")[-1]
        print("=" * 78); print(f"[{n}/{len(todo)}] repo: {repo}   PR to check: #{num}   author: {author}")
        print(f"  you rated before: Q2 = {r['human_first_time'] or '(blank)'}   (our automatic label said: {'NEW' if r['label_resolved_by_newcomer']=='1' else 'not new'})")
        if author.endswith("[bot]"):
            print("  author is a bot -> not a newcomer (0)"); df.at[i, "human_first_time"], df.at[i, "q2_count"] = "0", "bot"; df.to_csv(SHEET, index=False); continue
        url = f"https://github.com/{repo}/pulls?q=is%3Apr+author%3A{author}+is%3Amerged"
        print(f"  list : {url}")
        print(f"  Find #{num} (or its date) in the list. How many merged PRs are OLDER (below it)?")
        if not a.no_open: webbrowser.open(url)
        while True:
            ans = input("  number of OLDER merged PRs  [0,1,2.. / Enter=can't tell / s=skip / q=quit] > ").strip().lower()
            if ans in ("", "s", "q") or ans.isdigit(): break
            print("   please type a number, Enter, s or q")
        if ans == "q": break
        if ans == "s": continue
        if ans == "": df.at[i, "q2_count"] = "unsure"; df.to_csv(SHEET, index=False); continue
        df.at[i, "q2_count"] = ans; df.at[i, "human_first_time"] = "1" if int(ans) == 0 else "0"
        df.to_csv(SHEET, index=False)
    df.to_csv(SHEET, index=False)
    print("\nSaved. Now score it:  cd scoring && python audit_ground_truth.py --score ../data/gt_audit_sheet.csv")

if __name__ == "__main__":
    main()