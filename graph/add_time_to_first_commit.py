"""
add_time_to_first_commit.py -- Member 3, Week 5 gap: secondary ground-truth signal.

For every closed issue that has a linked_pr, finds the FIRST commit of that PR and
computes days from issue creation to that first commit.

Run from inside graph/ :   python add_time_to_first_commit.py
Needs GITHUB_TOKEN in the .env file (same as the other scripts).

Safe to stop (Ctrl+C) and re-run: it resumes from ../data/first_commit_times.csv.
  * Rows with a real result, or a confirmed "NOT_FOUND" (PR 404 / no commits), are skipped.
  * Rows left blank by an earlier network error are retried automatically.
  * Network errors are retried here and never saved as blanks.

Writes: ../data/first_commit_times.csv  and  ../data/ground_truth_v2.csv
"""
import csv
import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from github import Auth, Github

load_dotenv()
DATA = Path("../data")
OUT = DATA / "first_commit_times.csv"
FIELDS = ["unique_id", "linked_pr", "first_commit_date", "days_to_first_commit"]
NOT_FOUND = "NOT_FOUND"


def done_ids():
    """Rows that are finished: have a date, or were confirmed NOT_FOUND."""
    if not OUT.exists():
        return set()
    df = pd.read_csv(OUT, dtype=str).fillna("")
    return set(df.loc[df["first_commit_date"] != "", "unique_id"])


def wait_for_internet():
    import socket
    while True:
        try:
            socket.create_connection(("api.github.com", 443), timeout=10).close()
            return
        except OSError:
            print("  no connection to api.github.com - waiting 30 seconds ...")
            time.sleep(30)


def call_with_retry(fn):
    """Returns (status, value): status is 'ok', 'missing' (404 / empty) or 'error'."""
    for attempt in range(5):
        try:
            return "ok", fn()
        except IndexError:
            return "missing", None
        except Exception as e:
            msg = str(e).lower()
            if "rate limit" in msg:
                print("  rate limit hit - sleeping 10 minutes ...")
                time.sleep(600)
            elif "404" in msg or "not found" in msg:
                return "missing", None
            else:
                print(f"  network/API problem ({type(e).__name__}) - retrying ...")
                wait_for_internet()
                time.sleep(5)
    return "error", None


def main():
    token = os.getenv("GITHUB_TOKEN")
    if not token:
        raise RuntimeError("GITHUB_TOKEN not found - check your .env file.")
    gh = Github(auth=Auth.Token(token), timeout=60, retry=3)

    issues = pd.read_csv(DATA / "issues.csv")
    todo = issues[(issues["state"] == "closed")
                  & issues["linked_pr"].notna()
                  & (issues["linked_pr"].astype(str) != "NONE_FOUND")]
    already = done_ids()
    todo = todo[~todo["unique_id"].isin(already)]
    print(f"{len(todo)} issues still to process ({len(already)} already done)")

    new_file = not OUT.exists()
    repos = {}
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for n, (_, row) in enumerate(todo.iterrows(), start=1):
            name = row["repo_name"]
            if name not in repos:
                status, repo = call_with_retry(lambda: gh.get_repo(name))
                if status != "ok":
                    print(f"  could not open repo {name} - skipping its issues this run")
                    continue
                repos[name] = repo
            repo = repos[name]

            pr = str(row["linked_pr"]).split(".")[0]
            status, date = call_with_retry(
                lambda: repo.get_pull(int(pr)).get_commits()[0].commit.author.date)
            if status == "error":
                continue            # leave it out so the next run retries it
            if status == "missing" or date is None:
                w.writerow({"unique_id": row["unique_id"], "linked_pr": pr,
                            "first_commit_date": NOT_FOUND, "days_to_first_commit": ""})
            else:
                created = pd.to_datetime(row["created_at"], utc=True)
                days = round((pd.Timestamp(date).tz_convert("UTC") - created).total_seconds() / 86400, 2)
                w.writerow({"unique_id": row["unique_id"], "linked_pr": pr,
                            "first_commit_date": date.isoformat(), "days_to_first_commit": days})
            f.flush()
            if n % 50 == 0:
                print(f"  ...{n} done")

    merge()


def merge():
    gt = pd.read_csv(DATA / "ground_truth.csv")
    fc = pd.read_csv(OUT, dtype=str).fillna("")
    # keep the LAST row per issue, so a retried row replaces an older blank one
    fc = fc.drop_duplicates("unique_id", keep="last")
    fc["days_to_first_commit"] = pd.to_numeric(fc["days_to_first_commit"], errors="coerce")
    out = gt.merge(fc[["unique_id", "first_commit_date", "days_to_first_commit"]], on="unique_id", how="left")
    out.to_csv(DATA / "ground_truth_v2.csv", index=False)

    have = out["days_to_first_commit"].notna().sum()
    print(f"\nWrote ground_truth_v2.csv: {have} of {len(out)} closed issues have a first-commit time")
    sub = out[out["days_to_first_commit"].notna()]
    print("Median days to first commit (negative = PR started before the issue was filed):")
    print(sub.groupby("resolved_by_newcomer")["days_to_first_commit"].median().round(2).to_string())


if __name__ == "__main__":
    main()