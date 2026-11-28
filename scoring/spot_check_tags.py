"""
spot_check_tags.py — manual PRECISION audit of the skill taxonomy.

Tag COVERAGE (share of issues that get any tag) is easy to inflate with loose
keywords; what a reviewer wants is PRECISION: when we say an issue needs
"SQL/ORM/databases", is that true? This prints N random (issue, tag) pairs per
tag so a human can mark each correct / incorrect, then precision = correct/N.

Usage (from scoring/):
    python spot_check_tags.py --n 5 --seed 7 > tag_audit.csv
Fill the `correct` column with 1/0, then:
    python -c "import pandas as pd; d=pd.read_csv('tag_audit.csv'); print(d.groupby('tag').correct.mean(), d.correct.mean())"
"""
import argparse
import csv
import random
import sys

import pandas as pd

from skill_matching import SKILL_TAXONOMY, tag_issue_skills

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=5, help="samples per tag")
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()

df = pd.read_csv("../data/issues.csv", low_memory=False)
df["text"] = df.title.fillna("") + " " + df.body.fillna("")
rng = random.Random(args.seed)

by_tag = {t: [] for t in SKILL_TAXONOMY}
for uid, repo, title, text in zip(df.unique_id, df.repo_name, df.title.fillna(""), df.text):
    for t in tag_issue_skills(text):
        by_tag[t].append((uid, repo, title))

w = csv.writer(sys.stdout)
w.writerow(["tag", "unique_id", "title", "correct"])
for tag, items in by_tag.items():
    for uid, repo, title in rng.sample(items, min(args.n, len(items))):
        w.writerow([tag, uid, title[:90], ""])
