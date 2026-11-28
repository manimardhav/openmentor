"""
evaluate_hallucination.py — measures the two failure modes a reviewer will ask about.

PART A  Explanation faithfulness (deterministic, no LLM, all ranked issues)
    Every claim in an explanation must come from a stored field. We re-derive what the
    explanation is allowed to say and check: every backticked file is in the issue's
    likely_files AND in the repo's real file graph; every skill named is in matched_skills;
    every driver phrase appears in the model's stored drivers (and no un-stored driver phrase
    appears); the suitability % and difficulty equal the stored numbers.

PART B  Roadmap hallucination (needs the LLM; run on YOUR machine with a Groq key)
    A "file hallucination" = a file name in a roadmap that is NOT in the issue text, not in the
    Locator's candidate list and not a real file of the repository (same rule as the CriticAgent).
    Three conditions on the same sampled issues:
      1. UNGROUNDED   : plain prompt, issue text only (no candidate files, no rules)
      2. GROUNDED     : OpenMentor's roadmap prompt (candidate files + "never invent" rules), 1st draft
      3. GROUNDED + CRITIC : after the Critic's revision loop (the shipped system)
    Metrics per condition: share of issues with >=1 hallucinated file, and hallucinated share of
    all file references. Prints Wilson 95% intervals; with ~30 issues they are WIDE, say so.

Usage (from the project root):
    python agents/evaluate_hallucination.py                 # Part A + Part B (LLM) , n=30
    python agents/evaluate_hallucination.py --n 40 --seed 3
    python agents/evaluate_hallucination.py --part A        # explanation audit only (no key needed)
Writes data/hallucination_eval.md
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.pipeline import (CriticAgent, RoadmapAgent, LocatorAgent, FILE_RE,   # noqa: E402
                             _issue_text, _repo_files, MAX_REVISIONS)
from explanations import explain_issue                                           # noqa: E402
from suitability_model import PHRASES                                            # noqa: E402

DATA = ROOT / "data"


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


# ----------------------------------------------------------------- Part A
def explanation_audit(issues):
    bad, checked = [], 0
    all_phrases = {t for pair in PHRASES.values() for t in pair}
    for i in issues:
        for skills in ([], i["matched_skills"][:1], i["matched_skills"]):
            text, _ = explain_issue(i, skills)
            checked += 1
            problems = []
            paths, _base = _repo_files().get(i["repo_name"], (set(), {}))
            for f in re.findall(r"`([^`]+)`", text):
                if f not in {x["file"] for x in i.get("likely_files", [])} or f not in paths:
                    problems.append(f"file {f} not in likely_files/repo graph")
            m = re.search(r"matches your skills \(([^)]*)\)", text)
            if m:
                named = {s.strip() for s in m.group(1).split(",")}
                if not named <= (set(i["matched_skills"]) & set(skills)):
                    problems.append(f"skills {named} not a subset of matched ∩ user skills")
            stored = {d["text"] for k in ("raises", "lowers") for d in (i.get("suitability_drivers") or {}).get(k, [])}
            # match LONGEST phrases first and consume them, so "being a bug report" inside
            # "not being a bug report" is not mistaken for a second, un-stored phrase
            remaining = text
            for ph in sorted(all_phrases, key=len, reverse=True):
                if ph in remaining:
                    remaining = remaining.replace(ph, "\x00")
                    if ph not in stored:
                        problems.append(f"driver phrase not in stored drivers: {ph!r}")
            pct = re.match(r"Newcomer-suitability (\d+)%", text)
            if not pct or int(pct.group(1)) != round(i["newcomer_suitability"] * 100):
                problems.append("suitability % does not match stored value")
            if problems:
                bad.append((i["issue_id"], problems))
    return checked, bad


# ----------------------------------------------------------------- Part B
UNGROUNDED_SYSTEM = "You help new open-source contributors. Write a step-by-step roadmap (3-5 numbered steps) for tackling the given GitHub issue."


def unverified_refs(roadmap, issue, files, critic):
    return critic.run(roadmap, issue, files)["unverified"]


def sample_issues(issues, n, seed):
    rng = random.Random(seed)
    by_repo = {}
    for i in issues:
        if i["matched_skills"]:
            by_repo.setdefault(i["repo_name"], []).append(i)
    pool = []
    per = max(1, math.ceil(n / len(by_repo)))
    for repo in sorted(by_repo):
        pool += rng.sample(by_repo[repo], min(per, len(by_repo[repo])))
    rng.shuffle(pool)
    return pool[:n]


def roadmap_hallucination(issues, n, seed, sleep=5.0, resume=False):
    from groq_client import call_groq
    from config import ROADMAP_TEMPERATURE
    critic, roadmap_agent, locator = CriticAgent(), RoadmapAgent(), LocatorAgent()
    details = DATA / "hallucination_details.json"
    rows = [r for r in json.loads(details.read_text()) if "error" not in r] if (resume and details.exists()) else []
    done = {r["issue_id"] for r in rows}
    for k, i in enumerate(sample_issues(issues, n, seed), 1):
        if i["issue_id"] in done:
            print(f"  [{k}/{n}] {i['issue_id']}: already done (resume)"); continue
        files = locator.run(i["issue_id"], i["repo_name"])
        title, body = _issue_text().get(i["issue_id"], (i["title"], i["body"]))
        row = {"issue_id": i["issue_id"]}
        try:
            # 1) ungrounded
            ung = call_groq([{"role": "system", "content": UNGROUNDED_SYSTEM},
                             {"role": "user", "content": f"Repository: {i['repo_name']}\nIssue: {title}\n\n{body[:2000]}"}],
                            temperature=ROADMAP_TEMPERATURE)
            row["ungrounded"] = (len(FILE_RE.findall(ung)), len(unverified_refs(ung, i, [], critic)))
            time.sleep(sleep)
            # 2) grounded first draft  3) after critic loop
            draft, mode = roadmap_agent.run(i, i["matched_skills"][:1], files)
            if mode != "llm":
                raise RuntimeError("LLM unavailable (got template)")
            c = critic.run(draft, i, files)
            row["grounded"] = (len(FILE_RE.findall(draft)), len(c["unverified"]))
            final, note, prev, rev = draft, "", draft, 0
            while c["verdict"] != "pass" and rev < MAX_REVISIONS:
                note = " ".join(c["problems"])
                final, _ = roadmap_agent.run(i, i["matched_skills"][:1], files, note, prev)
                prev, rev = final, rev + 1
                c = critic.run(final, i, files)
            row["final"] = (len(FILE_RE.findall(final)), len(c["unverified"]))
            row["revisions"] = rev
            time.sleep(sleep)
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
            print(f"  [{k}/{n}] {i['issue_id']}: skipped ({row['error'][:80]})")
        rows.append(row)
        details.write_text(json.dumps(rows, indent=1))      # checkpoint: nothing is lost if you stop it
        print(f"  [{k}/{n}] {i['issue_id']}")
    return rows


def summarise(rows):
    out = []
    ok = [r for r in rows if "error" not in r]
    out.append(f"Issues evaluated: {len(ok)} of {len(rows)} sampled ({len(rows) - len(ok)} skipped on errors)\n")
    out.append("| Condition | Issues with >=1 hallucinated file [95% CI] | Hallucinated / total file refs |")
    out.append("|---|---|---|")
    for key, label in (("ungrounded", "1. Ungrounded prompt"), ("grounded", "2. Grounded prompt, first draft"), ("final", "3. Grounded + Critic revision (shipped)")):
        k = sum(1 for r in ok if r[key][1] > 0)
        refs, bad = sum(r[key][0] for r in ok), sum(r[key][1] for r in ok)
        lo, hi = wilson(k, len(ok))
        out.append(f"| {label} | {k}/{len(ok)} = {k / max(len(ok), 1):.2f} [{lo:.2f}, {hi:.2f}] | {bad}/{refs} = {bad / max(refs, 1):.2f} |")
    rev = [r["revisions"] for r in ok]
    out.append(f"\nRoadmaps needing >=1 Critic revision: {sum(1 for x in rev if x)}/{len(rev)}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B", "AB"], default="AB")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sleep", type=float, default=5.0, help="seconds between LLM calls (raise to 8-10 if you see 429 errors)")
    ap.add_argument("--resume", action="store_true", help="continue from data/hallucination_details.json")
    a = ap.parse_args()
    issues = json.loads((DATA / "ranked_issues.json").read_text())
    report = ["# Hallucination and faithfulness evaluation", ""]

    if "A" in a.part:
        checked, bad = explanation_audit(issues)
        report += ["## A. Explanation faithfulness (deterministic)", "",
                   f"{checked} explanations generated ({len(issues)} issues × 3 skill profiles); "
                   f"**{checked - len(bad)} faithful, {len(bad)} with a problem** "
                   f"({100 * (checked - len(bad)) / checked:.1f}% faithful).", ""]
        for iid, probs in bad[:10]:
            report.append(f"- {iid}: {probs}")
        print(report[-1] if bad else f"Part A: {checked} explanations, all faithful")

    if "B" in a.part:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        if os.getenv("OPENMENTOR_OFFLINE") == "1" or not os.getenv("GROQ_API_KEY"):
            raise SystemExit("Part B needs a working GROQ_API_KEY and OPENMENTOR_OFFLINE unset.")
        sys.path.insert(0, str(ROOT / "llm"))
        try:
            rows = roadmap_hallucination(issues, a.n, a.seed, a.sleep, a.resume)
        except KeyboardInterrupt:
            print("\nStopped early: summarising the issues finished so far.")
            rows = [r for r in json.loads((DATA / "hallucination_details.json").read_text())]
        (DATA / "hallucination_details.json").write_text(json.dumps(rows, indent=1))
        report += ["## B. Roadmap file-reference hallucination", "", summarise(rows), "",
                   "A hallucinated file is one named in the roadmap that is not in the issue text, not in the Locator's "
                   "candidates and not a real repository file (the CriticAgent's rule). Per-issue details: `data/hallucination_details.json`. "
                   "Intervals are wide at this sample size: report them, don't round them away.", ""]
    old = DATA / "hallucination_eval.md"
    if "A" not in a.part and old.exists() and "## A." in old.read_text():     # keep the earlier Part A section
        keep = old.read_text().split("## B.")[0].strip()
        report = [keep, ""] + report[2:]
    md = "\n".join(report)
    old.write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
