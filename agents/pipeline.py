"""
agents/pipeline.py — OpenMentor's multi-agent pipeline.

Six single-purpose agents share one `state` dict (a "blackboard") and an
Orchestrator runs them in order, recording a TRACE of what each agent did
(input summary, output summary, status, milliseconds). The trace is shown in the UI,
so a reader can see the system working agent by agent.

    ProfileAgent  ──►  MatcherAgent  ──►  LocatorAgent  ──►  ExplainerAgent
                                                                  │
                                       CriticAgent ◄── RoadmapAgent
                                          │   ▲
                                          └───┘  (rejects ungrounded files, asks for a revision)

Design rules (interview answers):
  * Each agent is DETERMINISTIC code except RoadmapAgent, the only one that calls an LLM.
    Where a plain function is enough, we don't use an LLM: cheaper, testable, auditable.
  * The CriticAgent is the guard against hallucination: every file path in a roadmap must
    be in the issue text, in the Locator's predictions, or in the repository's real
    dependency graph; otherwise it is flagged and (when an LLM is available) the roadmap is
    sent back with the exact problem — a retry-with-correction loop, max 2 rounds.
  * Everything degrades gracefully: no GitHub, no Groq key, no network -> the pipeline still
    produces a roadmap (template built from the Locator evidence) and says so.
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for sub in ("scoring", "llm", "interface"):
    sys.path.insert(0, str(ROOT / sub))

from file_locator import predict_files, _indices          # noqa: E402
from skill_matching import tag_issue_skills, tag_profile_skills   # noqa: E402
from explanations import explain_issue                     # noqa: E402

DATA = ROOT / "data"
MAX_REVISIONS = 2
FILE_RE = re.compile(r"[\w\-./]+\.(?:py|pyx|js|jsx|ts|tsx|go|rb|java|c|h|cpp|hpp|rs|php|cs|kt|md|yaml|yml|json|toml|cfg|txt)\b")


# ------------------------------------------------------------------ helpers
@lru_cache(maxsize=1)
def _issue_text() -> dict:
    """unique_id -> (title, full body), from the source data (ranked_issues.json stores a
    600-char excerpt; the Locator and the LLM should see the full text)."""
    df = pd.read_csv(DATA / "issues.csv", usecols=["unique_id", "title", "body"], low_memory=False)
    return {u: (str(t) if pd.notna(t) else "", str(b) if pd.notna(b) else "")
            for u, t, b in zip(df.unique_id, df.title, df.body)}


@lru_cache(maxsize=1)
def _repo_files() -> dict:
    """repo -> (set of full paths, {basename: [paths]})"""
    out = {}
    for repo, idx in _indices().items():
        by_base = {}
        for p in idx.paths:
            by_base.setdefault(p.rsplit("/", 1)[-1], []).append(p)
        out[repo] = (set(idx.paths), by_base)
    return out


class Trace:
    def __init__(self):
        self.steps = []

    def record(self, agent, action, inp, out, status, ms):
        self.steps.append({"agent": agent, "action": action, "input": inp, "output": out,
                           "status": status, "ms": round(ms)})


def _timed(trace, agent, action, inp, fn):
    t = time.time()
    try:
        result, out_summary, status = fn()
    except Exception as e:  # an agent failing must never take the whole pipeline down
        trace.record(agent, action, inp, f"{type(e).__name__}: {e}", "error", (time.time() - t) * 1000)
        raise
    trace.record(agent, action, inp, out_summary, status, (time.time() - t) * 1000)
    return result


# ------------------------------------------------------------------ agents
class ProfileAgent:
    """Turns 'who you are' into (skills, level). Sources: free text and/or a GitHub username.
    Skills are the SAME taxonomy tags the issues are tagged with, so matching is apples to apples.
    The level is a ROUGH heuristic and is shown as editable, never silently trusted."""
    name = "ProfileAgent"

    def run(self, github_username: str = "", text: str = "") -> dict:
        blob, evidence, source, languages, level = text or "", [], "text", [], None
        user = (github_username or "").strip().lstrip("@")
        if user:
            try:
                info = self._github(user)
                blob += " " + info["blob"]
                languages, evidence = info["languages"], info["evidence"]
                level, source = info["level"], ("github+text" if text else "github")
            except urllib.error.HTTPError as e:
                why = {403: "rate limit reached — add GITHUB_TOKEN to .env for 5,000 requests/hour", 404: "no such user"}.get(e.code, f"HTTP {e.code}")
                evidence.append(f"GitHub lookup failed ({why}); using your text only.")
            except urllib.error.URLError as e:
                evidence.append(f"GitHub lookup failed (network/SSL problem: {e.reason}); using your text only.")
            except Exception as e:
                evidence.append(f"GitHub lookup failed ({type(e).__name__}); using your text only.")
        # users type plurals ("dataframes", "tests"); the taxonomy matches whole words, so tag a
        # de-pluralised copy as well
        skills = sorted(tag_profile_skills(blob))
        return {"skills": skills, "level": level if level is not None else 0.3,
                "level_is_estimate": level is not None, "source": source,
                "languages": languages, "evidence": evidence}

    @staticmethod
    def _github(user: str) -> dict:
        def get(url):
            req = urllib.request.Request(url, headers={"User-Agent": "OpenMentor", "Accept": "application/vnd.github+json"})
            token = os.getenv("GITHUB_TOKEN")
            if token:
                req.add_header("Authorization", f"Bearer {token}")
            try:    # python.org builds on macOS often lack CA certificates; certifi (installed with groq/httpx) fixes it
                import certifi
                os.environ.setdefault("SSL_CERT_FILE", certifi.where())
            except Exception:
                pass
            with urllib.request.urlopen(req, timeout=8) as r:
                return json.load(r)
        profile = get(f"https://api.github.com/users/{user}")
        repos = get(f"https://api.github.com/users/{user}/repos?per_page=100&sort=pushed")
        own = [r for r in repos if not r.get("fork")]
        langs = {}
        for r in own:
            if r.get("language"):
                langs[r["language"]] = langs.get(r["language"], 0) + 1
        blob = " ".join(f"{r['name']} {r.get('description') or ''} {' '.join(r.get('topics', []))}" for r in own)
        created = datetime.fromisoformat(profile["created_at"].replace("Z", "+00:00"))
        years = (datetime.now(timezone.utc) - created).days / 365
        level = round(min(0.1 + 0.03 * min(len(own), 15) + 0.05 * min(years, 6), 0.8), 2)
        top = sorted(langs.items(), key=lambda kv: -kv[1])[:4]
        return {"blob": blob, "languages": [l for l, _ in top], "level": level,
                "evidence": [f"{len(own)} original repos, account age {years:.1f} years",
                             "top languages: " + (", ".join(f"{l} ({n})" for l, n in top) or "none public")]}


class MatcherAgent:
    """Ranks issues for the profile with the deployed model + live skill match."""
    name = "MatcherAgent"

    def run(self, all_issues, skills, level, repos=None, n=5):
        from ranking_service import filter_and_rank
        ranked = filter_and_rank(all_issues, repos=repos, contributor_skills=skills,
                                 experience_level=level, min_matches=1)
        return ranked[:n]


class LocatorAgent:
    """Predicts which files an issue concerns, from its text and the repo's real file graph."""
    name = "LocatorAgent"

    def run(self, issue_id: str, repo: str, k: int = 3) -> list[dict]:
        title, body = _issue_text().get(issue_id, ("", ""))
        return predict_files(repo, title, body, k=k)


class ExplainerAgent:
    name = "ExplainerAgent"

    def run(self, issue: dict, skills: list[str]):
        return explain_issue(issue, skills)


class RoadmapAgent:
    """The ONLY LLM agent. Gets the issue plus the Locator's candidate files; writes a
    3-5 step roadmap in a strict line format the UI parses. Falls back to a deterministic
    template (clearly labelled) when no LLM is reachable."""
    name = "RoadmapAgent"

    SYSTEM = (
        "You help new open-source contributors start a specific GitHub issue. Write 3-5 "
        "concrete steps.\nRules:\n"
        "1. Output EXACTLY one step per line, no preamble, in this format: "
        "N. **Short title** | one-sentence detail | ~time estimate\n"
        "2. You may mention a file ONLY if it is named in the issue or listed under "
        "'Candidate files'. Never invent file or function names.\n"
        "3. Candidate files are PREDICTIONS from the issue text and repository structure; "
        "say 'likely' and tell the contributor to confirm by searching the repo.\n"
        "4. If the issue lacks the detail for a step, say so instead of guessing.\n"
        "5. No generic advice ('read the docs') without saying what to look for."
    )

    def run(self, issue: dict, skills: list[str], files: list[dict], revision_note: str = "", previous: str = "") -> tuple[str, str]:
        title, body = _issue_text().get(issue["issue_id"], (issue["title"], issue["body"]))
        if os.getenv("OPENMENTOR_OFFLINE") == "1":
            return self._template(issue, files, body), "template"
        try:
            from groq_client import call_groq
            from config import ROADMAP_TEMPERATURE
            cand = "\n".join(f"- {f['file']} (matched terms: {', '.join(f['matched_terms']) or 'n/a'})" for f in files) or "(none found)"
            user = (f"Repository: {issue['repo_name']}\nIssue title: {title}\n\nIssue description:\n{body[:2000]}\n\n"
                    f"Candidate files:\n{cand}\n\nSkills this issue needs: {', '.join(issue.get('matched_skills', [])) or 'not specified'}\n"
                    f"Contributor skills: {', '.join(skills) or 'not specified'}")
            messages = [{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": user}]
            if revision_note:
                messages += [{"role": "assistant", "content": previous},
                             {"role": "user", "content": f"Problem with that roadmap: {revision_note}\nRewrite it, fixing this, same format."}]
            return call_groq(messages, temperature=ROADMAP_TEMPERATURE), "llm"
        except Exception:
            return self._template(issue, files, body), "template"

    @staticmethod
    def _template(issue, files, body) -> str:
        f = [x["file"] for x in files]
        has_code = "```" in body or "\n    " in body
        lines = [
            "1. **Reproduce it** | " + ("Run the code sample in the issue and confirm you see the reported behaviour." if has_code
                                       else "The issue has no code sample, so first write a minimal script that shows the problem.") + " | ~30 min",
        ]
        if f:
            terms = ", ".join(files[0]["matched_terms"][:3]) or "the issue's key terms"
            lines.append(f"2. **Start in the likely file** | Open `{f[0]}` (a prediction based on '{terms}'; confirm by searching the repo for those terms). | ~20 min")
        else:
            lines.append("2. **Find the code** | Search the repository for the key terms in the issue title to locate the responsible module. | ~30 min")
        if len(f) > 1:
            lines.append(f"3. **Check neighbouring files** | Also look at {', '.join('`' + x + '`' for x in f[1:])} for related logic or callers. | ~20 min")
        lines.append("4. **Make a minimal fix with a test** | Change as little as possible and add or adapt a test that fails before and passes after. | ~45 min")
        lines.append("5. **Open a pull request** | Reference the issue number and follow the project's CONTRIBUTING guide. | ~15 min")
        return "\n".join(f"{i + 1}.{l.split('.', 1)[1]}" for i, l in enumerate(lines))


class CriticAgent:
    """Audits a roadmap against ground truth: the issue text, the Locator's predictions and the
    repository's real file list. Returns a verdict plus the exact problems for a revision."""
    name = "CriticAgent"

    def run(self, roadmap: str, issue: dict, files: list[dict]) -> dict:
        title, body = _issue_text().get(issue["issue_id"], (issue["title"], issue["body"]))
        issue_files = set(FILE_RE.findall(f"{title}\n{body}"))
        predicted = {f["file"] for f in files}
        all_paths, by_base = _repo_files().get(issue["repo_name"], (set(), {}))
        checked, unverified = [], []
        for tok in sorted(set(FILE_RE.findall(roadmap))):
            base = tok.rsplit("/", 1)[-1]
            if tok in issue_files or base in {p.rsplit("/", 1)[-1] for p in issue_files}:
                status = "in_issue"
            elif tok in predicted or base in {p.rsplit("/", 1)[-1] for p in predicted}:
                status = "predicted"
            elif tok in all_paths or base in by_base:
                status = "in_repo"
            else:
                status = "unverified"
                unverified.append(tok)
            checked.append({"file": tok, "status": status})
        steps = len(re.findall(r"^\s*\d+\.\s", roadmap, flags=re.M))
        problems = []
        if unverified:
            problems.append(f"These file names are not in the issue, the candidate list or the repository: {unverified}. Remove them or say the file is unknown.")
        if not 3 <= steps <= 5:
            problems.append(f"Expected 3-5 numbered steps, found {steps}.")
        return {"verdict": "pass" if not problems else "warn", "files_checked": checked,
                "unverified": unverified, "steps": steps, "problems": problems}


# ------------------------------------------------------------------ orchestrator
BEFORE_STEPS = [
    ("Check it is still free", "Read the whole issue thread, confirm nobody is assigned or has an open pull request, then comment that you would like to work on it.", "~10 min"),
    ("Set up the project", "Fork and clone the repository, follow its CONTRIBUTING guide to install the development dependencies, and run the existing tests once to confirm a clean starting point.", "~45 min"),
]
AFTER_STEPS = [
    ("Respond to review", "Maintainers usually ask for changes; reply politely, push updates to the same branch, and ask a question if feedback is unclear.", "~30 min"),
]


def wrap_workflow(core: str) -> str:
    """Places the 3-5 issue-specific steps (written by the Roadmap agent and verified by the Critic)
    inside the workflow a first-time contributor also needs: claim and set up first, respond to review
    last. The generic steps name no files, so they cannot add unverified references."""
    n, out = 0, ["## Before you code"]
    for t, d, m in BEFORE_STEPS:
        n += 1; out.append(f"{n}. **{t}** | {d} | {m}")
    out.append("## The fix (specific to this issue)")
    for line in core.splitlines():
        if re.match(r"^\s*\d+\.\s", line):
            n += 1; out.append(f"{n}." + line.split(".", 1)[1])
    out.append("## After the fix")
    for t, d, m in AFTER_STEPS:
        n += 1; out.append(f"{n}. **{t}** | {d} | {m}")
    return "\n".join(out)


class Orchestrator:
    def __init__(self, all_issues: list[dict]):
        self.all_issues = all_issues
        self.by_id = {i["issue_id"]: i for i in all_issues}
        self.profile, self.matcher, self.locator = ProfileAgent(), MatcherAgent(), LocatorAgent()
        self.explainer, self.roadmap, self.critic = ExplainerAgent(), RoadmapAgent(), CriticAgent()

    def build_profile(self, github_username="", text=""):
        trace = Trace()
        prof = _timed(trace, "ProfileAgent", "infer skills + level",
                      f"github={github_username or '-'}, text={len(text)} chars",
                      lambda: (lambda p: (p, f"{len(p['skills'])} skills, level {p['level']}"
                                          f"{' (estimate)' if p['level_is_estimate'] else ''}", "ok"))(self.profile.run(github_username, text)))
        prof["trace"] = trace.steps
        return prof

    def run_for_issue(self, issue_id: str, skills: list[str], experience: float = 0.3) -> dict:
        trace = Trace()
        issue = self.by_id.get(issue_id)
        if issue is None:
            raise KeyError(issue_id)

        # 1. Matcher: where does this issue rank for this profile?
        def _match():
            ranked = self.matcher.run(self.all_issues, skills, experience, repos=[issue["repo_name"]], n=10_000)
            pos = next((k + 1 for k, r in enumerate(ranked) if r["issue_id"] == issue_id), None)
            return ranked, (f"rank {pos} of {len(ranked)} in {issue['repo_name']}" if pos else "not in the shortlist for these skills"), "ok"
        ranked = _timed(trace, "MatcherAgent", "rank issues for profile", f"skills={skills or '-'}, level={experience}", _match)
        scored = next((r for r in ranked if r["issue_id"] == issue_id), issue)

        # 2. Locator
        files = _timed(trace, "LocatorAgent", "predict files from issue text", issue["title"][:60],
                       lambda: (lambda f: (f, ", ".join(x["file"].rsplit("/", 1)[-1] for x in f) or "no confident match", "ok" if f else "empty"))(
                           self.locator.run(issue_id, issue["repo_name"])))

        # 3. Explainer
        scored = dict(scored, likely_files=files)
        explanation, referenced = _timed(trace, "ExplainerAgent", "explain the ranking", "model drivers + skills + files",
                                         lambda: (lambda e: (e, f"uses fields: {', '.join(e[1])}", "ok"))(self.explainer.run(scored, skills)))

        # 4/5. Roadmap <-> Critic loop
        roadmap, mode, critic, revisions = "", "template", {}, 0
        note, prev = "", ""
        for attempt in range(MAX_REVISIONS + 1):
            roadmap, mode = _timed(trace, "RoadmapAgent", "write roadmap" if attempt == 0 else f"revise roadmap (round {attempt})",
                                   "issue + candidate files" + (f" + critic feedback" if note else ""),
                                   lambda: (lambda r: (r, f"{len(r[0].splitlines())} lines via {r[1]}", "ok"))(self.roadmap.run(scored, skills, files, note, prev)))
            critic = _timed(trace, "CriticAgent", "audit roadmap vs repo", f"{len(roadmap)} chars",
                            lambda: (lambda c: (c, c["verdict"] + (f": {c['problems'][0][:70]}" if c["problems"] else
                                                                  f" ({len(c['files_checked'])} files verified)"), "ok" if c["verdict"] == "pass" else "warn"))(
                                self.critic.run(roadmap, issue, files)))
            if critic["verdict"] == "pass" or mode == "template":
                break
            note, prev = " ".join(critic["problems"]), roadmap
            revisions += 1

        core = roadmap
        roadmap = wrap_workflow(core)       # beginner workflow around the Critic-checked core steps
        return {"issue_id": issue_id, "likely_files": files, "explanation": explanation,
                "features_referenced": referenced, "roadmap": roadmap, "roadmap_core": core, "roadmap_mode": mode,
                "critic": critic, "revisions_used": revisions,
                "remaining_warnings": critic.get("problems", []), "trace": trace.steps}
