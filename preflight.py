"""
preflight.py — run this ONCE before the tester session:   python preflight.py

It exercises the parts that could not be tested without your internet / API keys:
  1. data files present and consistent (9 repos, unique ids)
  2. GROQ key works (one tiny call)
  3. the LIVE agent pipeline end to end on 3 real issues (LLM roadmap + Critic verdict)
  4. GitHub profile lookup (rate limits on shared networks are normal: add GITHUB_TOKEN to .env)
  5. port 5001 is free
Prints PASS / WARN / FAIL for each, with the fix for anything that is not PASS.
"""
import json
import os
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
for sub in ("llm", "scoring", "interface"):
    sys.path.insert(0, str(ROOT / sub))

results = []


def report(status, name, detail=""):
    results.append(status)
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))


def check_data():
    try:
        import pandas as pd
        ranked = json.loads((ROOT / "data" / "ranked_issues.json").read_text())
        repos = {r["repo_name"] for r in ranked}
        ids = [r["issue_id"] for r in ranked]
        iss = pd.read_csv(ROOT / "data" / "issues.csv", low_memory=False)
        assert len(ids) == len(set(ids)), "duplicate issue ids"
        assert not iss["unique_id"].duplicated().any(), "unique_id not unique"
        assert all("likely_files" in r and "suitability_drivers" in r for r in ranked), "ranked file is from the OLD pipeline; run: python llm/run_pipeline.py"
        report("PASS", "data", f"{len(ranked)} ranked issues, {len(repos)} repos, ids unique")
    except Exception as e:
        report("FAIL", "data", f"{e}")


def check_groq():
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        if not os.getenv("GROQ_API_KEY"):
            return report("FAIL", "Groq key", "GROQ_API_KEY missing in .env")
        from groq_client import call_groq
        t = time.time()
        out = call_groq([{"role": "user", "content": "Reply with the single word OK."}], temperature=0.0, max_tokens=300)
        report("PASS" if out.strip() else "WARN", "Groq call", f"{time.time() - t:.1f}s, reply={out.strip()[:20]!r}")
    except Exception as e:
        report("FAIL", "Groq call", f"{type(e).__name__}: {e} (check key, network, and the model name in llm/config.py)")


def check_pipeline():
    try:
        from agents.pipeline import Orchestrator
        ranked = json.loads((ROOT / "data" / "ranked_issues.json").read_text())
        orch = Orchestrator(ranked)
        sample = [next(i for i in ranked if i["repo_name"] == r and i["matched_skills"]) for r in ("pandas-dev/pandas", "helm/helm", "vuejs/core")]
        modes = []
        for i in sample:
            t = time.time()
            res = orch.run_for_issue(i["issue_id"], i["matched_skills"][:1], 0.3)
            modes.append(res["roadmap_mode"])
            print(f"      {i['issue_id']:<28} mode={res['roadmap_mode']:<8} critic={res['critic']['verdict']:<5} "
                  f"revisions={res['revisions_used']} {time.time() - t:.1f}s")
        if all(m == "llm" for m in modes):
            report("PASS", "live agent pipeline", "LLM roadmaps + Critic working on 3 repos")
        else:
            report("WARN", "live agent pipeline", f"modes={modes}: the LLM was not used (key/network?) — the app still works with template roadmaps")
    except Exception as e:
        report("FAIL", "live agent pipeline", f"{type(e).__name__}: {e}")


def check_github():
    try:
        from agents.pipeline import ProfileAgent
        p = ProfileAgent().run(github_username="octocat")
        if p["source"].startswith("github"):
            report("PASS", "GitHub profile import", f"level={p['level']}, {p['evidence'][:1]}")
        else:
            report("WARN", "GitHub profile import", f"{p['evidence']} (testers can still describe themselves in text)")
    except Exception as e:
        report("WARN", "GitHub profile import", f"{type(e).__name__}: {e}")


def check_port():
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 5001))
        report("PASS", "port 5001 free")
    except OSError:
        report("WARN", "port 5001 busy", "another server is running; stop it or you may test an old version")
    finally:
        s.close()


if __name__ == "__main__":
    print("OpenMentor preflight\n")
    check_data(); check_port(); check_groq(); check_pipeline(); check_github()
    print()
    if "FAIL" in results:
        print("RESULT: FAIL — fix the FAIL lines above before the session.")
        sys.exit(1)
    print("RESULT: ready." + ("  (WARNs are non-blocking: see lines above)" if "WARN" in results else ""))
