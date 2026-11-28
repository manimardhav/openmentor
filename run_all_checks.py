#!/usr/bin/env python
"""
run_all_checks.py -- ONE command that re-runs every check and compares it with the numbers in the paper.

    python run_all_checks.py              # about 2 minutes, no API key needed
    python run_all_checks.py --llm        # also the live roadmap hallucination test (needs GROQ_API_KEY, 15-30 min)

Run it from the project root (the folder containing README.md), inside your activated venv.
It writes data/final_results_report.md. Send that file (or the block printed at the end) to your assistant.
Each line says OK (matches the paper), DIFF (differs: do NOT edit the paper by hand, send the report) or FAIL.
"""
import argparse, os, platform, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
lines, bad = [], []

def run(cmd, cwd=ROOT, timeout=7200):
    t = time.time()
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + "\n" + p.stderr), time.time() - t

def report(status, name, detail=""):
    if status in ("FAIL", "DIFF"): bad.append(name)
    line = f"[{status:4}] {name}" + (f" -- {detail}" if detail else "")
    lines.append(line); print(line, flush=True)

def close(a, b, tol=0.0015): return abs(float(a) - float(b)) <= tol

def table_row(md, label):
    for ln in md.splitlines():
        if ln.startswith("|") and label in ln.split("|")[1]:
            return [c.strip() for c in ln.strip().strip("|").split("|")]
    return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--llm", action="store_true"); ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    print(f"OpenMentor full check | python {platform.python_version()} | {platform.platform()}\n")

    # 1. tests
    rc, out, dt = run([PY, "-m", "pytest", "-q", "tests"])
    m = re.search(r"(\d+) passed", out); fail = re.search(r"(\d+) failed", out)
    report("OK" if rc == 0 and m else "FAIL", "automated tests", f"{m.group(1) if m else '?'} passed" + (f", {fail.group(1)} failed" if fail else "") + f" ({dt:.0f}s)")
    if rc != 0: print(out[-1500:])
    if m and m.group(1) != "74": report("DIFF", "test count", f"paper says 74, found {m.group(1)}")

    # 2. precision / lift tables (paper Table V and text)
    rc, out, dt = run([PY, "evaluate_paper.py"], ROOT / "scoring")
    md = (ROOT / "data" / "eval_results.md").read_text() if (ROOT / "data" / "eval_results.md").exists() else ""
    row = table_row(md, "OpenMentor DEPLOYED"); nw = table_row(md, "newest-first")
    if rc != 0 or not row: report("FAIL", "evaluate_paper.py", out[-300:])
    else:
        got = [re.match(r"[\d.]+", row[i]).group(0) for i in (2, 3, 4)]
        ok = [close(g, e) for g, e in zip(got, ("0.300", "0.322", "0.284"))]
        report("OK" if all(ok) else "DIFF", "deployed precision@10/20/50", f"found {'/'.join(got)}; paper 0.300/0.322/0.284")
        n10 = re.match(r"[\d.]+", nw[2]).group(0)
        report("OK" if close(n10, "0.322") else "DIFF", "newest-first precision@10", f"found {n10}; paper 0.322")

    # 3. AUC tables (paper Table III, IV and Fig. 3)
    rc, out, dt = run([PY, "paper_metrics.py"], ROOT / "scoring")
    md = (ROOT / "data" / "paper_metrics.md").read_text() if (ROOT / "data" / "paper_metrics.md").exists() else ""
    expected = {"Deployed model (LORO)": [.378, .300, .322, .889, .640, .620, .657],
                "Time-to-close proxy": [.333, .233, .206, .778, .633, .617, .651],
                "Text length + label": [.289, .267, .217, .778, .473, .453, .495],
                "GFI label": [.089, .122, .128, .333, .515, .493, .540],
                "Newest first": [.467, .322, .250, 1.0, .512, .487, .538],
                "Oldest first": [.089, .144, .128, .333, .488, .467, .510]}
    if rc != 0 or not md: report("FAIL", "paper_metrics.py", out[-300:])
    else:
        for k, exp in expected.items():
            r = table_row(md, k)
            if not r: report("FAIL", f"Table III row {k}", "row missing"); continue
            got = [float(x) for x in r[1:8]]
            report("OK" if all(close(g, e) for g, e in zip(got, exp)) else "DIFF", f"Table III: {k}",
                   "P@5/10/20 Hit@5 AUC CI = " + " ".join(f"{g:.3f}" for g in got) + (f"  (paper: {' '.join(f'{e:.3f}' for e in exp)})" if not all(close(g, e) for g, e in zip(got, exp)) else ""))

    # 4. locator
    rc, out, dt = run([PY, "evaluate_locator.py"], ROOT / "scoring")
    md = (ROOT / "data" / "locator_eval.md").read_text() if (ROOT / "data" / "locator_eval.md").exists() else ""
    r3 = table_row(md, "3")
    if rc != 0 or not r3: report("FAIL", "evaluate_locator.py", out[-300:])
    else: report("OK" if close(r3[1], "0.459") and close(r3[2], "0.026") else "DIFF", "locator file-hit@3 vs random", f"found {r3[1]} vs {r3[2]}; paper 0.459 vs 0.026 (n=2067)")

    # 5. ground-truth automated checks
    rc, out, dt = run([PY, "audit_ground_truth.py"], ROOT / "scoring")
    report("OK" if "AUTOMATED CHECKS: ALL PASS" in out else "FAIL", "ground-truth automated checks", "ALL PASS" if "ALL PASS" in out else out[-300:])
    m = re.search(r"newcomer-resolved (\d+) / (\d+) known", out)
    if m: report("OK" if (m.group(1), m.group(2)) == ("1158", "7105") else "DIFF", "newcomer-resolved / known", f"found {m.group(1)}/{m.group(2)}; paper 1158/7105")

    # 6. explanation faithfulness
    rc, out, dt = run([PY, "agents/evaluate_hallucination.py", "--part", "A"])
    m = re.search(r"(\d+) explanations generated.*?\*\*(\d+) faithful", out, re.S)
    report("OK" if m and m.group(1) == m.group(2) == "1272" else "FAIL", "explanation faithfulness", f"{m.group(2)}/{m.group(1)} faithful" if m else out[-300:])

    # 7. optional live roadmap hallucination test
    if a.llm:
        if not os.getenv("GROQ_API_KEY") and not (ROOT / ".env").exists():
            report("FAIL", "roadmap hallucination (Part B)", "no GROQ_API_KEY / .env")
        else:
            print("Running Part B (slow: rate-limited LLM calls)...", flush=True)
            rc, out, dt = run([PY, "agents/evaluate_hallucination.py", "--part", "B", "--n", str(a.n), "--sleep", "8", "--resume"])
            md = (ROOT / "data" / "hallucination_eval.md").read_text() if (ROOT / "data" / "hallucination_eval.md").exists() else ""
            report("OK" if rc == 0 and "## B." in md else "FAIL", "roadmap hallucination (Part B)", f"{dt/60:.0f} min; see data/hallucination_eval.md")
    else:
        report("SKIP", "roadmap hallucination (Part B)", "run with --llm to measure it")
    report("SKIP", "ground-truth human audit", "manual: fill data/gt_audit_sheet.csv then run: cd scoring && python audit_ground_truth.py --score ../data/gt_audit_sheet.csv")

    tail = ["", f"Summary: {len([l for l in lines if l.startswith('[OK')])} OK, {len([l for l in lines if l.startswith('[SKIP')])} skipped, {len(bad)} problem(s)" + (": " + "; ".join(bad) if bad else " -- everything that can be checked automatically matches the paper.")]
    (ROOT / "data" / "final_results_report.md").write_text("# OpenMentor final results report\n\n```\n" + "\n".join(lines + tail) + "\n```\n"
        + ("\n## Live hallucination result\n\n" + (ROOT / "data" / "hallucination_eval.md").read_text() if a.llm and (ROOT / "data" / "hallucination_eval.md").exists() else ""))
    print("\n".join(tail)); print("\nReport written to data/final_results_report.md")
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(main())
