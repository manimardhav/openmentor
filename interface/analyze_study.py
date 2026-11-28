"""
analyze_study.py — turns data/tester_feedback.jsonl into the Round 1 vs
Round 2 table for the paper's Results section.

Usage (from the project root):
    python interface/analyze_study.py                       # real log
    python interface/analyze_study.py --log some_file.jsonl # any other log

Outputs (printed AND written to data/study_results.md):
  * per-round table: n responses, mean relevance / explanation clarity /
    roadmap usefulness (1-5), % rated clear (clarity >= 4), % would attempt,
    mean estimated minutes, mean ENGAGEMENT seconds on the issue
  * paired per-tester deltas (Round 2 - Round 1) for testers present in both
  * an honest note on what n testers can and cannot show

TERMINOLOGY (matters for reviewers): `actual_seconds_on_issue` is the time
between OPENING an issue and SUBMITTING feedback. It is an *engagement time*
proxy, NOT time-to-first-PR-attempt (nobody is opening a PR in a 15-minute
session). Call it "engagement time" in the paper.
"""

import argparse
import json
import math
from itertools import product
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG = ROOT / "data" / "tester_feedback.jsonl"
OUT_MD = ROOT / "data" / "study_results.md"

RATINGS = ["relevance", "explanation_clarity", "roadmap_usefulness"]


def load(log_path: Path) -> pd.DataFrame:
    rows = [json.loads(l) for l in open(log_path) if l.strip()]
    if not rows:
        raise SystemExit("Log is empty — no responses to analyse yet.")
    df = pd.DataFrame(rows)
    df["round"] = df.get("round", 1)
    df["clear"] = (df["explanation_clarity"] >= 4).astype(int)
    df["would_attempt"] = df["would_attempt"].astype(int)
    return df


def per_round(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("round")
    out = pd.DataFrame({
        "responses": g.size(),
        "testers": g["tester_name"].nunique(),
        "relevance": g["relevance"].mean(),
        "explanation_clarity": g["explanation_clarity"].mean(),
        "roadmap_usefulness": g["roadmap_usefulness"].mean(),
        "pct_clear": 100 * g["clear"].mean(),
        "pct_would_attempt": 100 * g["would_attempt"].mean(),
        "est_minutes": g["estimated_minutes"].mean(),
        "engagement_sec": g["actual_seconds_on_issue"].mean(),
    })
    return out.round(2)


def paired_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """Per-tester mean in each round, only testers who took part in both."""
    cols = RATINGS + ["clear", "would_attempt", "actual_seconds_on_issue"]
    by = df.groupby(["tester_name", "round"])[cols].mean().unstack("round")
    rounds = sorted(df["round"].unique())
    if len(rounds) < 2:
        return pd.DataFrame()
    r1, r2 = rounds[0], rounds[-1]
    both = by.dropna(subset=[(c, r) for c in RATINGS for r in (r1, r2)])
    delta = pd.DataFrame({c: both[(c, r2)] - both[(c, r1)] for c in cols})
    delta.columns = [f"Δ{c}" for c in cols]
    return delta.round(2)


def exact_wilcoxon_min_p(n: int) -> float:
    """Smallest attainable two-sided p of the exact Wilcoxon signed-rank test
    with n non-zero pairs: 2 / 2^n."""
    return 2 / (2 ** n)


def sign_flip_p(deltas: list[float]) -> float:
    """Exact two-sided paired permutation (sign-flip) test on the mean delta.
    Tiny n => enumerate all 2^n sign patterns. No distributional assumptions."""
    d = [x for x in deltas if not math.isnan(x)]
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(sum(d) / n)
    count = sum(
        1 for signs in product([1, -1], repeat=n)
        if abs(sum(s * x for s, x in zip(signs, d)) / n) >= obs - 1e-12
    )
    return count / (2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    ap.add_argument("--label", default="", help="prefix for the output heading (e.g. SYNTHETIC)")
    args = ap.parse_args()

    df = load(Path(args.log))
    table = per_round(df)
    deltas = paired_deltas(df)

    out = [f"# {args.label + ' ' if args.label else ''}Tester study results", "",
           f"Responses: {len(df)} from {df.tester_name.nunique()} testers.", "",
           "## Per-round summary", "", table.to_markdown(), ""]

    if not deltas.empty:
        out += ["## Paired per-tester change (last round minus first round)", "",
                deltas.to_markdown(), ""]
        n = len(deltas)
        out += [f"Paired testers: n = {n}.", ""]
        for col in deltas.columns:
            out.append(f"- {col}: mean {deltas[col].mean():+.2f}, "
                       f"exact sign-flip p = {sign_flip_p(deltas[col].tolist()):.3f}")
        out += ["",
                f"**Statistical caveat.** With n = {n} paired testers the smallest p-value any "
                f"exact paired test can return is {exact_wilcoxon_min_p(n):.4f}. "
                + ("That is above 0.05, so NO result can be called statistically significant. "
                   if exact_wilcoxon_min_p(n) > 0.05 else "")
                + "Report these as descriptive, formative findings with effect sizes, and avoid "
                  "the word 'significant'.", ""]
    else:
        out += ["Only one round present so far — no before/after comparison yet.", ""]

    md = "\n".join(out)
    OUT_MD.write_text(md)
    print(md)


if __name__ == "__main__":
    main()
