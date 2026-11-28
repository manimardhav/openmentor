"""
content_features.py — creation-time CONTENT features of an issue (all exist the moment it
is opened, for open and closed issues alike). Feature list was fixed BEFORE evaluating,
following the content dimension of prior GFI-recommendation work, and evaluated once
(leave-one-repo-out) in evaluate_paper.py — no feature search.
"""
import re

import file_locator

CONTENT_COLUMNS = [
    "text_length", "first_contribution_label", "has_code_block", "has_traceback",
    "is_doc", "is_enhancement", "is_bug", "n_labels", "n_urls", "mentioned_paths",
]
_URL = re.compile(r"https?://\S+")
_TRACE = re.compile(r"Traceback \(most recent call last\)|\bat .*\(.*:\d+:\d+\)|panic:|Exception in|\bError:", re.I)
_DOC = re.compile(r"\b(docs?|documentation|typo|docstring|readme|tutorial)\b", re.I)
_ENH = re.compile(r"\b(enh|enhancement|feature|rfc|proposal|suggestion|idea|support for)\b", re.I)
_BUG = re.compile(r"\b(bug|crash|regression|fail(?:s|ed|ure)?|broken|incorrect|wrong|error|exception)\b", re.I)


def content_feature_row(issue: dict) -> dict:
    title, body = issue.get("title", ""), issue.get("body", "")
    labels = " ".join(issue.get("labels", []))
    head = f"{title} {labels}"
    from features import text_length_feature, first_contribution_label_feature  # avoid cycle at import time
    return {
        "text_length": text_length_feature(body),
        "first_contribution_label": first_contribution_label_feature(issue.get("labels", [])),
        "has_code_block": float("```" in body or "\n    " in body),
        "has_traceback": float(bool(_TRACE.search(body))),
        "is_doc": float(bool(_DOC.search(head))),
        "is_enhancement": float(bool(_ENH.search(head))),
        "is_bug": float(bool(_BUG.search(head))),
        "n_labels": min(len(issue.get("labels", [])), 5) / 5,
        "n_urls": min(len(_URL.findall(body)), 5) / 5,
        "mentioned_paths": file_locator.mentioned_paths(body),
    }
