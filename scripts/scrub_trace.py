#!/usr/bin/env python3
"""Scrub secrets, personal emails, and local home directory usernames from raw agent traces
(JSONL) WITHOUT rewriting, summarizing, or dropping tool calls/outputs.

Preserves exact JSONL line-by-line replayability required by:
  Neurips-2026-MLIntern-Repro/neurips26-submission-form checks.py (_check_trace_format).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SECRET_PATTERNS = [
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}\b"), "[REDACTED_OPENAI_KEY]"),
    (re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"), "[REDACTED_ANTHROPIC_KEY]"),
    (re.compile(r"\b(?:ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{24,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\bAIza[A-Za-z0-9_-]{35}\b"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"(?i)(wandb[_-]?api[_-]?key\W{1,4})[0-9a-f]{40}\b"), r"\1[REDACTED_WANDB_KEY]"),
    (re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----.*?-----END [A-Z ]+PRIVATE KEY-----", re.S), "[REDACTED_PRIVATE_KEY]"),
    # Redact query-string keys/coupons if any appeared in logs
    (re.compile(r"([?&](?:key|token|secret)=)[^&\"'\s\\]+", re.I), r"\1[REDACTED]"),
    (re.compile(r"(huggingface\.co/coupons/claim/)[A-Za-z0-9_-]+", re.I), r"\1[REDACTED]"),
]

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
EMAIL_OK = re.compile(
    r"(?i)@(?:example\.(?:com|org)|users\.noreply\.github\.com|noreply\.|anthropic\.com$)|^noreply@|^no-reply@"
)
HOME_RE = re.compile(r"(/(?:Users|home))/[A-Za-z0-9._-]{2,}/")


def scrub_text(text: str) -> str:
    out = text
    for rx, repl in SECRET_PATTERNS:
        out = rx.sub(repl, out)
    out = HOME_RE.sub(r"\1/user/", out)

    def _scrub_email(m: re.Match) -> str:
        e = m.group(0)
        if EMAIL_OK.search(e) or re.search(r"\.(png|jpe?g|gif|svg|webp)$", e, re.I):
            return e
        return "redacted@example.com"

    out = EMAIL_RE.sub(_scrub_email, out)
    return out


def scrub_obj(obj):
    if isinstance(obj, str):
        return scrub_text(obj)
    if isinstance(obj, list):
        return [scrub_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub_obj(v) for k, v in obj.items()}
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_jsonl", type=Path)
    ap.add_argument("output_jsonl", type=Path)
    args = ap.parse_args()

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_lines = 0
    with open(args.input_jsonl, "r", encoding="utf-8") as fin, open(args.output_jsonl, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            clean = scrub_obj(row)
            fout.write(json.dumps(clean, ensure_ascii=False) + "\n")
            n_lines += 1

    print(f"[scrub_trace] Scrubbed {n_lines} JSONL records -> {args.output_jsonl}")


if __name__ == "__main__":
    main()
