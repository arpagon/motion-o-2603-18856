#!/usr/bin/env python3
"""Local preflight mirror of Neurips-2026-MLIntern-Repro/neurips26-submission-form checks.py.

Scans a local Space directory (and optional agent trace JSONL) for:
  - Required files: README.md (with results table & verdict), code script != app.py, pinned env, logs/
  - Strongly recommended: results.json with reported+measured keys, uv.lock/Dockerfile, raw trace format
  - Security & PII hygiene: all 8 secret regexes, email addresses, and /home/<user>/ or /Users/<user>/ paths
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SECRET_RES = [
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{34,}\b")),
    ("OpenAI key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b")),
    ("Anthropic key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{30,}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Google API key", re.compile(r"\bAIza[A-Za-z0-9_-]{35}\b")),
    ("W&B key", re.compile(r"(?i)wandb[_-]?api[_-]?key\W{1,4}[0-9a-f]{40}\b")),
    ("private key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
]
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
EMAIL_OK = re.compile(
    r"(?i)@(?:example\.(?:com|org)|users\.noreply\.github\.com|noreply\.|anthropic\.com$)|^noreply@|^no-reply@"
)
HOME_RE = re.compile(r"(?:/Users|/home)/([A-Za-z0-9._-]{2,})/")
HOME_OK = {"runner", "user", "ubuntu", "app", "root", "jovyan", "vscode", "codespace", "me", "username", "you"}

CODE_EXT = {".py", ".sh", ".ipynb", ".jl", ".r", ".cpp", ".cu", ".rs", ".js", ".ts"}
ENV_FILES = {"requirements.txt", "uv.lock", "pyproject.toml", "dockerfile", "environment.yml", "environment.yaml"}
LOCK_FILES = {"uv.lock", "pipfile.lock", "poetry.lock", "conda-lock.yml", "pixi.lock", "requirements.lock"}
TEXT_EXT = {
    ".py", ".sh", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".log",
    ".csv", ".tsv", ".ipynb", ".cfg", ".ini", ".html", ".js", ".ts", ".out", ".err", "",
}


def scan_dir(space_dir: Path, verdict: str = "", arxiv_id: str = "2603.18856") -> int:
    fails = 0
    warns = 0

    def report(status: str, name: str, msg: str):
        nonlocal fails, warns
        if status == "FAIL":
            fails += 1
        elif status == "WARN":
            warns += 1
        print(f"[{status:4s}] {name}: {msg}")

    files = [p for p in space_dir.rglob("*") if p.is_file() and ".git" not in p.parts]
    rels = [p.relative_to(space_dir).as_posix() for p in files]

    # 1. README
    readme_p = space_dir / "README.md"
    readme = readme_p.read_text(encoding="utf-8", errors="replace") if readme_p.is_file() else ""
    if not readme.strip():
        report("FAIL", "readme", "README.md missing or empty")
    else:
        report("PASS", "readme", f"README.md ({len(readme)} chars)")
        if arxiv_id in readme:
            report("PASS", "readme_paper", f"mentions {arxiv_id}")
        else:
            report("WARN", "readme_paper", f"does not mention {arxiv_id}")
        if re.search(r"^\s*\|.*\|\s*$\n^\s*\|\s*:?-{3,}", readme, re.M):
            report("PASS", "results_table", "Markdown results table found in README.md")
        else:
            report("FAIL", "results_table", "No Markdown results table in README.md")
        if verdict:
            if re.search(rf"\b{re.escape(verdict)}\b", readme, re.I):
                report("PASS", "verdict_match", f"verdict '{verdict}' stated in README.md")
            else:
                report("WARN", "verdict_match", f"verdict '{verdict}' not found in README.md")

    # 2. Code != app.py
    exp_code = [r for r in rels if Path(r).suffix.lower() in CODE_EXT and Path(r).name.lower() != "app.py"]
    if exp_code:
        report("PASS", "code", f"found {exp_code[:5]}")
    else:
        report("FAIL", "code", "no experiment code script outside app.py")

    # 3. Environment + exact env
    env_found = [r for r in rels if Path(r).name.lower() in ENV_FILES]
    exact_found = [r for r in rels if Path(r).name.lower() in LOCK_FILES or Path(r).name.lower() == "dockerfile"]
    if env_found:
        report("PASS", "environment", f"found {env_found}")
    else:
        report("FAIL", "environment", "missing requirements.txt / uv.lock / Dockerfile")
    if exact_found:
        report("PASS", "exact_env", f"found {exact_found}")
    else:
        report("WARN", "exact_env", "add uv.lock or Dockerfile for exact rebuild")

    # 4. Logs
    log_files = [
        r for r in rels
        if Path(r).suffix.lower() in {".log", ".out", ".err"}
        or re.search(r"(^|/)logs?/", r.lower())
    ]
    if log_files:
        report("PASS", "logs", f"found {len(log_files)} log file(s): {log_files[:4]}")
    else:
        report("FAIL", "logs", "no logs/ folder or .log/.out/.err files")

    # 5. results.json
    res_p = space_dir / "results.json"
    if res_p.is_file():
        data = json.loads(res_p.read_text(encoding="utf-8"))
        keys = {k.lower() for k in data.keys()}
        if "reported" in keys and "measured" in keys:
            report("PASS", "results_file", "results.json has reported & measured fields")
        else:
            report("WARN", "results_file", f"results.json missing reported/measured keys: {sorted(keys)}")
    else:
        report("WARN", "results_file", "results.json not found at root")

    # 6. Secrets & PII scan across ALL text files
    secrets_hits, email_hits, home_hits = [], [], []
    for p, rel in zip(files, rels):
        if p.suffix.lower() not in TEXT_EXT or p.stat().st_size > 2_000_000:
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for sname, rx in SECRET_RES:
            if rx.search(txt):
                secrets_hits.append((sname, rel))
        for e in set(EMAIL_RE.findall(txt)):
            if not EMAIL_OK.search(e) and not re.search(r"\.(png|jpe?g|gif|svg|webp)$", e, re.I):
                email_hits.append((e, rel))
        for h in set(HOME_RE.findall(txt)):
            if h.lower() not in HOME_OK:
                home_hits.append((h, rel))

    if secrets_hits:
        report("FAIL", "secrets", f"FOUND SECRETS: {secrets_hits}")
    else:
        report("PASS", "secrets", "0 secrets found")
    if email_hits or home_hits:
        report("WARN", "personal_data", f"emails={email_hits[:5]} homes={home_hits[:5]}")
    else:
        report("PASS", "personal_data", "0 personal emails or non-generic home paths found")

    print(f"\nSummary: fails={fails}, warns={warns}")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("space_dir", type=Path)
    ap.add_argument("--verdict", default="")
    args = ap.parse_args()
    raise SystemExit(scan_dir(args.space_dir, verdict=args.verdict))


if __name__ == "__main__":
    main()
