#!/usr/bin/env python3
"""Assemble spaces/repro/ with exact code, pinned env, results.json, scrubbed logs, and raw agent trace."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from scrub_trace import scrub_text  # noqa: E402


def copy_scrubbed_log(src: Path, dst: Path, max_bytes: int = 450_000):
    raw = src.read_text(encoding="utf-8", errors="replace")
    # Collapse noisy repeated qwen_vl_utils max_pixels warnings so logs stay concise and scannable
    lines = raw.splitlines()
    compact = []
    warn_count = 0
    for ln in lines:
        if "The given max_pixels[2097152] exceeds limit[602112]." in ln:
            warn_count += 1
            if warn_count <= 2:
                compact.append(ln)
            continue
        if warn_count > 2:
            compact.append(f"[... repeated max_pixels[2097152] > limit[602112] warning suppressed {warn_count - 2}x ...]")
            warn_count = 0
        compact.append(ln)
    if warn_count > 2:
        compact.append(f"[... repeated max_pixels[2097152] > limit[602112] warning suppressed {warn_count - 2}x ...]")

    clean = scrub_text("\n".join(compact) + "\n")
    if len(clean.encode("utf-8")) > max_bytes:
        head = clean[: max_bytes // 2]
        tail = clean[-(max_bytes // 2) :]
        clean = head + "\n\n[... middle truncated to stay within 1 MB Space scanner budget; full uncropped outputs in dataset ...]\n\n" + tail
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(clean, encoding="utf-8")


def main():
    repro = ROOT / "spaces" / "repro"
    (repro / "modal_app").mkdir(parents=True, exist_ok=True)
    (repro / "src").mkdir(parents=True, exist_ok=True)
    (repro / "scripts").mkdir(parents=True, exist_ok=True)
    (repro / "outputs").mkdir(parents=True, exist_ok=True)
    (repro / "logs").mkdir(parents=True, exist_ok=True)

    # Core root files
    for fn in ("run.sh", "Dockerfile", "requirements.txt", "results.json"):
        shutil.copy2(ROOT / fn, repro / fn)

    # Code folders
    for p in (ROOT / "modal_app").glob("*.py"):
        shutil.copy2(p, repro / "modal_app" / p.name)
    for p in (ROOT / "src").glob("*.py"):
        shutil.copy2(p, repro / "src" / p.name)
    for fn in ("falsify_claim.py", "check_grpo_health.py", "generate_cc0_motion_clips.py", "local_preflight_check.py", "scrub_trace.py"):
        shutil.copy2(ROOT / "scripts" / fn, repro / "scripts" / fn)

    # Lightweight forensic JSON outputs referenced by falsify_claim.py & constructive patch kit
    for fn in (
        "forensic_weight_audit.json",
        "native_tf51_check_30.json",
        "motion_masking_audit_summary.json",
        "volume_manifest.json",
        "grpo_diag_split.json",
        "grpo_patch_ablation.json",
    ):
        src_f = ROOT / "outputs" / fn
        if src_f.is_file():
            shutil.copy2(src_f, repro / "outputs" / fn)

    # Scrub and copy ALL logs (including failed runs!)
    n_logs = 0
    for lg in sorted((ROOT / "logs").glob("*.log")):
        copy_scrubbed_log(lg, repro / "logs" / lg.name)
        n_logs += 1

    print(f"[assemble_repro] Assembled {repro} with {n_logs} scrubbed logs (including failed setup runs).")


if __name__ == "__main__":
    main()
