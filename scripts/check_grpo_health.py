#!/usr/bin/env python3
"""Reusable post-GRPO health-check diagnostic for LoRA video reasoning checkpoints.

Checks the three failure modes uncovered in our Motion-o (arXiv:2603.18856) audit:
  1. BF16 weight stagnation (max |Δw| <= ~2 BF16 ULPs or rel_L2 < 1e-4)
  2. <motion/> STAT tag collapse (fraction of dir="STAT" / speed="stationary")
  3. Copied static bounding-box collapse & box-vs-<motion/> geometric mismatch

Usage:
  python3 scripts/check_grpo_health.py \
    --weight-audit outputs/forensic_weight_audit.json \
    --traces outputs/pilot120_mode_b_f16/open_o3_mcot_shard0_of_1.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

OBS_RE = re.compile(
    r"<obj>(.*?)</obj>\s*<box>\s*\[?\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]?\s*</box>\s*(?:at\s*)?<t>\s*([0-9.]+)\s*</t>",
    re.I | re.S,
)
MOT_RE = re.compile(r"<motion\s+([^>]*?)/?>", re.I)
ATTR_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')


def parse_trace(text: str) -> dict:
    obs = []
    for m in OBS_RE.finditer(text or ""):
        obs.append(
            {
                "obj": m.group(1).strip().lower(),
                "box": [float(m.group(i)) for i in range(2, 6)],
                "t": float(m.group(6)),
            }
        )
    motions = []
    for m in MOT_RE.finditer(text or ""):
        attrs = dict(ATTR_RE.findall(m.group(1)))
        if attrs:
            motions.append(
                {
                    "obj": attrs.get("obj", "").strip().lower(),
                    "dir": attrs.get("dir", "").strip().upper(),
                    "speed": attrs.get("speed", "").strip().lower(),
                    "scale": attrs.get("scale", "").strip().lower(),
                }
            )
    uniq_boxes = len({tuple(round(v, 1) for v in o["box"]) for o in obs})
    copied = len(obs) >= 2 and uniq_boxes == 1

    # Check simple displacement-direction alignment when >=2 boxes exist for same object
    dir_checks = 0
    dir_ok = 0
    by_obj: dict[str, list[dict]] = {}
    for o in obs:
        by_obj.setdefault(o["obj"], []).append(o)
    for mot in motions:
        seq = by_obj.get(mot["obj"]) or obs
        if len(seq) < 2:
            continue
        b0, b1 = seq[0]["box"], seq[-1]["box"]
        mx = max(max(b0), max(b1), 1.0)
        denom = 640.0 if mx > 1.5 and mx <= 700 else (1000.0 if mx > 1.5 else 1.0)
        cx0, cy0 = (b0[0] + b0[2]) * 0.5 / denom, (b0[1] + b0[3]) * 0.5 / denom
        cx1, cy1 = (b1[0] + b1[2]) * 0.5 / denom, (b1[1] + b1[3]) * 0.5 / denom
        dx, dy = cx1 - cx0, cy1 - cy0
        dist = math.hypot(dx, dy)
        if dist < 0.03:
            geom_dir = "STAT"
        else:
            ang = math.degrees(math.atan2(dy, dx))  # +x East (0), +y South (+90)
            bins = [
                (-22.5, 22.5, "E"),
                (22.5, 67.5, "SE"),
                (67.5, 112.5, "S"),
                (112.5, 157.5, "SW"),
                (-67.5, -22.5, "NE"),
                (-112.5, -67.5, "N"),
                (-157.5, -112.5, "NW"),
            ]
            geom_dir = "W"
            for lo, hi, lbl in bins:
                if lo <= ang < hi:
                    geom_dir = lbl
                    break
        dir_checks += 1
        if mot["dir"] == geom_dir:
            dir_ok += 1

    return {
        "n_obs": len(obs),
        "unique_boxes": uniq_boxes,
        "copied_box_collapse": copied,
        "motions": motions,
        "dir_checks": dir_checks,
        "dir_ok": dir_ok,
    }


def check_weights(audit_path: Path, pair_key: str) -> dict:
    data = json.loads(audit_path.read_text(encoding="utf-8"))
    rec = data.get(pair_key)
    if not rec:
        rec = next(iter(data.values()))
        pair_key = next(iter(data.keys()))
    max_abs = float(rec["max_abs_diff"])
    rel_l2 = float(rec["global_rel_l2_diff"])
    l2 = float(rec["global_l2_diff"])
    # Typical attention projection weight magnitude ~0.01 -> BF16 ULP ~ 2^-14 ~= 6.1e-5
    approx_bf16_ulps = max_abs / (2.0**-14)
    stagnant = max_abs < 2e-4 or rel_l2 < 1e-4
    return {
        "pair": pair_key,
        "n_changed": rec["n_changed"],
        "common_keys": rec["common_keys"],
        "global_l2_diff": l2,
        "global_rel_l2_diff": rel_l2,
        "max_abs_diff": max_abs,
        "approx_bf16_ulps_at_1e2": round(approx_bf16_ulps, 2),
        "status": "WARN_BF16_STAGNATION" if stagnant else "HEALTHY_MOVEMENT",
    }


def check_traces(trace_path: Path) -> dict:
    rows = [json.loads(l) for l in trace_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    total_m = 0
    stat_m = 0
    copied_q = 0
    multi_box_q = 0
    dir_checks = 0
    dir_ok = 0
    for r in rows:
        p = parse_trace(r.get("raw_output", ""))
        if p["n_obs"] >= 2:
            multi_box_q += 1
            if p["copied_box_collapse"]:
                copied_q += 1
        for m in p["motions"]:
            total_m += 1
            if m["dir"] == "STAT":
                stat_m += 1
        dir_checks += p["dir_checks"]
        dir_ok += p["dir_ok"]

    stat_pct = (100.0 * stat_m / total_m) if total_m else 0.0
    copied_pct = (100.0 * copied_q / multi_box_q) if multi_box_q else 0.0
    geom_pct = (100.0 * dir_ok / dir_checks) if dir_checks else 0.0
    return {
        "n_questions": len(rows),
        "total_motion_tags": total_m,
        "stat_tags": stat_m,
        "stat_collapse_pct": round(stat_pct, 2),
        "copied_box_pct": round(copied_pct, 2),
        "geom_dir_exact_pct": round(geom_pct, 2),
        "status": "WARN_STAT_COLLAPSE" if stat_pct >= 65.0 else "HEALTHY_DIVERSITY",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Post-GRPO LoRA health check for video reasoning checkpoints")
    ap.add_argument("--weight-audit", type=Path, help="Path to forensic_weight_audit.json")
    ap.add_argument("--pair", default="open_o3_mcot_no_vg__vs__open_o3_mcot", help="Checkpoint pair key to inspect")
    ap.add_argument("--traces", type=Path, help="Path to Mode B MCoT JSONL predictions")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()

    report: dict = {}
    if args.weight_audit and args.weight_audit.is_file():
        report["weights"] = check_weights(args.weight_audit, args.pair)
    if args.traces and args.traces.is_file():
        report["traces"] = check_traces(args.traces)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("=" * 72)
        print("POST-GRPO VIDEO REASONING HEALTH CHECK")
        print("=" * 72)
        if "weights" in report:
            w = report["weights"]
            print(f"[WEIGHTS] {w['pair']} ({w['n_changed']}/{w['common_keys']} tensors changed)")
            print(f"          L2={w['global_l2_diff']:.6f} | rel_L2={w['global_rel_l2_diff']:.2e} | max_abs={w['max_abs_diff']:.6f} (~{w['approx_bf16_ulps_at_1e2']} BF16 ULPs)")
            print(f"          Status: {w['status']}")
        if "traces" in report:
            t = report["traces"]
            print(f"[TRACES]  n={t['n_questions']} | tags={t['total_motion_tags']} | STAT={t['stat_tags']} ({t['stat_collapse_pct']}%)")
            print(f"          copied_boxes={t['copied_box_pct']}% | geom_dir_match={t['geom_dir_exact_pct']}%")
            print(f"          Status: {t['status']}")
        print("-" * 72)
        print("Constructive Recommendations when warnings trigger:")
        print("  1. Use FP32 LoRA master weights (autocast bf16 forward) + higher LR (5e-6 to 2e-5) + lower KL beta (0.01).")
        print("  2. Add anti-STAT & anti-copied-box shaping plus online <box>-to-<motion/> geometric consistency reward.")
        print("  3. Evaluate baseline and fine-tuned checkpoints under the exact same evaluation script and frame budget.")
        print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
