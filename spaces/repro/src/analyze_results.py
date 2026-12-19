#!/usr/bin/env python3
"""Statistical analysis, MCoT trajectory geometry checker, and results.json generator
for the Motion-o (arXiv:2603.18856) Table 2 reproduction on MotionBench DEV.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import binomtest

PAPER_REPORTED = {
    "open_o3_video": 45.0,
    "open_o3_mcot_no_vg": 60.0,
    "open_o3_mcot": 63.0,
}

# Direction compass mapping (image coords: +x is East/right, +y is South/down)
DIR_TO_ANGLE_DEG = {
    "E": 0.0,
    "SE": 45.0,
    "S": 90.0,
    "SW": 135.0,
    "W": 180.0,
    "NW": -135.0,
    "N": -90.0,
    "NE": -45.0,
}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(100.0 * max(0.0, center - half), 3), round(100.0 * min(1.0, center + half), 3))


def paired_mcnemar(recs_a: dict[str, dict], recs_b: dict[str, dict], key: str = "correct_upstream") -> dict:
    """Compare arm B vs arm A on identical UIDs using exact two-sided McNemar test."""
    common = sorted(set(recs_a.keys()) & set(recs_b.keys()))
    both_ok = both_bad = a_only = b_only = 0
    for uid in common:
        ca = int(recs_a[uid][key])
        cb = int(recs_b[uid][key])
        if ca and cb:
            both_ok += 1
        elif not ca and not cb:
            both_bad += 1
        elif ca and not cb:
            a_only += 1
        else:
            b_only += 1
    disc = a_only + b_only
    pval = float(binomtest(b_only, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    delta_pts = round(100.0 * (b_only - a_only) / max(1, len(common)), 3)
    return {
        "n_paired": len(common),
        "both_correct": both_ok,
        "both_wrong": both_bad,
        "regressions_a_only": a_only,
        "gains_b_only": b_only,
        "net_gain_count": b_only - a_only,
        "delta_pts": delta_pts,
        "mcnemar_exact_p": pval,
    }


def parse_mcot_trace(text: str) -> dict:
    """Parse <obj>...</obj><box>...</box> at <t>...</t>s observations and <motion .../> tags."""
    obs_re = re.compile(
        r"<obj>\s*(.*?)\s*</obj>\s*<box>\s*[\[\(]?\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*[\]\)]?\s*</box>\s*(?:at\s*)?<t>\s*([0-9.]+)\s*</t>",
        re.IGNORECASE | re.DOTALL,
    )
    motion_re = re.compile(
        r'<motion\s+[^>]*obj\s*=\s*"([^"]+)"[^>]*dir\s*=\s*"([^"]+)"[^>]*speed\s*=\s*"([^"]+)"[^>]*scale\s*=\s*"([^"]+)"[^>]*/?>',
        re.IGNORECASE,
    )
    observations = []
    for m in obs_re.finditer(text or ""):
        observations.append(
            {
                "obj": m.group(1).strip(),
                "box": [float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))],
                "t": float(m.group(6)),
            }
        )
    motions = []
    for m in motion_re.finditer(text or ""):
        motions.append(
            {
                "obj": m.group(1).strip(),
                "dir": m.group(2).strip().upper(),
                "speed": m.group(3).strip().lower(),
                "scale": m.group(4).strip().lower(),
            }
        )

    # Geometric self-consistency between predicted <box> track and predicted <motion/> tag
    by_obj: dict[str, list[dict]] = defaultdict(list)
    for o in observations:
        by_obj[o["obj"].lower()].append(o)

    consistency_checks = []
    for mt in motions:
        track = sorted(by_obj.get(mt["obj"].lower(), []), key=lambda x: x["t"])
        if len(track) < 2:
            continue
        b0, b1 = track[0]["box"], track[-1]["box"]
        # Normalize boxes if > 1.5 (pixel/1000 coords)
        scale_norm = 1000.0 if max(b0 + b1) > 1.5 else 1.0
        cx0, cy0 = (b0[0] + b0[2]) / (2 * scale_norm), (b0[1] + b0[3]) / (2 * scale_norm)
        cx1, cy1 = (b1[0] + b1[2]) / (2 * scale_norm), (b1[1] + b1[3]) / (2 * scale_norm)
        dx, dy = cx1 - cx0, cy1 - cy0
        disp = math.hypot(dx, dy)
        a0 = max(1e-6, abs((b0[2] - b0[0]) * (b0[3] - b0[1])) / (scale_norm ** 2))
        a1 = max(1e-6, abs((b1[2] - b1[0]) * (b1[3] - b1[1])) / (scale_norm ** 2))
        area_ratio = a1 / a0

        # Derive geometric direction from box displacement
        if disp < 0.03:
            geom_dir = "STAT"
        else:
            ang = math.degrees(math.atan2(dy, dx))
            geom_dir = min(
                DIR_TO_ANGLE_DEG.keys(),
                key=lambda k: abs(((ang - DIR_TO_ANGLE_DEG[k] + 180) % 360) - 180),
            )
        dir_match = int(geom_dir == mt["dir"])
        # Soft directional match (within 45 deg or exact STAT)
        if geom_dir == "STAT" or mt["dir"] == "STAT":
            dir_soft = dir_match
        elif mt["dir"] in DIR_TO_ANGLE_DEG:
            diff_deg = abs(((math.degrees(math.atan2(dy, dx)) - DIR_TO_ANGLE_DEG[mt["dir"]] + 180) % 360) - 180)
            dir_soft = int(diff_deg <= 45.0)
        else:
            dir_soft = 0

        geom_scale = "approaching" if area_ratio > 1.15 else ("receding" if area_ratio < 0.85 else "stable")
        scale_match = int(geom_scale == mt["scale"])

        consistency_checks.append(
            {
                "obj": mt["obj"],
                "n_obs": len(track),
                "pred_dir": mt["dir"],
                "geom_dir": geom_dir,
                "dir_exact": dir_match,
                "dir_soft": dir_soft,
                "pred_scale": mt["scale"],
                "geom_scale": geom_scale,
                "scale_exact": scale_match,
                "disp_norm": round(disp, 4),
                "area_ratio": round(area_ratio, 3),
            }
        )

    return {
        "n_observations": len(observations),
        "n_motions": len(motions),
        "observations": observations,
        "motions": motions,
        "consistency_checks": consistency_checks,
    }


def load_arm_records(run_dir: Path, arm_key: str) -> dict[str, dict]:
    recs: dict[str, dict] = {}
    for p in sorted(run_dir.glob(f"{arm_key}_shard*.jsonl")):
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    recs[r["uid"]] = r
    return recs


def summarize_arm(recs: dict[str, dict], arm_key: str) -> dict:
    n = len(recs)
    c_up = sum(int(r["correct_upstream"]) for r in recs.values())
    c_fb = sum(int(r["correct_fallback"]) for r in recs.values())
    by_cat: dict[str, dict] = {}
    cat_buckets: dict[str, list[dict]] = defaultdict(list)
    for r in recs.values():
        cat_buckets[r["question_type"]].append(r)
    for cat in sorted(cat_buckets.keys()):
        rows = cat_buckets[cat]
        cn = len(rows)
        cu = sum(int(x["correct_upstream"]) for x in rows)
        cf = sum(int(x["correct_fallback"]) for x in rows)
        by_cat[cat] = {
            "n": cn,
            "correct_upstream": cu,
            "acc_upstream": round(100.0 * cu / max(1, cn), 3),
            "ci95_upstream": list(wilson_ci(cu, cn)),
            "correct_fallback": cf,
            "acc_fallback": round(100.0 * cf / max(1, cn), 3),
            "ci95_fallback": list(wilson_ci(cf, cn)),
        }
    return {
        "arm_key": arm_key,
        "paper_reported": PAPER_REPORTED.get(arm_key),
        "n": n,
        "correct_upstream": c_up,
        "acc_upstream": round(100.0 * c_up / max(1, n), 3),
        "ci95_upstream": list(wilson_ci(c_up, n)),
        "correct_fallback": c_fb,
        "acc_fallback": round(100.0 * c_fb / max(1, n), 3),
        "ci95_fallback": list(wilson_ci(c_fb, n)),
        "decode_errors": sum(1 for r in recs.values() if r.get("decode_error")),
        "empty_pred_upstream": sum(1 for r in recs.values() if not r.get("pred_upstream")),
        "empty_pred_fallback": sum(1 for r in recs.values() if not r.get("pred_fallback")),
        "mean_output_tokens": round(
            sum(r.get("num_output_tokens", 0) for r in recs.values()) / max(1, n), 2
        ),
        "by_category": by_cat,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="Path to outputs/<run_id>")
    ap.add_argument("--out-json", required=True, help="Output results.json path")
    ap.add_argument("--hardware", default="Modal H100 80GB")
    ap.add_argument("--runtime-min", type=float, default=0.0)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    arm_keys = ["open_o3_video", "open_o3_mcot_no_vg", "open_o3_mcot"]
    arm_recs = {k: load_arm_records(run_dir, k) for k in arm_keys}
    arm_stats = {k: summarize_arm(arm_recs[k], k) for k in arm_keys if arm_recs[k]}

    comparisons = {}
    if arm_recs["open_o3_video"] and arm_recs["open_o3_mcot"]:
        comparisons["mcot_vg_vs_baseline_upstream"] = paired_mcnemar(
            arm_recs["open_o3_video"], arm_recs["open_o3_mcot"], "correct_upstream"
        )
        comparisons["mcot_vg_vs_baseline_fallback"] = paired_mcnemar(
            arm_recs["open_o3_video"], arm_recs["open_o3_mcot"], "correct_fallback"
        )
    if arm_recs["open_o3_video"] and arm_recs["open_o3_mcot_no_vg"]:
        comparisons["mcot_novg_vs_baseline_upstream"] = paired_mcnemar(
            arm_recs["open_o3_video"], arm_recs["open_o3_mcot_no_vg"], "correct_upstream"
        )
        comparisons["mcot_novg_vs_baseline_fallback"] = paired_mcnemar(
            arm_recs["open_o3_video"], arm_recs["open_o3_mcot_no_vg"], "correct_fallback"
        )
    if arm_recs["open_o3_mcot_no_vg"] and arm_recs["open_o3_mcot"]:
        comparisons["mcot_vg_vs_novg_upstream"] = paired_mcnemar(
            arm_recs["open_o3_mcot_no_vg"], arm_recs["open_o3_mcot"], "correct_upstream"
        )
        comparisons["mcot_vg_vs_novg_fallback"] = paired_mcnemar(
            arm_recs["open_o3_mcot_no_vg"], arm_recs["open_o3_mcot"], "correct_fallback"
        )

    # Top-level hackathon checks.py-compatible summary fields
    base_up = arm_stats.get("open_o3_video", {}).get("acc_upstream", 0.0)
    novg_up = arm_stats.get("open_o3_mcot_no_vg", {}).get("acc_upstream", 0.0)
    vg_up = arm_stats.get("open_o3_mcot", {}).get("acc_upstream", 0.0)
    gap_up = round(vg_up - base_up, 3)

    out = {
        "claim_id": "2603.18856/table-2",
        "paper": "arXiv:2603.18856v2",
        "benchmark": "MotionBench (dev split, 4,018 QA items / 2,706 videos)",
        "reported": {
            "open_o3_video": 45.0,
            "open_o3_mcot_no_vg": 60.0,
            "open_o3_mcot": 63.0,
            "delta_mcot_vg_vs_baseline": 18.0,
            "delta_mcot_novg_vs_baseline": 15.0,
        },
        "measured": {
            "open_o3_video": base_up,
            "open_o3_mcot_no_vg": novg_up,
            "open_o3_mcot": vg_up,
            "delta_mcot_vg_vs_baseline": gap_up,
            "delta_mcot_novg_vs_baseline": round(novg_up - base_up, 3),
        },
        "tolerance": 3.0,
        "entrypoint": "run.sh",
        "hardware": args.hardware,
        "runtime_min": args.runtime_min,
        "arms": arm_stats,
        "paired_comparisons": comparisons,
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[analyze] Wrote {args.out_json}")
    print(json.dumps({"reported": out["reported"], "measured": out["measured"]}, indent=2))


if __name__ == "__main__":
    main()
