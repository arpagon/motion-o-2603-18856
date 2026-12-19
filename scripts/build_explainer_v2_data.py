#!/usr/bin/env python3
"""Build spaces/explainer/data.json v2 with natural real-world CC0/CC-BY clips, verified RT-DETR reference tracks,
real 3-checkpoint evals (Real + Motion-Masked), secondary synthetic probes, MotionBench cases, and forensic summaries."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OBS_RE = re.compile(
    r"<obj>(.*?)</obj>\s*<box>\s*\[?\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]?\s*</box>\s*(?:at\s*)?<t>\s*([0-9.]+)\s*</t>",
    re.I | re.S,
)
MOT_RE = re.compile(r"<motion\s+([^>]*?)/?>", re.I)
ATTR_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')


def parse_mcot(text: str) -> dict:
    obs = []
    for m in OBS_RE.finditer(text or ""):
        obs.append(
            {
                "obj": m.group(1).strip(),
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
                    "obj": attrs.get("obj", "").strip(),
                    "dir": attrs.get("dir", "").strip().upper(),
                    "speed": attrs.get("speed", "").strip().lower(),
                    "scale": attrs.get("scale", "").strip().lower(),
                }
            )
    return {"observations": obs, "motions": motions}


def compute_paper_motion_bins(pts: list[dict]) -> dict:
    """Compute discrete (dir, speed, scale) using Motion-o augment_discrete_motion.py exact formulas."""
    if len(pts) < 2:
        return {"dir": "STAT", "speed": "stationary", "scale": "stable", "area_ratio": 1.0, "norm_speed": 0.0}
    diags = []
    total_dist = 0.0
    dx_sum = 0.0
    dy_sum = 0.0
    for i, p in enumerate(pts):
        x1, y1, x2, y2 = p["box_px"]
        diags.append(math.hypot(x2 - x1, y2 - y1))
        if i > 0:
            px1, py1, px2, py2 = pts[i - 1]["box_px"]
            cx0, cy0 = (px1 + px2) * 0.5, (py1 + py2) * 0.5
            cx1, cy1 = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            ddx, ddy = cx1 - cx0, cy1 - cy0
            total_dist += math.hypot(ddx, ddy)
            dx_sum += ddx
            dy_sum += ddy

    avg_diag = sum(diags) / max(1, len(diags))
    dt = max(1e-3, pts[-1]["t"] - pts[0]["t"])
    norm_speed = (total_dist / dt) / max(avg_diag, 1e-3)

    if total_dist < 0.02 * avg_diag:
        direction = "STAT"
    else:
        ang = math.degrees(math.atan2(dy_sum, dx_sum))
        bins = [
            (-22.5, 22.5, "E"),
            (22.5, 67.5, "SE"),
            (67.5, 112.5, "S"),
            (112.5, 157.5, "SW"),
            (-67.5, -22.5, "NE"),
            (-112.5, -67.5, "N"),
            (-157.5, -112.5, "NW"),
        ]
        direction = "W"
        for lo, hi, lbl in bins:
            if lo <= ang < hi:
                direction = lbl
                break

    if norm_speed < 0.02:
        speed = "stationary"
    elif norm_speed < 0.10:
        speed = "slow"
    elif norm_speed < 0.30:
        speed = "moderate"
    else:
        speed = "fast"

    if direction == "STAT":
        speed = "stationary"
    elif speed == "stationary":
        direction = "STAT"

    b0, b1 = pts[0]["box_px"], pts[-1]["box_px"]
    a0 = max(1.0, (b0[2] - b0[0]) * (b0[3] - b0[1]))
    a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    log_ar = math.log(a1 / a0)
    if log_ar > 0.15:
        scale = "approaching"
    elif log_ar < -0.15:
        scale = "receding"
    else:
        scale = "stable"

    return {
        "dir": direction,
        "speed": speed,
        "scale": scale,
        "area_ratio": round(a1 / a0, 2),
        "log_area_ratio": round(log_ar, 3),
        "norm_speed": round(norm_speed, 3),
        "dx_px": round(dx_sum, 1),
        "dy_px": round(dy_sum, 1),
    }


def compute_r_ground(real_motions: list[dict], masked_motions: list[dict]) -> float | None:
    """Exact Eq. (7) from Motion-o training/motion_reward_v3.py (W_D=0.5, W_S=0.3, W_C=0.2)."""
    if not real_motions:
        return None
    m_by_obj = {m["obj"].lower(): m for m in masked_motions}
    scores = []
    for rm in real_motions:
        mm = m_by_obj.get(rm["obj"].lower())
        if not mm:
            scores.append(1.0)
        else:
            s = (
                0.5 * float(rm["dir"] != mm["dir"])
                + 0.3 * float(rm["speed"] != mm["speed"])
                + 0.2 * float(rm["scale"] != mm["scale"])
            )
            scores.append(s)
    return round(sum(scores) / len(scores), 2)


def main():
    old_data = json.loads((ROOT / "spaces" / "explainer" / "data.json").read_text(encoding="utf-8"))
    nat_eval = json.loads((ROOT / "outputs" / "natural_clips_eval.json").read_text(encoding="utf-8"))
    nat_manifest = json.loads((ROOT / "assets" / "natural_clips" / "manifest.json").read_text(encoding="utf-8"))
    manifest_by_id = {c["case_id"]: c for c in nat_manifest["clips"]}
    nat_tracks = json.loads((ROOT / "outputs" / "natural_clips_rtdetr_tracks.json").read_text(encoding="utf-8"))
    grpo_ab = json.loads((ROOT / "outputs" / "grpo_patch_ablation.json").read_text(encoding="utf-8"))

    # Curated verified RT-DETR-L + ByteTrack reference track selections (manually visually verified on 6-frame sheets)
    TRACK_MAP = {
        "real_bus_highway": [
            {"track_key": "bus#1", "label": "white tour bus", "short_obj": "bus", "color": "#4ade80"},
        ],
        "real_park_walk": [
            {"track_key": "person#2", "label": "dog walker (receding)", "short_obj": "dog walker", "color": "#4ade80"},
            {"track_key": "person#1", "label": "pedestrian right (approaching)", "short_obj": "pedestrian", "color": "#fbbf24"},
        ],
        "real_beach_soccer": [
            {"track_key": "person#25", "label": "player #10 in red", "short_obj": "player #10", "color": "#4ade80"},
        ],
    }

    # Plain-English case & arm explanations so a judge understands every visual mismatch in 5 seconds!
    DIAGNOSES = {
        "real_bus_highway": {
            "scene_summary": "A large white tour bus enters from upper-center on a fixed overpass camera and drives diagonally down-left (W/SW), growing 10.5× in box area as it approaches.",
            "arms": {
                "open_o3_video": "Baseline gets answer B right and even emits <motion dir=\"SW\" speed=\"moderate\" scale=\"approaching\"/> on the real clip, but its predicted boxes are frozen at [102,264,239,358] on the bottom-left asphalt—not tracking the bus—and under Motion-Masked it still answers B.",
                "open_o3_mcot_no_vg": "Locks onto the real bus at t=0.0s ([273,68,309,105], within 3px of RT-DETR) and shifts down-left at t=1–2s, yet emits <motion dir=\"STAT\" speed=\"stationary\" scale=\"stable\"/>, contradicts itself in prose ('moving left to right'), and keeps the exact same STAT tag & answer B when motion is frozen (r_ground = 0.00).",
                "open_o3_mcot": "Nearly word-for-word identical to no-vg: locks onto the bus at t=0.0s ([273,68,309,105]), then emits <motion dir=\"STAT\" speed=\"stationary\" scale=\"stable\"/> on BOTH real and frozen-frame clips (r_ground = 0.00) while still picking answer B—visually illustrating both STAT collapse and BF16 GRPO stagnation.",
            },
        },
        "real_park_walk": {
            "scene_summary": "On a Tokyo park walkway (slight leftward camera pan creates apparent rightward pixel drift), the dog walker in a white tank top recedes (area ×0.72) while the pedestrian on the right approaches (area ×1.74)—highlighting scale cues.",
            "arms": {
                "open_o3_video": "Baseline detects both people with frozen static boxes and runs out of tokens before writing <answer> on the real clip, yet answers C correctly on the frozen-keyframe Motion-Masked clip (even hallucinating 'approaching' for both).",
                "open_o3_mcot_no_vg": "Copies static boxes across timestamps for both people and labels BOTH as <motion dir=\"STAT\" speed=\"stationary\" scale=\"stable\"/> on real and masked clips (r_ground = 0.00), while still answering C correctly from static pose cues (back-facing vs front-facing).",
                "open_o3_mcot": "Identical behavior to no-vg: emits static copied boxes and <motion dir=\"STAT\"/> for both moving people on BOTH real and Motion-Masked clips (r_ground = 0.00), yet gets answer C right—showing <motion/> tags are decoupled from the final answer.",
            },
        },
        "real_beach_soccer": {
            "scene_summary": "Player #10 in red runs rightward (East) from the left edge and kicks the orange ball diagonally up-right (NE) into the yellow beach soccer goal.",
            "arms": {
                "open_o3_video": "Baseline answers B correctly on both real and Motion-Masked clips, repeating a single static box [109,213,185,340] across t=0.0, 0.5, 1.0s with no <motion/> tag.",
                "open_o3_mcot_no_vg": "Repeats one frozen box [109,218,176,344] across t=0.5, 2.5, 3.5s and emits <motion dir=\"STAT\" speed=\"stationary\" scale=\"stable\"/> while writing in prose that the player runs rightward—and emits the same STAT tag & answer B when motion is frozen (r_ground = 0.00).",
                "open_o3_mcot": "Matches no-vg almost verbatim: static copied boxes + <motion dir=\"STAT\"/> twice on the real kick AND identical STAT tag + answer B on the frozen-keyframe clip (r_ground = 0.00).",
            },
        },
        "cc0_east_ball": {
            "scene_summary": "Controlled synthetic probe: an orange circle moves cleanly left-to-right (East) at constant height and size. Green boxes show exact analytical ground truth.",
            "arms": {
                "open_o3_video": "Correctly answers B and tracks rightward movement with 3 distinct boxes, though slightly shifted down from the ball's true vertical center; emits no <motion/> tag.",
                "open_o3_mcot_no_vg": "Gets answer B and dir=\"E\" right on the real clip, but notice the blue predicted box at t=1.39s ([265,214,362,302]) sits visibly below the green true ball ([291,139,359,207])—a genuine spatial localization drift by the model, not a viewer offset—and still answers B with dir=\"E\" when motion is frozen (r_ground = 0.00).",
                "open_o3_mcot": "Tracks rightward (dir=\"E\", wrong scale=\"approaching\") with the same downward box drift at t=1.39s below the green GT ball. Under Motion-Masked it drops the <motion/> tag (r_ground = 1.00) while still answering B from the two frozen endpoints.",
            },
        },
        "cc0_approaching_box": {
            "scene_summary": "Controlled synthetic probe: a blue box stays centered while growing 3× in size (scale = approaching). Green boxes show exact analytical ground truth.",
            "arms": {
                "open_o3_video": "Answers B correctly on both real and masked clips, but copies the exact same static box [260,155,389,273] at all timestamps (missing the 3× growth).",
                "open_o3_mcot_no_vg": "Copies one static box 4× and emits <motion dir=\"STAT\" speed=\"stationary\" scale=\"stable\"/>—directly contradicting its own correct answer B ('approaching')—on both real and masked clips (r_ground = 0.00).",
                "open_o3_mcot": "Also copies one static box 4× and emits scale=\"stable\" while answering B ('approaching') on real video; under Motion-Masked it flips its answer to D while still keeping static boxes.",
            },
        },
        "cc0_bounce_3x": {
            "scene_summary": "Controlled synthetic probe: a green ball bounces vertically 3 complete cycles (Repetition Count). Green boxes show exact analytical ground truth.",
            "arms": {
                "open_o3_video": "Miscounts the bounces (predicts B on real, A on masked) with sparse boxes and no <motion/> tags.",
                "open_o3_mcot_no_vg": "Miscounts (predicts A on both real and masked) and emits <motion dir=\"STAT\" speed=\"stationary\" scale=\"stable\"/> despite 3 full vertical bounces (r_ground = 0.00).",
                "open_o3_mcot": "Identical failure to no-vg: predicts A and emits <motion dir=\"STAT\"/> on both real and masked clips (r_ground = 0.00).",
            },
        },
    }

    # Index evaluations by (case_id, arm_key, mode)
    ev_map = {}
    for e in nat_eval["evaluations"]:
        ev_map[(e["case_id"], e["arm_key"], e["mode"])] = e

    natural_cases = []
    for clip in nat_eval["clips"]:
        cid = clip["case_id"]
        tinfo = nat_tracks[cid]
        ref_tracks = []
        for spec in TRACK_MAP[cid]:
            pts = tinfo["tracks"][spec["track_key"]]
            # Sample ~16 crisp keyframes across the track for lightweight JSON (~2 KB/track)
            stride = max(1, len(pts) // 16)
            sampled = pts[::stride]
            if sampled[-1]["frame"] != pts[-1]["frame"]:
                sampled.append(pts[-1])
            motion_bins = compute_paper_motion_bins(pts)
            ref_tracks.append(
                {
                    "obj": spec["label"],
                    "short_obj": spec["short_obj"],
                    "color": spec["color"],
                    "detector": tinfo["detector"],
                    "n_frames_tracked": len(pts),
                    "motion_bins": motion_bins,
                    "points": [{"t": p["t"], "box_px": p["box_px"], "box_norm": p["box_norm"]} for p in sampled],
                }
            )

        arms_obj = {}
        for ak in ("open_o3_video", "open_o3_mcot_no_vg", "open_o3_mcot"):
            r_raw = ev_map[(cid, ak, "real")]
            m_raw = ev_map[(cid, ak, "motion_masked")]
            r_parsed = parse_mcot(r_raw["raw_output"])
            m_parsed = parse_mcot(m_raw["raw_output"])
            arms_obj[ak] = {
                "r_ground_score": compute_r_ground(r_parsed["motions"], m_parsed["motions"]),
                "diagnosis": DIAGNOSES[cid]["arms"][ak],
                "real": {
                    "pred": r_raw["pred"],
                    "correct": bool(r_raw["correct"]),
                    "raw_output": r_raw["raw_output"],
                    "parsed": r_parsed,
                },
                "motion_masked": {
                    "pred": m_raw["pred"],
                    "correct": bool(m_raw["correct"]),
                    "raw_output": m_raw["raw_output"],
                    "parsed": m_parsed,
                },
            }

        m_clip = manifest_by_id.get(cid, clip)
        natural_cases.append(
            {
                "case_id": cid,
                "group": "natural",
                "short_label": clip["short_label"],
                "video_file": clip["video_file"],
                "masked_video_file": clip["masked_video_file"],
                "duration": clip["duration"],
                "license": m_clip["license"],
                "license_url": m_clip.get("license_url", ""),
                "source_credit": m_clip["source_credit"],
                "source_url": m_clip["source_url"],
                "category": clip["category"],
                "question": clip["question"],
                "gt_answer": clip["gt_answer"],
                "scene_summary": DIAGNOSES[cid]["scene_summary"],
                "reference_label": "Verified Reference Track (RT-DETR-L + ByteTrack + Manual QA)",
                "reference_tracks": ref_tracks,
                "arms": arms_obj,
            }
        )

    # Enrich existing CC0 synthetic probes and MotionBench DEV cases
    cc0_labels = {
        "cc0_east_ball": "East Ball (Synthetic)",
        "cc0_approaching_box": "Approach Box (Synthetic)",
        "cc0_bounce_3x": "3× Bounce (Synthetic)",
    }
    mb_labels = {
        "mb_00_0xn2krjNMvFlo3qX": "Action Order (MB)",
        "mb_02_dOCHIh80lDxsubZu_1": "Camera Motion (MB)",
        "mb_10_tbIH3i3ocl8dmUL9": "Repetition (MB)",
    }
    mb_urls = {
        "mb_00_0xn2krjNMvFlo3qX": "https://huggingface.co/datasets/zai-org/MotionBench/resolve/f099db892172a015c489507c9abe56b036d960ef/MotionBench/public-dataset/1bd3a1fb-618e-444f-911b-c65b318527d4_0_1.mp4",
        "mb_02_dOCHIh80lDxsubZu_1": "https://huggingface.co/datasets/zai-org/MotionBench",
        "mb_10_tbIH3i3ocl8dmUL9": "https://huggingface.co/datasets/zai-org/MotionBench",
    }

    secondary_cases = []
    for c in old_data["cases"]:
        cid = c["case_id"]
        if cid in cc0_labels:
            # Idempotent: supports both v1 (gt_track/gt_motion) and v2 (reference_tracks)
            if "reference_tracks" in c and c["reference_tracks"]:
                rt0 = c["reference_tracks"][0]
                gt_pts = rt0["points"]
                gt_obj = rt0["obj"]
                gt_bins = rt0["motion_bins"]
            else:
                gt_pts = []
                for pt in c.get("gt_track") or []:
                    bn = pt["box_norm"]
                    gt_pts.append(
                        {
                            "t": pt.get("t", 0.0),
                            "box_norm": bn,
                            "box_px": [round(bn[0] * 640, 1), round(bn[1] * 360, 1), round(bn[2] * 640, 1), round(bn[3] * 360, 1)],
                        }
                    )
                gt_obj = c["gt_motion"]["obj"]
                gt_bins = c["gt_motion"]
            arms_obj = {}
            for ak in ("open_o3_video", "open_o3_mcot_no_vg", "open_o3_mcot"):
                a = c["arms"][ak]
                arms_obj[ak] = {
                    "r_ground_score": compute_r_ground(a["real"]["parsed"].get("motions", []), a["motion_masked"]["parsed"].get("motions", [])),
                    "diagnosis": DIAGNOSES[cid]["arms"][ak],
                    "real": a["real"],
                    "motion_masked": a["motion_masked"],
                }
            secondary_cases.append(
                {
                    "case_id": cid,
                    "group": "synthetic",
                    "short_label": cc0_labels[cid],
                    "video_file": c["video_file"],
                    "masked_video_file": c["video_file"].replace(".mp4", "_masked.mp4"),
                    "duration": 3.0,
                    "license": "CC0 1.0 (Original Synthetic Probe)",
                    "source_credit": "Original analytical CC0 synthetic probe generated for this audit",
                    "source_url": "",
                    "category": "Synthetic Controlled Probe",
                    "question": c["question"],
                    "gt_answer": c["gt_answer"],
                    "scene_summary": DIAGNOSES[cid]["scene_summary"],
                    "reference_label": "Exact Analytical Ground Truth (Synthetic CC0)",
                    "reference_tracks": [
                        {
                            "obj": gt_obj,
                            "short_obj": gt_obj,
                            "color": "#4ade80",
                            "detector": "Exact analytical generator",
                            "n_frames_tracked": len(gt_pts),
                            "motion_bins": gt_bins,
                            "points": gt_pts,
                        }
                    ],
                    "arms": arms_obj,
                }
            )
        elif cid in mb_labels:
            arms_obj = {}
            for ak in ("open_o3_video", "open_o3_mcot_no_vg", "open_o3_mcot"):
                a = c["arms"][ak]
                r_mots = a["real"]["parsed"].get("motions", [])
                m_mots = a["motion_masked"]["parsed"].get("motions", [])
                stat_n = sum(1 for m in r_mots if m.get("dir") == "STAT")
                rg_val = compute_r_ground(r_mots, m_mots)
                extra_note = ""
                if r_mots and stat_n == len(r_mots) and m_mots and all(m.get("dir") == "STAT" for m in m_mots) and rg_val == 1.0:
                    extra_note = (
                        f" Note: exact motion_reward_v3.py gives r_ground=1.00 only because the object label "
                        f"renamed ('{r_mots[0]['obj']}'→'{m_mots[0]['obj']}') while both clips stayed STAT."
                    )
                arms_obj[ak] = {
                    "r_ground_score": rg_val,
                    "diagnosis": (
                        f"MotionBench DEV trace (raw video omitted per MotionBench license). "
                        f"Real answer: {a['real']['pred'] or '-'} ({'Correct' if a['real']['correct'] else 'Wrong'}); "
                        f"Motion-Masked answer: {a['motion_masked']['pred'] or '-'}. "
                        + (f"Emitted {stat_n}/{len(r_mots)} STAT <motion/> tags." if r_mots else "Emitted no <motion/> tags.")
                        + extra_note
                    ),
                    "real": a["real"],
                    "motion_masked": a["motion_masked"],
                }
            clean_q = c["question"].replace(" · None)", ")").replace("`", "")
            secondary_cases.append(
                {
                    "case_id": cid,
                    "group": "motionbench",
                    "short_label": mb_labels[cid],
                    "video_file": None,
                    "masked_video_file": None,
                    "duration": 3.0,
                    "license": "MotionBench (metadata-only; raw video not redistributed)",
                    "source_credit": "zai-org/MotionBench DEV (raw video omitted per non-redistribution terms)",
                    "source_url": mb_urls[cid],
                    "category": c["category"],
                    "question": clean_q,
                    "gt_answer": c["gt_answer"],
                    "scene_summary": "MotionBench DEV evaluation trace plotted on a relative normalized canvas (raw video omitted per dataset license; distinct objects are drawn as separate colored trajectories).",
                    "reference_label": None,
                    "reference_tracks": [],
                    "arms": arms_obj,
                }
            )

    out = {
        "schema_version": "2.0",
        "cases": natural_cases + secondary_cases,
        "results": old_data["results"],
        "weight_audit": old_data["weight_audit"],
        "grpo_ablation": {
            "n_train": grpo_ab["split"]["n_train"],
            "n_eval_heldout": grpo_ab["split"]["n_eval_heldout"],
            "pre_acc": grpo_ab["pre_grpo_eval"]["accuracy_pct"],
            "pre_mask_flip": grpo_ab["pre_grpo_eval"]["masked_motion_dir_flip_pct"],
            "control_acc": grpo_ab["arms"]["author_bf16_5e7_control"]["heldout_eval"]["accuracy_pct"],
            "control_l2": grpo_ab["arms"]["author_bf16_5e7_control"]["weight_delta"]["post_bf16_save_l2_diff"],
            "control_max_abs": grpo_ab["arms"]["author_bf16_5e7_control"]["weight_delta"]["post_bf16_save_max_abs"],
            "control_eff_steps": grpo_ab["arms"]["author_bf16_5e7_control"]["hyperparams"]["effective_update_steps"],
            "patch_acc": grpo_ab["arms"]["patched_fp32_anti_stat"]["heldout_eval"]["accuracy_pct"],
            "patch_l2": grpo_ab["arms"]["patched_fp32_anti_stat"]["weight_delta"]["post_bf16_save_l2_diff"],
            "patch_max_abs": grpo_ab["arms"]["patched_fp32_anti_stat"]["weight_delta"]["post_bf16_save_max_abs"],
            "patch_eff_steps": grpo_ab["arms"]["patched_fp32_anti_stat"]["hyperparams"]["effective_update_steps"],
            "patch_mask_flip": grpo_ab["arms"]["patched_fp32_anti_stat"]["heldout_eval"]["masked_motion_dir_flip_pct"],
        },
        "training_data_audit": {
            "stgr_sft_stat_pct": 61.36,
            "stgr_sft_stat_n": "6,646 / 10,831",
            "stgr_sft_non_plm_range": "77.3%–89.6%",
            "stgr_rl_stat_pct": 100.0,
            "stgr_rl_stat_n": "16,175 / 16,175",
            "public_plm_dense_mismatch_pct": 58.22,
            "public_plm_dense_match_n": "783 / 1,874",
        },
    }

    dst = ROOT / "spaces" / "explainer" / "data.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[explainer-v2] Wrote {dst} ({dst.stat().st_size // 1024} KB, {len(out['cases'])} cases)")
    for c in natural_cases:
        print(f"  NAT {c['case_id']}: ref_tracks={[(t['obj'], t['motion_bins']['dir'], t['motion_bins']['speed'], t['motion_bins']['scale']) for t in c['reference_tracks']]}")
        print(f"      r_ground={ {k: v['r_ground_score'] for k, v in c['arms'].items()} }")


if __name__ == "__main__":
    main()
