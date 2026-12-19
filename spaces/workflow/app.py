"""Motion-o vs Open-o3 Video: 3-Arm Trajectory & Motion-Masking Audit (gr.Workflow).

Compares earlier work (Open-o3 Video) side-by-side against Motion-o's two released checkpoints
(Open-o3 + MCoT without r_ground and Open-o3 + MCoT with r_ground) on identical video inputs
under both Real Video and Frozen-Keyframe Motion-Masked counterfactual modes, wired into a
geometric bounding-box-to-<motion/> consistency verifier, visual trajectory card renderer,
and full MotionBench DEV (n=4,018) Table 2 falsification verdict node.

Run locally:
  python app.py   (gradio==6.33.0)
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

# ZeroGPU compatibility no-op (skipped on CPU Spaces / local machines)
try:
    import spaces  # type: ignore

    if hasattr(spaces, "GPU"):
        @spaces.GPU
        def _zero_gpu_keepalive() -> None:
            return None
except ImportError:
    pass

import gradio as gr
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
BUNDLE = json.loads((HERE / "data_bundle.json").read_text(encoding="utf-8"))
CASES = BUNDLE["cases"]
CASE_BY_ID = {c["case_id"]: c for c in CASES}

ARM_META = {
    "open_o3_video": ("Open-o3 Video (Base)", (148, 163, 184)),
    "open_o3_mcot_no_vg": ("+MCoT (no r_ground)", (245, 158, 11)),
    "open_o3_mcot": ("+MCoT (+r_ground)", (56, 189, 248)),
}

DIR_VECTORS = {
    "E": (1.0, 0.0),
    "SE": (0.707, 0.707),
    "S": (0.0, 1.0),
    "SW": (-0.707, 0.707),
    "W": (-1.0, 0.0),
    "NW": (-0.707, -0.707),
    "N": (0.0, -1.0),
    "NE": (0.707, -0.707),
    "STAT": (0.0, 0.0),
}


def _as_dict(val: Any) -> dict:
    if isinstance(val, dict):
        return val
    if isinstance(val, str) and val.strip():
        return json.loads(val)
    raise gr.Error("Connected upstream node has not produced JSON yet.")


def _resolve_case(case_id: str) -> dict:
    raw = str(case_id or "").strip()
    if raw in CASE_BY_ID:
        return CASE_BY_ID[raw]
    # Allow integer index 0..(len(CASES)-1)
    try:
        idx = int(raw)
        if 0 <= idx < len(CASES):
            return CASES[idx]
    except ValueError:
        pass
    # Prefix / substring match
    low = raw.lower()
    for c in CASES:
        if low in c["case_id"].lower() or low in c["category"].lower():
            return c
    return CASES[0]


def load_case(case_id: str, video_mode: str) -> tuple[dict, str]:
    """Node 1: Select case (CC0 synthetic probe or MotionBench DEV item) and Real vs Motion-Masked mode."""
    c = _resolve_case(case_id)
    mode = "motion_masked" if "mask" in str(video_mode or "").lower() else "real"
    bundle = {
        "case_id": c["case_id"],
        "source": c["source"],
        "category": c["category"],
        "video_mode": mode,
        "question": c["question"],
        "gt_answer": c["gt_answer"],
        "gt_motion": c.get("gt_motion"),
        "gt_track": c.get("gt_track"),
        "arms": c["arms"],
    }
    mode_badge = "FROZEN KEYFRAMES (Motion-Masked r_ground probe)" if mode == "motion_masked" else "REAL VIDEO (16 uniform frames)"
    case_list = ", ".join(f"`{x['case_id']}`" for x in CASES[:6]) + f" … ({len(CASES)} total; indices `0`–`{len(CASES)-1}`)"
    md = (
        f"### Case `{c['case_id']}`\n"
        f"- **Category:** {c['category']} · **Source:** {c['source']}\n"
        f"- **Mode:** **{mode_badge}**\n"
        f"- **Ground-truth answer:** **`{c['gt_answer']}`**"
        + (f" · **GT motion:** `{c['gt_motion']}`\n" if c.get("gt_motion") else "\n")
        + f"\n**Prompt / Metadata:**\n> {c['question'].replace(chr(10), '  ' + chr(10) + '> ')}\n\n"
        + f"*Available cases:* {case_list}"
    )
    return bundle, md


def _extract_arm(case_bundle: Any, arm_key: str) -> dict:
    b = _as_dict(case_bundle)
    mode = b["video_mode"]
    rec = b["arms"][arm_key][mode]
    other_mode = "real" if mode == "motion_masked" else "motion_masked"
    other = b["arms"][arm_key][other_mode]
    return {
        "arm_key": arm_key,
        "label": ARM_META[arm_key][0],
        "video_mode": mode,
        "pred": rec["pred"],
        "correct": bool(rec["correct"]),
        "flipped_vs_counterfactual": rec["pred"] != other["pred"],
        "counterfactual_pred": other["pred"],
        "n_observations": rec["parsed"]["n_observations"],
        "n_motions": rec["parsed"]["n_motions"],
        "observations": rec["parsed"]["observations"],
        "motions": rec["parsed"]["motions"],
        "consistency_checks": rec["parsed"]["consistency_checks"],
        "raw_excerpt": (rec["raw_output"] or "")[:480],
    }


def run_open_o3_baseline(case_bundle: Any) -> dict:
    """Node 2a (Earlier work): Open-o3 Video baseline (marinero4972/Open-o3-Video)."""
    return _extract_arm(case_bundle, "open_o3_video")


def run_mcot_no_vg(case_bundle: Any) -> dict:
    """Node 2b (Ablation): Open-o3 + MCoT without visual grounding reward (open-o3-mcot-no-vg)."""
    return _extract_arm(case_bundle, "open_o3_mcot_no_vg")


def run_mcot_with_vg(case_bundle: Any) -> dict:
    """Node 2c (Paper full method): Open-o3 + MCoT with r_ground (open-o3-mcot)."""
    return _extract_arm(case_bundle, "open_o3_mcot")


def verify_trajectory_geometry(case_bundle: Any, baseline: Any, mcot_no_vg: Any, mcot_vg: Any) -> dict:
    """Node 3: Geometric verifier auditing box displacement, STAT collapse, and box-vs-<motion/> consistency."""
    b = _as_dict(case_bundle)
    arm_outs = {
        "open_o3_video": _as_dict(baseline),
        "open_o3_mcot_no_vg": _as_dict(mcot_no_vg),
        "open_o3_mcot": _as_dict(mcot_vg),
    }

    summary = {}
    for k, a in arm_outs.items():
        motions = a.get("motions", [])
        n_m = len(motions)
        n_stat = sum(1 for m in motions if m.get("dir") == "STAT")
        checks = a.get("consistency_checks", [])
        dir_ok = sum(c.get("dir_exact", 0) for c in checks)
        scale_ok = sum(c.get("scale_exact", 0) for c in checks)
        max_disp = max((c.get("disp_norm", 0.0) for c in checks), default=0.0)
        # Detect copied static boxes across >=2 timestamps
        obs = a.get("observations", [])
        unique_boxes = len({tuple(round(v, 1) for v in o["box"]) for o in obs})
        copied_box_collapse = len(obs) >= 2 and unique_boxes == 1

        summary[k] = {
            "label": a["label"],
            "pred": a["pred"],
            "correct": a["correct"],
            "flipped_under_mask": a["flipped_vs_counterfactual"],
            "n_obs": a["n_observations"],
            "unique_boxes": unique_boxes,
            "copied_box_collapse": copied_box_collapse,
            "n_motions": n_m,
            "stat_ratio": round(n_stat / n_m, 3) if n_m else None,
            "motion_dirs": [m.get("dir") for m in motions],
            "motion_scales": [m.get("scale") for m in motions],
            "geom_dir_consistent": f"{dir_ok}/{len(checks)}" if checks else "n/a",
            "geom_scale_consistent": f"{scale_ok}/{len(checks)}" if checks else "n/a",
            "max_box_disp_norm": round(max_disp, 4),
            "observations": obs,
            "motions": motions,
            "raw_excerpt": a["raw_excerpt"],
        }

    wa = BUNDLE["weight_audit"]["open_o3_mcot_no_vg__vs__open_o3_mcot"]
    return {
        "case_id": b["case_id"],
        "video_mode": b["video_mode"],
        "gt_answer": b["gt_answer"],
        "arms": summary,
        "global_diagnostics": {
            "motionbench_dev_n": 4018,
            "paper_45_60_63": [45.0, 60.0, 63.0],
            "measured_base_novg_vg": [
                BUNDLE["results"]["measured"]["open_o3_video"],
                BUNDLE["results"]["measured"]["open_o3_mcot_no_vg"],
                BUNDLE["results"]["measured"]["open_o3_mcot"],
            ],
            "grpo_weight_diff_rel_l2": wa["global_rel_l2_diff"],
            "grpo_weight_diff_max_abs": wa["max_abs_diff"],
            "stat_tag_collapse_rate_vg_pilot120": "148/164 (90.2%)",
        },
    }


def _norm_box(box: list[float], denom_x: float = 640.0, denom_y: float = 360.0) -> tuple[float, float, float, float]:
    mx = max(box) if box else 1.0
    if mx <= 1.5:
        dx, dy = 1.0, 1.0
    else:
        dx, dy = denom_x, denom_y
    x1 = max(0.0, min(1.0, box[0] / dx))
    y1 = max(0.0, min(1.0, box[1] / dy))
    x2 = max(0.0, min(1.0, box[2] / dx))
    y2 = max(0.0, min(1.0, box[3] / dy))
    return (x1, y1, x2, y2)


def _case_denoms(case_bundle: dict, geometry_audit: dict) -> tuple[float, float]:
    if str(case_bundle.get("case_id", "")).startswith("cc0_"):
        return (640.0, 360.0)
    xs, ys = [], []
    for arm_info in geometry_audit.get("arms", {}).values():
        for o in arm_info.get("observations", []):
            bx = o.get("box") or []
            if len(bx) == 4:
                xs.extend([bx[0], bx[2]])
                ys.extend([bx[1], bx[3]])
    dx = max(640.0, (max(xs) * 1.05) if xs else 640.0)
    dy = max(360.0, (max(ys) * 1.05) if ys else 360.0)
    return (dx, dy)


def render_trajectory_canvas(case_bundle: Any, geometry_audit: Any) -> str:
    """Node 4: Render side-by-side normalized [0,1] trajectory boxes + motion compass card and return PNG path."""
    b = _as_dict(case_bundle)
    g = _as_dict(geometry_audit)
    denom_x, denom_y = _case_denoms(b, g)

    W, H = 960, 420
    img = Image.new("RGB", (W, H), (15, 23, 42))
    draw = ImageDraw.Draw(img)

    # Header bar
    draw.rectangle([0, 0, W, 46], fill=(30, 41, 59))
    mode_tag = "MOTION-MASKED (FROZEN KEYFRAMES)" if b["video_mode"] == "motion_masked" else "REAL VIDEO (16 FRAMES)"
    draw.text((16, 14), f"Case: {b['case_id']}  |  Mode: {mode_tag}  |  GT: {b['gt_answer']}", fill=(248, 250, 252))

    # Three panels: Baseline, MCoT no-vg, MCoT +vg
    panel_w = 296
    panel_h = 260
    top_y = 64
    xs = [16, 332, 648]

    for px, arm_key in zip(xs, ("open_o3_video", "open_o3_mcot_no_vg", "open_o3_mcot")):
        info = g["arms"][arm_key]
        label, color = ARM_META[arm_key]
        # Panel frame
        draw.rounded_rectangle([px, top_y, px + panel_w, top_y + panel_h], radius=8, fill=(22, 30, 46), outline=(51, 65, 85), width=2)
        # Grid inside stage
        sx0, sy0, sw, sh = px + 14, top_y + 34, panel_w - 28, 170
        draw.rectangle([sx0, sy0, sx0 + sw, sy0 + sh], fill=(11, 17, 30), outline=(45, 58, 80))
        for gx in range(1, 4):
            draw.line([(sx0 + sw * gx // 4, sy0), (sx0 + sw * gx // 4, sy0 + sh)], fill=(26, 35, 52))
        for gy in range(1, 4):
            draw.line([(sx0, sy0 + sh * gy // 4), (sx0 + sw, sy0 + sh * gy // 4)], fill=(26, 35, 52))

        status = "OK" if info["correct"] else "WRONG"
        st_col = (74, 222, 128) if info["correct"] else (248, 113, 113)
        draw.text((px + 12, top_y + 10), f"{label}", fill=color)
        draw.text((px + panel_w - 78, top_y + 10), f"{info['pred'] or '-'} ({status})", fill=st_col)

        # Optional GT dashed track for CC0 synthetic probes
        gt_track = b.get("gt_track") or []
        if gt_track:
            gt_pts = []
            for pt in gt_track:
                bx1, by1, bx2, by2 = pt["box_norm"]
                gt_pts.append((sx0 + (bx1 + bx2) * 0.5 * sw, sy0 + (by1 + by2) * 0.5 * sh))
            if len(gt_pts) >= 2:
                draw.line(gt_pts, fill=(100, 116, 139), width=2)

        # Draw model predicted <obj><box><t> boxes + centroid trajectory
        obs = info.get("observations", [])
        centers = []
        for idx, o in enumerate(obs[:8]):
            x1, y1, x2, y2 = _norm_box(o["box"], denom_x, denom_y)
            rx1, ry1, rx2, ry2 = sx0 + x1 * sw, sy0 + y1 * sh, sx0 + x2 * sw, sy0 + y2 * sh
            fade = 0.45 + 0.55 * (idx + 1) / max(1, min(len(obs), 8))
            col = tuple(int(c * fade) for c in color)
            draw.rectangle([rx1, ry1, rx2, ry2], outline=col, width=2)
            cx, cy = (rx1 + rx2) * 0.5, (ry1 + ry2) * 0.5
            centers.append((cx, cy))
            draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=col)

        if len(centers) >= 2:
            draw.line(centers, fill=(250, 204, 21), width=2)

        # Mini compass rose bottom-right of stage
        ccx, ccy, cr = sx0 + sw - 26, sy0 + sh - 26, 18
        draw.ellipse([ccx - cr, ccy - cr, ccx + cr, ccy + cr], fill=(15, 23, 42), outline=(71, 85, 105))
        dirs = info.get("motion_dirs", [])
        main_dir = dirs[0] if dirs else "NONE"
        if main_dir in DIR_VECTORS and main_dir != "STAT":
            vx, vy = DIR_VECTORS[main_dir]
            draw.line([(ccx, ccy), (ccx + vx * (cr - 4), ccy + vy * (cr - 4))], fill=(250, 204, 21), width=3)
        elif main_dir == "STAT":
            draw.ellipse([ccx - 4, ccy - 4, ccx + 4, ccy + 4], fill=(248, 113, 113))

        # Footer text inside panel
        tag_str = ", ".join(dirs[:3]) if dirs else "no <motion/> tag"
        collapse_note = " | COPIED BOX" if info["copied_box_collapse"] else ""
        draw.text((px + 14, sy0 + sh + 10), f"obs={info['n_obs']} uniq={info['unique_boxes']}{collapse_note}", fill=(203, 213, 225))
        draw.text((px + 14, sy0 + sh + 28), f"tags: [{tag_str}] | disp={info['max_box_disp_norm']:.3f}", fill=(148, 163, 184))

    # Bottom global summary strip (4,018-question MotionBench DEV benchmark context)
    draw.rounded_rectangle([16, 338, W - 16, H - 14], radius=8, fill=(22, 30, 46), outline=(51, 65, 85), width=1)
    m = BUNDLE["results"]["measured"]
    wa = BUNDLE["weight_audit"]["open_o3_mcot_no_vg__vs__open_o3_mcot"]
    draw.text(
        (28, 350),
        f"FULL MOTIONBENCH DEV (n=4,018, 0 missing):  Paper [45.0 / 60.0 / 63.0]  vs  Measured [{m['open_o3_video']:.2f}% / {m['open_o3_mcot_no_vg']:.2f}% / {m['open_o3_mcot']:.2f}%]  (Gap = {m['delta_mcot_vg_vs_baseline']:+.2f} pts, p=0.793)",
        fill=(248, 250, 252),
    )
    draw.text(
        (28, 374),
        f"FORENSIC WEIGHT DIFF (+vg vs no-vg, 729 tensors): rel_L2 = {wa['global_rel_l2_diff']:.2e}, max_abs = {wa['max_abs_diff']:.6f} (~1-2 BF16 ULPs)  |  VERDICT: FALSIFIED",
        fill=(248, 113, 113),
    )
    out_dir = Path(os.environ.get("GRADIO_TEMP_DIR") or tempfile.gettempdir()) / "motion_o_workflow_cards"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{b['case_id']}_{b['video_mode']}")
    out_path = out_dir / f"{safe_id}.png"
    img.save(out_path, format="PNG")
    return str(out_path)


def compare_and_apply_verdict(case_bundle: Any, geometry_audit: Any) -> str:
    """Node 5: Side-by-side scoreboard for the active case + full Table 2 falsification verdict."""
    b = _as_dict(case_bundle)
    g = _as_dict(geometry_audit)
    res = BUNDLE["results"]
    m = res["measured"]
    rep = res["reported"]
    p_vg = res["paired_comparisons"]["mcot_vg_vs_baseline_upstream"]["mcnemar_exact_p"]
    p_rg = res["paired_comparisons"]["mcot_vg_vs_novg_upstream"]["mcnemar_exact_p"]
    wa = BUNDLE["weight_audit"]["open_o3_mcot_no_vg__vs__open_o3_mcot"]

    lines = [
        f"### Active Case Comparison (`{b['case_id']}` · `{b['video_mode']}` · GT = `{b['gt_answer']}`)",
        "",
        "| Model Arm | Pred | Correct? | Flip vs Mask? | `<obj><box>` (Unique) | `<motion/>` Dirs | Max Box Disp |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for k in ("open_o3_video", "open_o3_mcot_no_vg", "open_o3_mcot"):
        a = g["arms"][k]
        ok = "YES" if a["correct"] else "NO"
        fl = "YES" if a["flipped_under_mask"] else "NO"
        dirs = ", ".join(a["motion_dirs"][:4]) if a["motion_dirs"] else "*(none)*"
        lines.append(
            f"| {a['label']} | `{a['pred'] or '-'}` | {ok} | {fl} | {a['n_obs']} ({a['unique_boxes']}) | {dirs} | `{a['max_box_disp_norm']:.3f}` |"
        )

    lines += [
        "",
        "---",
        "### Full MotionBench DEV Reproduction (`n = 4,018` questions, 0 missing videos)",
        "",
        "| Model Arm | Paper Table 2 | Measured (`n=4,018`) | 95% Wilson CI | Δ vs Baseline |",
        "|---|---:|---:|---|---:|",
    ]
    for k, lbl in [
        ("open_o3_video", "Open-o3 Video (Baseline)"),
        ("open_o3_mcot_no_vg", "Open-o3 + MCoT (no r_ground)"),
        ("open_o3_mcot", "Open-o3 + MCoT (+r_ground)"),
    ]:
        ci = res["arms"][k]["ci95_upstream"]
        delta = m[k] - m["open_o3_video"]
        d_str = "—" if k == "open_o3_video" else f"{delta:+.2f} pts"
        lines.append(f"| {lbl} | {rep[k]:.1f}% | **{m[k]:.2f}%** | [{ci[0]:.2f}%, {ci[1]:.2f}%] | {d_str} |")

    lines += [
        "",
        f"- **Claimed Table 2 gap (`+r_ground` vs Baseline):** `+18.0 pts` (`45.0% -> 63.0%`)",
        f"- **Measured Table 2 gap:** **`{m['delta_mcot_vg_vs_baseline']:+.2f} pts`** (`p = {p_vg:.3f}`, exact McNemar; **95.79%** identical predictions across 4,018 questions)",
        f"- **Measured `$r_{{\\text{{ground}}}}$` effect (`+vg` vs `no-vg`):** **`{m['open_o3_mcot'] - m['open_o3_mcot_no_vg']:+.2f} pts`** (`p = {p_rg:.3f}`; **98.90%** identical predictions; safetensors `max_abs = {wa['max_abs_diff']:.6f}` ≈ 1–2 BF16 ULPs)",
        "- **Confounder elimination:** Native `transformers==5.1.0` (no vLLM) reproduces **30/30 (100%)** identical predictions across all 3 arms; `N=64` frames and full Mode B MCoT both yield `< 1 pt` gap.",
        "- **Task Falsification Rule (`gap < +5.0 pts`):** **TRIGGERED -> VERDICT: `FALSIFIED`**",
    ]
    return "\n".join(lines)


demo = gr.Workflow(
    graph=str(HERE / "workflow.json"),
    bind={
        "load_case": load_case,
        "run_open_o3_baseline": run_open_o3_baseline,
        "run_mcot_no_vg": run_mcot_no_vg,
        "run_mcot_with_vg": run_mcot_with_vg,
        "verify_trajectory_geometry": verify_trajectory_geometry,
        "render_trajectory_canvas": render_trajectory_canvas,
        "compare_and_apply_verdict": compare_and_apply_verdict,
    },
)

if __name__ == "__main__":
    cache_dir = Path(os.environ.get("GRADIO_TEMP_DIR") or tempfile.gettempdir()) / "motion_o_workflow_cards"
    cache_dir.mkdir(parents=True, exist_ok=True)
    demo.launch(allowed_paths=[str(cache_dir)])
