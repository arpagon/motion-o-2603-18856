#!/usr/bin/env python3
"""Build clean, self-contained, license-compliant data bundles for:
  1. spaces/explainer/ (single-screen interactive Explainer Space)
  2. spaces/workflow/  (Gradio 6.33 gr.Workflow Space)
  3. datasets/motion-o-motionbench-dev-traces/ (Open Artifact HF Dataset)

Zero MotionBench raw .mp4 files are ever copied or redistributed (strictly respecting MotionBench terms).
Only our 3 original CC0 synthetic clips (<20 KB each) and structured JSON/JSONL evaluation outputs are packaged.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from analyze_results import parse_mcot_trace  # noqa: E402


def load_jsonl_map(folder: Path, arm: str) -> dict[str, dict]:
    out = {}
    for p in sorted(folder.glob(f"{arm}_shard*.jsonl")):
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    out[r["uid"]] = r
    return out


def build_cases_bundle() -> list[dict]:
    cases = []

    # 1. Three original CC0 synthetic motion clips (100% open CC0 video + exact GT tracks!)
    cc0_manifest = json.loads((ROOT / "assets/cc0_clips/manifest.json").read_text(encoding="utf-8"))
    cc0_evals = json.loads((ROOT / "outputs/cc0_clips_eval.json").read_text(encoding="utf-8"))
    by_key = {(r["clip_id"], r["arm_key"], bool(r["motion_mask"])): r for r in cc0_evals}

    for clip in cc0_manifest:
        cid = clip["id"]
        arms_data = {}
        for arm in ("open_o3_video", "open_o3_mcot_no_vg", "open_o3_mcot"):
            arms_data[arm] = {}
            for mode_name, masked in (("real", False), ("motion_masked", True)):
                rec = by_key[(cid, arm, masked)]
                raw = rec["raw_output"]
                parsed = parse_mcot_trace(raw)
                # Extract <answer>
                import re
                m = re.search(r"<answer>(.*?)</answer>", raw, re.I | re.S)
                pred = m.group(1).strip()[:1].upper() if m else ""
                arms_data[arm][mode_name] = {
                    "pred": pred,
                    "correct": int(pred == clip["gt_answer"]),
                    "raw_output": raw,
                    "parsed": parsed,
                    "latency_s": rec["latency_s"],
                }
        cases.append(
            {
                "case_id": cid,
                "source": "CC0 Synthetic Probe (Exact GT Track)",
                "category": "Synthetic Motion Probe",
                "video_file": clip["video_file"],
                "question": clip["question"],
                "gt_answer": clip["gt_answer"],
                "gt_motion": clip["gt_motion"],
                "gt_track": clip["gt_track_sample"],
                "arms": arms_data,
            }
        )

    # 2. Twelve curated real MotionBench DEV cases (2 per category, zero raw video redistributed!)
    curated_uids = [
        ("0xn2krjNMvFlo3qX", "Action Order"),
        ("NRXEkLPYbXrdBwON", "Action Order"),
        ("dOCHIh80lDxsubZu_1", "Camera Motion"),
        ("gadYSSuWePmBtHeD_1", "Camera Motion"),
        ("oMruOupOxXDkBuHC_1", "Location-related Motion"),
        ("CDQavQaVTxauPq3b_1", "Location-related Motion"),
        ("vUQR89Ndramo7cdW_0", "Motion Recognition"),
        ("zHAHbOT7XuhikPVP_3", "Motion Recognition"),
        ("jp40f7g34rH5FeYQ_0", "Motion-related Objects"),
        ("iMBniSEKwQPPpWIJ", "Motion-related Objects"),
        ("tbIH3i3ocl8dmUL9", "Repetition Count"),
        ("w2edLpOZwvf1gdmZ", "Repetition Count"),
    ]
    mb_real = {a: load_jsonl_map(ROOT / "outputs/pilot120_mode_b_f16", a) for a in ("open_o3_video", "open_o3_mcot_no_vg", "open_o3_mcot")}
    mb_mask = {a: load_jsonl_map(ROOT / "outputs/mode_b_masked_120", a) for a in ("open_o3_video", "open_o3_mcot_no_vg", "open_o3_mcot")}
    mb_mode_a = {a: load_jsonl_map(ROOT / "outputs/full_mode_a_f16", a) for a in ("open_o3_video", "open_o3_mcot_no_vg", "open_o3_mcot")}

    for idx, (uid, cat) in enumerate(curated_uids):
        if uid not in mb_real["open_o3_mcot"]:
            continue
        ref_row = mb_real["open_o3_mcot"][uid]
        arms_data = {}
        for arm in ("open_o3_video", "open_o3_mcot_no_vg", "open_o3_mcot"):
            r_real = mb_real[arm][uid]
            r_mask = mb_mask[arm][uid]
            r_ma = mb_mode_a[arm].get(uid, {})
            arms_data[arm] = {
                "real": {
                    "pred": r_real["pred_fallback"],
                    "correct": r_real["correct_fallback"],
                    "mode_a_pred": r_ma.get("pred_upstream", ""),
                    "mode_a_correct": r_ma.get("correct_upstream", 0),
                    "raw_output": r_real["raw_output"],
                    "parsed": parse_mcot_trace(r_real["raw_output"]),
                },
                "motion_masked": {
                    "pred": r_mask["pred_fallback"],
                    "correct": r_mask["correct_fallback"],
                    "raw_output": r_mask["raw_output"],
                    "parsed": parse_mcot_trace(r_mask["raw_output"]),
                },
            }
        cases.append(
            {
                "case_id": f"mb_{idx:02d}_{uid}",
                "uid": uid,
                "source": "MotionBench DEV (zai-org/MotionBench, metadata-only)",
                "category": cat,
                "video_type": ref_row.get("video_type", ""),
                "video_file": None,
                "question": f"MotionBench DEV item `{uid}` ({cat} · {ref_row.get('video_type', '')}) — raw clip omitted to respect MotionBench non-redistribution terms.",
                "gt_answer": ref_row["gt"],
                "gt_motion": None,
                "gt_track": None,
                "arms": arms_data,
            }
        )
    return cases


def build_open_artifact_dataset():
    ds_dir = ROOT / "datasets" / "motion-o-motionbench-dev-traces"
    data_dir = ds_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Full 12,054 Mode A DEV predictions (merged paired JSONL + per-arm JSONL)
    arms = ("open_o3_video", "open_o3_mcot_no_vg", "open_o3_mcot")
    full_maps = {a: load_jsonl_map(ROOT / "outputs/full_mode_a_f16", a) for a in arms}
    uids = sorted(full_maps["open_o3_video"].keys())

    with open(data_dir / "motionbench_dev_4018_paired.jsonl", "w", encoding="utf-8") as fout:
        for u in uids:
            r0, r1, r2 = full_maps["open_o3_video"][u], full_maps["open_o3_mcot_no_vg"][u], full_maps["open_o3_mcot"][u]
            row = {
                "uid": u,
                "key": r0["key"],
                "question_type": r0["question_type"],
                "video_type": r0["video_type"],
                "gt": r0["gt"],
                "open_o3_video_pred": r0["pred_upstream"],
                "open_o3_video_correct": r0["correct_upstream"],
                "open_o3_mcot_no_vg_pred": r1["pred_upstream"],
                "open_o3_mcot_no_vg_correct": r1["correct_upstream"],
                "open_o3_mcot_pred": r2["pred_upstream"],
                "open_o3_mcot_correct": r2["correct_upstream"],
                "all_three_agree": int(r0["pred_upstream"] == r1["pred_upstream"] == r2["pred_upstream"]),
                "no_vg_eq_vg": int(r1["pred_upstream"] == r2["pred_upstream"]),
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 2. Pilot N=64 paired JSONL
    f64_maps = {a: load_jsonl_map(ROOT / "outputs/pilot120_mode_a_f64", a) for a in arms}
    with open(data_dir / "pilot120_frames64_paired.jsonl", "w", encoding="utf-8") as fout:
        for u in sorted(f64_maps["open_o3_video"].keys()):
            r0, r1, r2 = f64_maps["open_o3_video"][u], f64_maps["open_o3_mcot_no_vg"][u], f64_maps["open_o3_mcot"][u]
            fout.write(
                json.dumps(
                    {
                        "uid": u,
                        "question_type": r0["question_type"],
                        "gt": r0["gt"],
                        "open_o3_video_pred": r0["pred_upstream"],
                        "open_o3_video_correct": r0["correct_upstream"],
                        "open_o3_mcot_no_vg_pred": r1["pred_upstream"],
                        "open_o3_mcot_no_vg_correct": r1["correct_upstream"],
                        "open_o3_mcot_pred": r2["pred_upstream"],
                        "open_o3_mcot_correct": r2["correct_upstream"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # 3. Mode B MCoT (real + motion-masked) paired traces with parsed geometry
    mb_real = {a: load_jsonl_map(ROOT / "outputs/pilot120_mode_b_f16", a) for a in arms}
    mb_mask = {a: load_jsonl_map(ROOT / "outputs/mode_b_masked_120", a) for a in arms}
    with open(data_dir / "pilot120_mcot_real_vs_masked.jsonl", "w", encoding="utf-8") as fout:
        for u in sorted(mb_real["open_o3_video"].keys()):
            entry = {
                "uid": u,
                "question_type": mb_real["open_o3_video"][u]["question_type"],
                "gt": mb_real["open_o3_video"][u]["gt"],
            }
            for a in arms:
                rr, rm = mb_real[a][u], mb_mask[a][u]
                entry[f"{a}_real_pred"] = rr["pred_fallback"]
                entry[f"{a}_real_correct"] = rr["correct_fallback"]
                entry[f"{a}_real_raw"] = rr["raw_output"]
                entry[f"{a}_real_motions"] = parse_mcot_trace(rr["raw_output"])["motions"]
                entry[f"{a}_masked_pred"] = rm["pred_fallback"]
                entry[f"{a}_masked_correct"] = rm["correct_fallback"]
                entry[f"{a}_masked_raw"] = rm["raw_output"]
                entry[f"{a}_masked_motions"] = parse_mcot_trace(rm["raw_output"])["motions"]
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # 4. Copy summary artifacts (native tf51, forensic weight audit, results.json, cc0 eval)
    shutil.copy2(ROOT / "results.json", data_dir / "results_summary.json")
    shutil.copy2(ROOT / "outputs/forensic_weight_audit.json", data_dir / "forensic_weight_audit_729_tensors.json")
    shutil.copy2(ROOT / "outputs/native_tf51_check_30.json", data_dir / "native_transformers_5_1_0_check_30.json")
    shutil.copy2(ROOT / "outputs/motion_masking_audit_summary.json", data_dir / "motion_masking_audit_summary.json")
    shutil.copy2(ROOT / "outputs/cc0_clips_eval.json", data_dir / "cc0_synthetic_probes_eval.json")
    print(f"[build_space_data] Built Open Artifact dataset in {ds_dir}")


def main():
    cases = build_cases_bundle()
    results = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    weight_audit = json.loads((ROOT / "outputs/forensic_weight_audit.json").read_text(encoding="utf-8"))
    mask_audit = json.loads((ROOT / "outputs/motion_masking_audit_summary.json").read_text(encoding="utf-8"))
    native_tf51 = json.loads((ROOT / "outputs/native_tf51_check_30.json").read_text(encoding="utf-8"))

    # Export to spaces/explainer/
    exp_dir = ROOT / "spaces/explainer"
    exp_dir.mkdir(parents=True, exist_ok=True)
    for mp4 in (ROOT / "assets/cc0_clips").glob("*.mp4"):
        shutil.copy2(mp4, exp_dir / mp4.name)
    bundle = {
        "results": results,
        "weight_audit": weight_audit,
        "mask_audit": mask_audit,
        "native_tf51": {
            k: {"acc": v["acc"], "correct": v["correct"], "n": v["n"], "transformers_version": v["transformers_version"]}
            for k, v in native_tf51.items()
        },
        "pilot_summary": {
            "mode_a_f16_120": {"open_o3_video": 52.50, "open_o3_mcot_no_vg": 52.50, "open_o3_mcot": 52.50},
            "mode_a_f64_120": {"open_o3_video": 52.50, "open_o3_mcot_no_vg": 53.33, "open_o3_mcot": 53.33},
            "mode_b_mcot_120": {"open_o3_video": 50.00, "open_o3_mcot_no_vg": 50.83, "open_o3_mcot": 50.00},
            "mode_b_masked_120": {"open_o3_video": 50.83, "open_o3_mcot_no_vg": 55.00, "open_o3_mcot": 54.17},
        },
        "cases": cases,
    }
    (exp_dir / "data.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"[build_space_data] Wrote {exp_dir / 'data.json'} ({len(cases)} cases)")

    # Export to spaces/workflow/
    wf_dir = ROOT / "spaces/workflow"
    wf_dir.mkdir(parents=True, exist_ok=True)
    (wf_dir / "data_bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"[build_space_data] Wrote {wf_dir / 'data_bundle.json'}")

    build_open_artifact_dataset()


if __name__ == "__main__":
    main()
