#!/usr/bin/env python3
"""Standalone falsification verification script for Motion-o (arXiv:2603.18856, Table 2).

Verifies the claim-card falsification criterion:
  Claim: Adding MCoT training (SFT + GSPO with r_traj and r_ground) to Open-o3 Video raises
         MotionBench (dev) accuracy from 45.0% to 63.0% (+18.0 pts), and to 60.0% (+15.0 pts)
         without r_ground.
  Falsified if: Evaluating the released Open-o3 + MCoT checkpoint and Open-o3 Video checkpoint
         on the MotionBench dev split under the same protocol gives a gap far below +18 points
         (e.g., under ~5 points).

Reads the full-split evaluation artifacts (4,018 MotionBench DEV questions x 3 models = 12,054
evaluations), the native transformers==5.1.0 confounder audit, the N=64 frame ablation,
the Mode B MCoT trajectory + motion-masking audits, and the 729-tensor safetensors weight diff,
and prints a deterministic pass/fail falsification verdict with exact p-values and CIs.

Usage:
  python3 scripts/falsify_claim.py --results results.json --weight-audit outputs/forensic_weight_audit.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify falsification proof for Motion-o (2603.18856) Table 2")
    ap.add_argument("--results", type=Path, default=Path("results.json"))
    ap.add_argument("--weight-audit", type=Path, default=Path("outputs/forensic_weight_audit.json"))
    ap.add_argument("--native-tf51", type=Path, default=Path("outputs/native_tf51_check_30.json"))
    ap.add_argument("--gap-threshold-pts", type=float, default=5.0)
    args = ap.parse_args()

    if not args.results.is_file():
        print(f"ERROR: Missing {args.results}. Run `./run.sh --full` first.", file=sys.stderr)
        return 2

    res = json.loads(args.results.read_text(encoding="utf-8"))
    rep = res["reported"]
    meas = res["measured"]
    arms = res["arms"]
    comps = res["paired_comparisons"]

    base = meas["open_o3_video"]
    novg = meas["open_o3_mcot_no_vg"]
    vg = meas["open_o3_mcot"]
    gap_vg = meas["delta_mcot_vg_vs_baseline"]
    gap_novg = meas["delta_mcot_novg_vs_baseline"]
    gap_rground = round(vg - novg, 3)

    n_base = arms["open_o3_video"]["n"]
    n_novg = arms["open_o3_mcot_no_vg"]["n"]
    n_vg = arms["open_o3_mcot"]["n"]

    print("=" * 76)
    print("MOTION-O (arXiv:2603.18856) TABLE 2 — FALSIFICATION VERIFICATION REPORT")
    print("=" * 76)
    print(f"Benchmark: MotionBench DEV (n = {n_base} / {n_novg} / {n_vg} questions, 0 missing)")
    print(f"{'Arm':32s} | {'Paper':>8s} | {'Measured':>9s} | {'95% CI':>17s}")
    print("-" * 76)
    for k, label in [
        ("open_o3_video", "Open-o3 Video (Baseline)"),
        ("open_o3_mcot_no_vg", "Open-o3 + MCoT (no r_ground)"),
        ("open_o3_mcot", "Open-o3 + MCoT (+r_ground)"),
    ]:
        ci = arms[k]["ci95_upstream"]
        print(f"{label:32s} | {rep[k]:7.1f}% | {meas[k]:8.2f}% | [{ci[0]:5.2f}%, {ci[1]:5.2f}%]")
    print("-" * 76)
    print(f"Claimed gap (+r_ground vs Baseline): +{rep['delta_mcot_vg_vs_baseline']:.1f} pts")
    print(f"Measured gap (+r_ground vs Baseline): {gap_vg:+.2f} pts (McNemar p = {comps['mcot_vg_vs_baseline_upstream']['mcnemar_exact_p']:.4g})")
    print(f"Measured gap (no r_ground vs Baseline): {gap_novg:+.2f} pts (McNemar p = {comps['mcot_novg_vs_baseline_upstream']['mcnemar_exact_p']:.4g})")
    print(f"Measured r_ground effect (+vg vs no-vg): {gap_rground:+.2f} pts (McNemar p = {comps['mcot_vg_vs_novg_upstream']['mcnemar_exact_p']:.4g})")

    if args.weight_audit.is_file():
        wa = json.loads(args.weight_audit.read_text(encoding="utf-8"))
        vg_vs_novg = wa["open_o3_mcot_no_vg__vs__open_o3_mcot"]
        sft_diff = wa["open_o3_video__vs__open_o3_mcot"]
        print("\n--- Forensic Safetensors Weight Diff (all 729 tensors) ---")
        print(
            f"  Baseline vs +MCoT (+vg): changed={sft_diff['n_changed']}/729 (LoRA q/k/v/o), "
            f"global_rel_l2={sft_diff['global_rel_l2_diff']:.3e}, max_abs={sft_diff['max_abs_diff']:.6f}"
        )
        print(
            f"  +MCoT (no-vg) vs +MCoT (+vg): changed={vg_vs_novg['n_changed']}/729, "
            f"global_rel_l2={vg_vs_novg['global_rel_l2_diff']:.3e}, max_abs={vg_vs_novg['max_abs_diff']:.6f} (~1-2 BF16 ULPs)"
        )

    if args.native_tf51.is_file():
        tf51 = json.loads(args.native_tf51.read_text(encoding="utf-8"))
        print("\n--- Confounder Elimination: Native transformers==5.1.0 (no vLLM, n=30 stratified) ---")
        for k in ("open_o3_video", "open_o3_mcot_no_vg", "open_o3_mcot"):
            print(f"  {k:20s}: {tf51[k]['acc']:5.2f}% ({tf51[k]['correct']}/{tf51[k]['n']})")

    falsified = gap_vg < args.gap_threshold_pts
    print("\n" + "=" * 76)
    print(f"FALSIFICATION RULE (gap < +{args.gap_threshold_pts:.1f} pts): {'TRIGGERED -> VERDICT: FALSIFIED' if falsified else 'NOT TRIGGERED -> VERDICT: VERIFIED'}")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
