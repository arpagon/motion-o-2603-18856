#!/usr/bin/env python3
"""Generate workflow.json (Gradio 6.33 gr.Workflow schema_version 2) for Motion-o audit pipeline."""

from __future__ import annotations

import json
from pathlib import Path


def port(pid: str, label: str, typ: str, required: bool = False, idx: int | None = None) -> dict:
    p = {"id": pid, "label": label, "type": typ}
    if required:
        p["required"] = True
    if idx is not None:
        p["output_index"] = idx
    return p


def ref(nid: str, label: str, typ: str, value, x: int, y: int, width: int = 240) -> dict:
    return {
        "id": nid,
        "role": "reference",
        "label": label,
        "asset_type": typ,
        "inputs": [port("in", label, typ)],
        "outputs": [port("out", label, typ)],
        "data": {"out": value},
        "x": x,
        "y": y,
        "width": width,
    }


def fn(nid: str, label: str, name: str, inputs: list[tuple[str, str]], outputs: list[tuple[str, str]], x: int, y: int) -> dict:
    return {
        "id": nid,
        "role": "operator",
        "kind": "fn",
        "source": "fn",
        "fn": name,
        "label": label,
        "inputs": [port(f"in_{p}", p, t, required=True) for p, t in inputs],
        "outputs": [port(f"out_{i}", lbl, t, idx=i) for i, (lbl, t) in enumerate(outputs)],
        "data": {},
        "x": x,
        "y": y,
        "width": 260,
    }


def subj(nid: str, label: str, typ: str, x: int, y: int, width: int = 420) -> dict:
    return {
        "id": nid,
        "role": "subject",
        "label": label,
        "asset_type": typ,
        "inputs": [port("in", label, typ)],
        "outputs": [port("out", label, typ)],
        "data": {},
        "x": x,
        "y": y,
        "width": width,
    }


def build() -> dict:
    references = [
        ref("ref_case", "Case ID (0-14, or cc0_east_ball)", "text", "cc0_east_ball", 20, 180, width=250),
        ref("ref_mode", "Video mode (real | motion_masked)", "text", "real", 20, 380, width=250),
    ]

    operators = [
        fn(
            "op_load",
            "1. Load case & video mode",
            "load_case",
            [("case_id", "text"), ("video_mode", "text")],
            [("Case bundle", "json"), ("Question summary", "markdown")],
            320,
            270,
        ),
        fn(
            "op_base",
            "2a. Open-o3 Video (earlier work)",
            "run_open_o3_baseline",
            [("case_bundle", "json")],
            [("Baseline output", "json")],
            640,
            60,
        ),
        fn(
            "op_novg",
            "2b. Open-o3 + MCoT (no r_ground)",
            "run_mcot_no_vg",
            [("case_bundle", "json")],
            [("MCoT no-vg output", "json")],
            640,
            270,
        ),
        fn(
            "op_vg",
            "2c. Open-o3 + MCoT (+r_ground)",
            "run_mcot_with_vg",
            [("case_bundle", "json")],
            [("MCoT +vg output", "json")],
            640,
            480,
        ),
        fn(
            "op_geom",
            "3. Geometric trajectory verifier",
            "verify_trajectory_geometry",
            [("case_bundle", "json"), ("baseline", "json"), ("mcot_no_vg", "json"), ("mcot_vg", "json")],
            [("Geometry & STAT audit", "json")],
            980,
            180,
        ),
        fn(
            "op_plot",
            "4. Render trajectory & compass card",
            "render_trajectory_canvas",
            [("case_bundle", "json"), ("geometry_audit", "json")],
            [("Trajectory diagnostic", "image")],
            980,
            430,
        ),
        fn(
            "op_board",
            "5. Side-by-side scoreboard & verdict",
            "compare_and_apply_verdict",
            [("case_bundle", "json"), ("geometry_audit", "json")],
            [("Comparison & Verdict", "markdown")],
            1320,
            240,
        ),
    ]

    subjects = [
        subj("sub_question", "Active case & options", "markdown", 320, 560, width=280),
        subj("sub_plot", "Trajectory & <motion/> compass", "image", 1320, 470, width=460),
        subj("sub_board", "3-Model Scoreboard & Table 2 Verdict", "markdown", 1660, 120, width=480),
        subj("sub_geom", "Parsed geometry & weight-diff JSON", "json", 1660, 470, width=380),
    ]

    raw_edges = [
        ("ref_case", "out", "op_load", "in_case_id", "text"),
        ("ref_mode", "out", "op_load", "in_video_mode", "text"),
        ("op_load", "out_1", "sub_question", "in", "markdown"),
        ("op_load", "out_0", "op_base", "in_case_bundle", "json"),
        ("op_load", "out_0", "op_novg", "in_case_bundle", "json"),
        ("op_load", "out_0", "op_vg", "in_case_bundle", "json"),
        ("op_load", "out_0", "op_geom", "in_case_bundle", "json"),
        ("op_base", "out_0", "op_geom", "in_baseline", "json"),
        ("op_novg", "out_0", "op_geom", "in_mcot_no_vg", "json"),
        ("op_vg", "out_0", "op_geom", "in_mcot_vg", "json"),
        ("op_load", "out_0", "op_plot", "in_case_bundle", "json"),
        ("op_geom", "out_0", "op_plot", "in_geometry_audit", "json"),
        ("op_plot", "out_0", "sub_plot", "in", "image"),
        ("op_load", "out_0", "op_board", "in_case_bundle", "json"),
        ("op_geom", "out_0", "op_board", "in_geometry_audit", "json"),
        ("op_board", "out_0", "sub_board", "in", "markdown"),
        ("op_geom", "out_0", "sub_geom", "in", "json"),
    ]
    edges = [
        {
            "id": f"e{i + 1}",
            "from_node_id": f_n,
            "from_port_id": f_p,
            "to_node_id": t_n,
            "to_port_id": t_p,
            "type": typ,
        }
        for i, (f_n, f_p, t_n, t_p, typ) in enumerate(raw_edges)
    ]

    return {
        "schema_version": "2",
        "name": "Motion-o vs Open-o3 Video: 3-Arm Trajectory & Motion-Masking Audit",
        "description": (
            "Side-by-side gr.Workflow comparing Open-o3 Video (baseline), Open-o3 + MCoT (no r_ground), "
            "and Open-o3 + MCoT (+r_ground) on real video vs frozen-keyframe motion-masked video, "
            "with geometric trajectory consistency checks and Table 2 reproduction verdict (arXiv:2603.18856)."
        ),
        "references": references,
        "operators": operators,
        "subjects": subjects,
        "edges": edges,
    }


def main():
    out = Path(__file__).parent / "workflow.json"
    out.write_text(json.dumps(build(), indent=2), encoding="utf-8")
    print(f"[workflow] Wrote {out}")


if __name__ == "__main__":
    main()
