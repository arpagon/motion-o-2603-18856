---
title: "Motion-o vs Open-o3 Video: 3-Arm Audit Workflow"
emoji: 🧭
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
python_version: '3.12'
pinned: false
license: mit
short_description: "gr.Workflow auditing Open-o3 vs Motion-o trajectories"
tags:
  - gradio-workflow
  - neurips-2026
  - arxiv:2603.18856
  - paper-reproduction
---

# Motion-o vs. Open-o3 Video: 3-Arm Trajectory & Motion-Masking Audit (`gr.Workflow`)

A composable `gr.Workflow` for *Motion-o: Trajectory-Grounded Video Reasoning* ([arXiv:2603.18856](https://arxiv.org/abs/2603.18856)) built on our full **4,018-question MotionBench DEV reproduction** on Modal.

Instead of only reporting an accuracy score, this workflow runs **earlier work** (`marinero4972/Open-o3-Video`) side-by-side against **both released Motion-o checkpoints** (`open-o3-mcot-no-vg` and `open-o3-mcot`) on the exact same video input under **Real Video** and **Frozen-Keyframe Motion-Masked** counterfactuals, wires their traces into a **geometric bounding-box-to-`<motion/>` consistency verifier**, renders a visual **trajectory & compass diagnostic card**, and applies the official Table 2 falsification rule.

## Why I built this workflow (written by the participant)

I built this workflow to help us take a closer look at our own data. I think one of the most important things we can do as researchers is spend more time looking at what actually happens in our videos. This tool helps us focus on cases where there’s clear movement and see how each model interprets it. That makes it easier to spot mistakes we’d miss if we only looked at the final score.

## Pipeline Graph (7 Bound Operators)

| Stage | Node | What It Computes |
|---|---|---|
| Input | `ref_case` & `ref_mode` | Select any of 3 original CC0 synthetic motion probes (`cc0_east_ball`, `cc0_approaching_box`, `cc0_bounce_3x`) or 12 curated MotionBench DEV cases (`0`–`14`), and toggle `real` vs `motion_masked` (frozen keyframes). |
| 1 | `load_case` | Loads the question, ground truth, and recorded paired model runs from our Modal evaluation bundle. |
| 2a / 2b / 2c | `run_open_o3_baseline` · `run_mcot_no_vg` · `run_mcot_with_vg` | Parallel branches exposing each arm's predicted answer, counterfactual flip under motion-masking, `<obj><box><t>` tracks, and `<motion/>` tags. |
| 3 | `verify_trajectory_geometry` | Computes centroid displacement, unique vs. copied bounding boxes, `STAT` tag collapse rate, and geometric consistency between predicted boxes and `<motion dir speed scale/>`. |
| 4 | `render_trajectory_canvas` | Renders a side-by-side normalized `[0,1]` trajectory overlay, compass rose, and global Table 2 diagnostic image directly on the canvas. |
| 5 | `compare_and_apply_verdict` | Produces the per-case comparison table alongside the full `n = 4,018` MotionBench DEV reproduction scoreboard (`58.31%` vs `58.06%` vs `58.21%`, gap `-0.10 pts`, verdict **falsified**). |

## Related Artifacts

- **Primary Reproduction Space (code, Modal pipeline, logs, `results.json`):** [Neurips-2026-MLIntern-Repro/motion-o-2603-18856-repro](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/motion-o-2603-18856-repro)
- **Single-Screen Interactive Explainer:** [Neurips-2026-MLIntern-Repro/motion-o-2603-18856-explainer](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/motion-o-2603-18856-explainer)
- **Open Artifact Dataset (12,054 paired evaluations + 729-tensor weight diff):** [Neurips-2026-MLIntern-Repro/motion-o-motionbench-dev-traces](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/motion-o-motionbench-dev-traces)
