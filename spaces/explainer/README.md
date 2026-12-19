---
title: "Motion-o Explainer: Trajectories & Weight Forensics"
emoji: 📊
colorFrom: blue
colorTo: red
sdk: static
pinned: false
license: mit
short_description: "Interactive explainer of Motion-o MCoT and 4,018 audit"
tags:
  - neurips-2026
  - arxiv:2603.18856
  - explainer
  - paper-reproduction
---

# Interactive Explainer: Motion-o (`arXiv:2603.18856`) — Trajectory Chains, Motion-Masking ($r_{\text{ground}}$), and Why the Released Weights Collapsed

A single-screen, zero-dependency static HTML/Canvas explainer (adaptive to light & dark mode) built on our full **4,018-question MotionBench DEV reproduction** on Modal.

## Why I chose this concept (written by the participant)

The hardest part of explaining this paper is that the idea is so visual. It’s hard to get it across in writing or on a poster. That’s why I chose to explain it with a video. Seeing concrete examples makes it much easier to understand what Motion-o is trying to do.

## What You Can Explore on One Screen

- **▶ 64s Narrated Overview (`explainer_overview.mp4`):** Click **`▶ 64s Video`** in the top bar for a 64-second narrated 1080p visual summary covering MCoT tokens, `r_ground` motion-masking, our 6× GPU Modal evaluation pipeline, and our H200 GRPO A/B study.

1. **Tab 1 — Learn the Paper (Pedagogical 4-Step Walkthrough on Real Natural Videos):**
   - **Step 1 (Where vs. How):** Watch real natural scenes (**Highway Bus** CC BY 3.0, **Tokyo Park Walkers** CC BY-SA 4.0, **FIFA Beach Soccer** CC0 1.0) with manually QA'd `RT-DETR-L + ByteTrack` reference tracks (clearly labeled as *Verified Reference Tracks*, distinct from benchmark ground truth) showing why snapshot grounding leaves motion implicit.
   - **Step 2 (Building MCoT Tokens):** Toggle boxes, centroid trails, and compass vectors interactively; hover `<obj>`, `<box>`, `<t>`, and `<motion/>` tokens to spotlight their visual geometry on the video, and click timestamp tokens to jump directly to that frame.
   - **Step 3 (Motion Grounding Reward $r_{\text{ground}}$):** Play **Original** and **Motion-Masked (Frozen Keyframes)** videos side-by-side in lockstep alongside an interactive pedagogical formula simulator for Paper Eq. (7) and `motion_reward_v3.py` (`W_D=0.5, W_S=0.3, W_C=0.2`).
   - **Step 4 (SFT → GSPO Pipeline):** Visual summary of Stage 1 SFT, Stage 2 GSPO (`Eq. 3–6`), and why the paper compares `no-vg` against `+vg`.
2. **Tab 2 — Inspect the Evidence (Real 3-Checkpoint Outputs):**
   - Inspect real Modal inference from `Open-o3 Video`, `+MCoT (no-vg)`, and `+MCoT (+vg)` on the exact same real-world clips (synchronized Real vs. Motion-Masked), plus our 3 CC0 synthetic probes and 3 MotionBench DEV cases as secondary comparisons.
   - Visually separates 🟢 Verified Reference Track, 🔵 Model Predicted Box, and 🟡 Per-Object Centroid Trail with plain-English explanations of what each model got right or wrong.
3. **Tab 3 — Full 4,018 Benchmark & Weight Forensics:**
   - Interactive 6-category MotionBench DEV breakdown (`58.31%` vs `58.06%` vs `58.21%`, gap `-0.10 pts`), 729-tensor safetensors weight diff (`max |Δw| = 6.1e-5`), training-data pipeline audit (`61.4% STAT` in `STGR-SFT`, `100% STAT` in `STGR-RL`, `58.2%` dense-box desync), 4-protocol confounder elimination, and our constructive 42-step H200 GRPO A/B patch (`41.7% pre-GRPO → 48.3%`, `+6.7 pts vs pre / +8.3 pts vs 40.0% control`).

## Natural Video Licenses & Attribution

> **License Scope:** The **MIT license** in the repository metadata applies to our original code, layout, and written documentation. Bundled third-party natural video excerpts and their frozen-keyframe Motion-Masked adaptations remain under their respective Creative Commons licenses below.

- `real_bus_highway.mp4` & `real_bus_highway_masked.mp4`: Wikimedia Commons — [*File:Changing lanes in Gothenburg ubt.ogv*](https://commons.wikimedia.org/wiki/File:Changing_lanes_in_Gothenburg_ubt.ogv) by **© 2009 Tomasz Sienicki (`tsca`)**, licensed under [**CC BY 3.0**](https://creativecommons.org/licenses/by/3.0/) (trimmed 17.0–20.2s excerpt and frozen-keyframe Motion-Masked adaptation under CC BY 3.0).
- `real_park_walk.mp4` & `real_park_walk_masked.mp4`: Wikimedia Commons — [*File:Pro dog walker - Tokyo - 2024 Nov 1.webm*](https://commons.wikimedia.org/wiki/File:Pro_dog_walker_-_Tokyo_-_2024_Nov_1.webm) by **Nesnad**, licensed under [**CC BY-SA 4.0**](https://creativecommons.org/licenses/by-sa/4.0/) (trimmed 1.0–5.0s excerpt and frozen-keyframe Motion-Masked adaptation shared under CC BY-SA 4.0).
- `real_beach_soccer.mp4` & `real_beach_soccer_masked.mp4`: Wikimedia Commons — [*FIFA Beach Soccer World Cup 2021 Match 31*](https://commons.wikimedia.org/wiki/File:2021-08-29_-_FIFA_Beach_Soccer_World_Cup_-_Match_31_-_Switzerland_v_Senegal_-_No%C3%ABl_Ott_scores_a_penalty_kick.webm) by **Voltmetro**, dedicated under [**CC0 1.0 Public Domain**](https://creativecommons.org/publicdomain/zero/1.0/) (trimmed 1.2–4.2s excerpt and frozen-keyframe adaptation).
- Synthetic probes (`cc0_*.mp4`, `cc0_*_masked.mp4`): original **CC0 1.0** clips generated by `scripts/generate_cc0_motion_clips.py`. Zero raw MotionBench `.mp4` files are redistributed.

## Related Artifacts

- **Primary Reproduction Space (`Best reproduction on Modal` + `Best falsification`):** [Neurips-2026-MLIntern-Repro/motion-o-2603-18856-repro](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/motion-o-2603-18856-repro)
- **3-Arm Trajectory & Grounding Workflow (`gr.Workflow`):** [Neurips-2026-MLIntern-Repro/motion-o-2603-18856-workflow](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/motion-o-2603-18856-workflow)
- **Open Artifact Dataset:** [Neurips-2026-MLIntern-Repro/motion-o-motionbench-dev-traces](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/motion-o-motionbench-dev-traces)
