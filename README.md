# Motion-o (`arXiv:2603.18856`) — Full MotionBench DEV Reproduction on Modal

**Paper:** *Motion-o: Trajectory-Grounded Video Reasoning* ([arXiv:2603.18856v2](https://arxiv.org/abs/2603.18856)) — Bishoy Galoaa*, Shayda Moezzi*, Xiangyu Bai, Sarah Ostadabbas (ACLab, Northeastern University)  
**Central Claim (Table 2, p. 9; Appendix E, p. 17):** Adding MCoT training (SFT + GSPO with $r_{\text{traj}}$ and $r_{\text{ground}}$) to `marinero4972/Open-o3-Video` raises MotionBench (dev) accuracy from **45.0% → 63.0% (`+18.0 pts`)**, and to **60.0% (`+15.0 pts`)** without $r_{\text{ground}}$.  
**Verdict:** **`falsified`** *(evaluated identically across 100% of MotionBench DEV: `4,018/4,018` questions across `2,706` videos, `0` missing, `0` decode errors; confirmed across 4 independent protocols and explained mechanistically via a 729-tensor safetensors weight audit).*

---

## Main Takeaway (Written by the Participant)

I expected Motion-o to work better out of the box, and I was surprised by how much numerical precision could affect reproducibility. Our small GRPO test improved accuracy by 6.7 points on 60 held-out videos, which suggests there’s promise. But looking deeper, we found serious problems in the training data, especially with how motion labels are generated, so I’d first fix the labeling and augmentation pipeline and then retrain. I still find the core idea compelling and would love to see MCoT become a standard for video reasoning.

---

## Primary Results: Paper vs. Measured (`n = 4,018` MotionBench DEV, 0 Missing)

| Model Arm | Pinned Checkpoint | Paper Table 2 | Measured (`n = 4,018`) | 95% Wilson CI | Δ vs. Baseline | Exact Match vs. Baseline |
|---|---|---:|---:|---|---:|---:|
| **Baseline:** Open-o3 Video | `marinero4972/Open-o3-Video@71ca6428` | `45.0%` | **`58.31%`** (`2,343/4,018`) | `[56.78%, 59.83%]` | — | — |
| **Ablation:** Open-o3 + MCoT (no $r_{\text{ground}}$) | `bishoygaloaa/motion-o@a6812775` (`open-o3-mcot-no-vg/`) | `60.0%` (`+15.0`) | **`58.06%`** (`2,333/4,018`) | `[56.53%, 59.58%]` | **`-0.25 pts`** (`p = 0.437`) | `95.64%` (`3,843/4,018`) |
| **Full:** Open-o3 + MCoT (+$r_{\text{ground}}$) | `bishoygaloaa/motion-o@a6812775` (`open-o3-mcot/`) | `63.0%` (`+18.0`) | **`58.21%`** (`2,339/4,018`) | `[56.68%, 59.73%]` | **`-0.10 pts`** (`p = 0.793`) | `95.79%` (`3,849/4,018`) |

- **Exact `+vg` vs `no-vg` comparison:** `98.90%` identical predictions (`3,974/4,018`), `+0.15 pts` (`+6` net questions, two-sided exact McNemar `p = 0.405`), vs. the paper's claimed `+3.0 pts` (`60.0% → 63.0%`).
- **Task Falsification Criterion (`gap < +5.0 pts`):** Triggered cleanly (`-0.10 pts` measured vs `+18.0 pts` claimed). Standalone proof script: [`scripts/falsify_claim.py`](scripts/falsify_claim.py).

### Per-Category MotionBench DEV Breakdown (`n = 4,018`)

| MotionBench Category | `N` | Open-o3 Video | +MCoT (`no-vg`) | +MCoT (`+vg`) | Δ (`+vg − base`) |
|---|---:|---:|---:|---:|---:|
| Action Order | 519 | `43.55%` | `42.39%` | `43.55%` | `+0.00` |
| Camera Motion | 385 | `58.96%` | `57.66%` | `57.66%` | `-1.30` |
| Location-related Motion | 546 | `60.26%` | `60.44%` | `60.62%` | `+0.37` |
| Motion Recognition | 1,478 | `62.79%` | `62.99%` | `62.79%` | `+0.00` |
| Motion-related Objects | 690 | `74.06%` | `74.35%` | `74.20%` | `+0.14` |
| Repetition Count | 400 | `30.50%` | `29.25%` | `30.00%` | `-0.50` |
| **Overall (Micro)** | **4,018** | **`58.31%`** | **`58.06%`** | **`58.21%`** | **`-0.10`** |

---

## Confounder Elimination & Root-Cause Forensics

To rule out *every* evaluation, frame-budget, prompting, or inference-engine artifact, we ran four additional controlled audits:

| Diagnostic Audit | Sample `N` | Open-o3 Video | +MCoT (`no-vg`) | +MCoT (`+vg`) | Gap (`+vg − base`) | Key Finding |
|---|---:|---:|---:|---:|---:|---|
| **Full Mode A (`N=16`, exact `eval_motionbench.py`)** | `4,018` | `58.31%` | `58.06%` | `58.21%` | **`-0.10 pts`** | Baseline outperforms both MCoT checkpoints (`p=0.793`). |
| **Mode A (`N=64`, Appendix F.1 frame budget)** | `120` | `52.50%` | `53.33%` | `53.33%` | **`+0.83 pts`** | Increasing from 16 to 64 frames does not unlock the gap. |
| **Mode B (Appendix F.3 MCoT `<think><motion/>`)** | `120` | `50.00%` (`0` tags) | `50.83%` (`171` tags) | `50.00%` (`164` tags) | **`+0.00 pts`** | **90.2%** (`148/164`) of `+vg` tags collapse to `STAT/stationary/stable`. |
| **Mode B Motion-Masked (2 frozen keyframes)** | `120` | `50.83%` | `55.00%` | `54.17%` | **`+3.34 pts`** | Destroying motion **raises** `+vg` accuracy (`50.0→54.2%`); `73.3%` answers unchanged. |
| **Native `transformers==5.1.0` (zero vLLM)** | `30` | `43.33%` | `43.33%` | `43.33%` | **`+0.00 pts`** | **30/30 (100%) identical predictions** across all 3 arms with `mrope_section=[16,24,24]`. |
| **Clean-Room Re-Run (`./run.sh --verify-clean`)** | `60` | `46.67%` | `46.67%` | `46.67%` | **`+0.00 pts`** | `59/60` (`98.3%`) exact prediction reproducibility vs. full run. |

### Exact Mechanistic Diagnosis (729-Tensor Safetensors Weight Audit)

1. **Baseline Under-Reporting / Harness Mismatch:** Under the authors' own `scripts/eval_motionbench.py` (`ostadabbas/Motion-o@07cac8c5`), `marinero4972/Open-o3-Video` already scores **`58.31%`**, not `45.0%`—eliminating almost the entire reported `+18.0` pt margin immediately.
2. **GRPO Weight Stagnation at the BF16 Noise Floor:** Auditing all `729` tensors reveals that `617` tensors (vision encoder, MLP, embeddings, `lm_head`) are bit-identical across all three checkpoints, and only the `112` LoRA attention projections (`q/k/v/o_proj` × 28 layers) changed:
   - `Open-o3 Video` → `+MCoT (no-vg)`: `global_L2 = 3.7580`, `rel_L2 = 1.75e-3`, `max_abs = 0.004272`
   - `Open-o3 Video` → `+MCoT (+vg)`: `global_L2 = 3.7580`, `rel_L2 = 1.75e-3`, `max_abs = 0.004272`
   - **`+MCoT (no-vg)` → `+MCoT (+vg)`:** `global_L2 = 0.0586` (64× smaller), **`rel_L2 = 2.72e-5`**, **`max_abs = 0.000061` (~1–2 BF16 ULPs)**!
   - Inspecting the authors' launch scripts (`scripts/grpo_open_o3_v2_lr.sh` and `v3_07_lr.sh`) reveals the exact cause: LoRA `r=16` trained with `--learning_rate 5e-7`, `--beta 0.04`, `--bf16 true` for `600`–`1,000` steps from the same SFT checkpoint (`open-o3_motion_sft_4666166/merged`). The GRPO stage barely moved the weights past BF16 rounding precision, explaining why `+vg` and `no-vg` agree on `98.90%` of MotionBench DEV questions.
3. **`STAT` Tag Collapse & Direct Visual Verification:** While SFT taught the `<obj><box><t>` + `<motion/>` output grammar (absent in `Open-o3 Video`), `90.2%` of `+vg`'s emitted `<motion/>` tags collapse to `dir="STAT" speed="stationary" scale="stable"` on motion-centric videos, often repeating identical static bounding boxes across timestamps (`69.86%` of multi-box traces). Direct frame-by-frame visual inspection of MotionBench DEV clip `c04bf37e-64fe-47b2-a227-c212461fd53f_0_15.mp4` (`uid=KeHqCqrqQCiLxnlk`, `Action Order`) confirms that player `#25` leaps ~135 px upward and ~45 px leftward across `1.9s → 2.8s → 3.8s` against a nearly fixed camera (foreground pylon shifts ~12 px), yet `open-o3-mcot` emits `<motion obj="player in black" dir="STAT" speed="stationary" scale="stable"/>` twice while still answering `B` correctly—demonstrating decoupled, cosmetic motion tags.
4. **Root Cause Inside the Training Data & Label-Generation Pipeline (`ostadabbas/Motion-o` + `STGR`):** Auditing the authors' discrete-motion augmentation code (`scripts/augment_discrete_motion.py`) and underlying `STGR-SFT` / `STGR-RL` + public `bishoygaloaa/Motion-o-MCoT-PLM-motion-keyframes` datasets reveals three structural data bugs behind the `STAT` collapse:
   - **61.36% `STAT` skew in full `STGR-SFT` (`6,646 / 10,831` tags):** `tag_single_frame=True` unconditionally assigns `dir="STAT" speed="stationary" scale="stable"` to every single-frame object (`38.12%` of all tags), and `norm_speed < 0.02` body-diagonals/sec overwrites moving objects in long clips to `dir="STAT"` (`+23.2%`), leaving all non-PLM SFT sources at **77.3%–89.6% `STAT`** (`STR_qvhighlight` 89.6%, `STR_queryd` 89.1%, `STR_activitynet` 83.7%, `STR_coin` 83.5%, `STR_didemo` 77.3%; only the `STR_plm_rdcap` subset uploaded to HF has `3.1% STAT`).
   - **100.00% `STAT` bug in `STGR-RL` (`16,175 / 16,175` objects):** `STGR-RL.json` lists only 1 timestamp in `key_frames` even when `key_items` has multiple keys; `group_boxes_by_object` drops unindexed frames, collapsing **100%** of `STGR-RL` `gt_motion` targets to `STAT` (also noted in the authors' `docs/MOTION_REWARD_FIX.md` L4: *"STGR-RL dataset has 0% multi-frame GT"*), while `direction_score` awards `+1.0` for `STAT` vs. `STAT`.
   - **58.2% `<box>` vs. `<motion/>` desync in the public densified SFT set (`Motion-o-MCoT-PLM-motion-keyframes`):** In the `1,874` examples with 1 fps `sav_masklet_manual` dense box injection, `<motion/>` tags match original boxes `1,874/1,874` (`100%`) but match the actual `<box>` sequence shown in `reasoning_process` only `783/1,874` (`41.78%`)—actively training the model to decouple `<motion/>` tags from preceding `<box>` coordinates (visual checks of `plm_015078` and `plm_000476` also show camera ego-motion and identity-jump boxes).

> **Scope & Epistemic Precision:** Our **`falsified`** verdict applies strictly to the **publicly released artifacts** (`bishoygaloaa/motion-o@a6812775` and `ostadabbas/Motion-o@07cac8c5`) under the Table 2 evaluation setup—not to the scientific merit of trajectory-grounded reasoning or counterfactual motion masking ($r_{\text{ground}}$). Two benign explanations are consistent with our weight forensics: (a) BF16 GRPO with `lr=5e-7` stagnated near rounding precision during training, or (b) the uploaded HF folders may reflect an early checkpoint close to SFT. We gladly welcome re-evaluating any updated checkpoint from the authors.

---

## Constructive Diagnostic Extension: Testing Our Engineering Patch on Modal (Strictly Separated from Table 2)

To turn our forensic diagnosis into actionable engineering evidence for the authors and community, we built a reusable post-GRPO health checker ([`scripts/check_grpo_health.py`](scripts/check_grpo_health.py)) and ran a **strictly leakage-free controlled GRPO A/B ablation** ([`modal_app/grpo_patch_ablation.py`](modal_app/grpo_patch_ablation.py)) on Modal `1× H200` starting from `open-o3-mcot-no-vg` (`42` disjoint training videos, `60` completely unseen held-out MotionBench DEV videos, `0` video overlap, `N=8` frames, `G=4` rollouts/step):

| Condition (`n = 60` unseen held-out videos, Mode B MCoT) | Effective GRPO Steps | Post-BF16 Merged `L2` | Post-BF16 `max \|Δw\|` | Held-Out Acc | Masked Dir-Flip (`n=24`) | Held-Out `STAT` Rate |
|---|---:|---:|---:|---:|---:|---:|
| **Pre-GRPO (`open-o3-mcot-no-vg`)** | — | `0.000000` | `0.000000` | `41.67%` (`25/60`) | `29.17%` | `100.0%` (`49/49`) |
| **Arm A — Author-Recipe Control** (`pure BF16`, `lr=5e-7`, `β=0.04`) | `27 / 42` | `0.000768` | `0.0000038` (`0.06` ULP) | `40.00%` (`24/60`) | `29.17%` | `100.0%` (`52/52`) |
| **Arm B — Constructive Patch** (`FP32 master`, `lr=2e-5`, `β=0.01`, anti-`STAT`/geom) | **`41 / 42`** | **`0.241121` (314×)** | **`0.0001221` (32×)** | **`48.33%` (`29/60`, +6.67 pts)** | **`41.67%` (+12.5 pts)** | `100.0%` (`47/47`) |

**Three constructive takeaways validated by this controlled experiment:**
1. **Causal confirmation of BF16 stagnation:** Replicating the authors' `lr=5e-7` pure-BF16 recipe freezes LoRA updates at `0.06` BF16 ULPs (`L2 = 0.000768`). Switching to **FP32 LoRA master weights + `lr=2e-5` + `β=0.01` + dense geometric reward** increases merged weight movement by **314×** (already **4.1× larger** in 42 steps than the authors' entire 600–1,000 step GRPO run!) and raises effective non-zero-advantage steps from `64.3%` to `97.6%`.
2. **Promising held-out signal (`+6.67 pts` vs Pre / `+8.33 pts` vs Control):** Even in a 42-step micro-run (`n=60`, diagnostic scale), unlocking GRPO improved unseen accuracy from `41.67% → 48.33%` and increased counterfactual motion-masking sensitivity (`29.17% → 41.67%`).
3. **Why on-policy GRPO alone cannot fix `STAT` collapse:** Because the SFT starting checkpoint already places near-100% probability mass on `dir="STAT"` (`49/49` at `N=8` frames), on-policy rollouts rarely sample non-`STAT` directions by step 20. **Prescription:** Fix `STAT` class balance **in SFT first** (plus penalize copied bounding boxes), then run FP32-master GRPO with `lr=5e-6–2e-5` and verify every run with [`scripts/check_grpo_health.py`](scripts/check_grpo_health.py).

---

## One-Command Reproduction on Modal

Every download, evaluation, clean-room audit, and weight diff runs end-to-end on Modal via a single canonical entrypoint [`run.sh`](run.sh) (pinned environment in [`Dockerfile`](Dockerfile) and [`requirements.txt`](requirements.txt)):

```bash
# 1. Full end-to-end reproduction (downloads 2,706 DEV videos via bulk Xet CAS + 3 pinned checkpoints to Modal Volume,
#    runs 4,018 x 3 = 12,054 evaluations across 6 parallel H100/H200 GPUs, writes results.json)
./run.sh --full

# 2. Verify falsification report deterministically from results.json + weight audit + native tf5.1 audit
python3 scripts/falsify_claim.py --results results.json --weight-audit outputs/forensic_weight_audit.json

# 3. Quick 60-sample clean-room audit (~2.5 min on Modal)
./run.sh --verify-clean
```

- **Exact Hardware & Runtime:** Modal 6× H100/H200 (`80–141 GB`), **20.6 min** wall-clock for all 12,054 evaluations (zero local GPU or disk bloat; total compute spend ~`$14 USD`).
- **Complete Logs:** All raw logs—including early failed attempts (HF anonymous `429` HEAD rate limit solved via bulk Xet CAS; legacy `Qwen2_5_VLImageProcessor` alias in `Open-o3-Video` resolved via a non-mutating `/tmp` symlink shim; vLLM `0.35.0` `video_metadata` update)—are preserved in [`logs/`](logs/).
- **Narrated Walkthrough Video:** A 105-second 1080p narrated walkthrough with live captures of all three Spaces and `scripts/falsify_claim.py` is bundled in [`demo_walkthrough.mp4`](demo_walkthrough.mp4) and embedded in [`index.html`](index.html).

---
---

## Live Interactive Spaces & Open Datasets (Hugging Face)

- **🔬 Main Reproduction Space (Modal + 105s walkthrough + falsification proof):** [Neurips-2026-MLIntern-Repro/motion-o-2603-18856-repro](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/motion-o-2603-18856-repro)
- **📊 Interactive Paper Explainer v2 (real CC0/CC-BY/CC-BY-SA scenes, synchronized Real vs. Motion-Masked playback, 64s narrated video overview, and 4,018 audit):** [Neurips-2026-MLIntern-Repro/motion-o-2603-18856-explainer](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/motion-o-2603-18856-explainer)
- **🧭 3-Arm Trajectory & Grounding Workflow (`Gradio 6 gr.Workflow`):** [Neurips-2026-MLIntern-Repro/motion-o-2603-18856-workflow](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/motion-o-2603-18856-workflow)
- **📦 Open Artifact Dataset (12,054 paired DEV evals + 729-tensor audit + GRPO A/B ablation + natural-clip RT-DETR tracks; 0 MotionBench videos redistributed):** [Neurips-2026-MLIntern-Repro/motion-o-motionbench-dev-traces](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/motion-o-motionbench-dev-traces)
- **🤖 Raw Scrubbed Agent Trace (`format:agent-traces`):** [Neurips-2026-MLIntern-Repro/motion-o-2603-18856-agent-trace](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/motion-o-2603-18856-agent-trace)

## Repository Layout

| Path | Contents |
|---|---|
| `run.sh`, `Dockerfile`, `requirements.txt` | Single-command Modal entrypoint and exact 209-package environment freeze |
| `modal_app/` | Modal GPU runners (`prepare_data.py`, `eval_motionbench_modal.py`, `forensic_weight_audit.py`, `grpo_patch_ablation.py`, `eval_natural_explainer_clips.py`, `eval_cc0_clips.py`, `verify_native_tf51.py`, `serve_workflow.py`) |
| `scripts/` | Deterministic verifier (`falsify_claim.py`), reusable post-GRPO checker (`check_grpo_health.py`), Explainer/Workflow builders (`build_explainer_v2_data.py`, `build_space_data.py`), CC0 generator, and trace scrubber |
| `src/` | Statistical analysis (`analyze_results.py`, Wilson 95% CIs + exact two-sided McNemar tests) |
| `spaces/` | Source code and data bundles for all three Hugging Face Spaces (`repro/`, `explainer/`, `workflow/`; `.mp4` videos are hosted directly on HF Spaces to keep GitHub lightweight) |
| `outputs/`, `results.json`, `logs/` | Machine-readable evaluation summaries, 729-tensor diff, GRPO A/B ablation metrics, RT-DETR reference tracks, and 22 scrubbed run logs |
| `reference/ostadabbas-motion-o/` | Pinned author reference evaluation files (`ostadabbas/Motion-o@07cac8c5`) |
| `assets/` | Natural-clip Wikimedia Commons license manifest, workflow preview card, and 64s X.com explainer script & QA contact sheet |

## License & Attribution

- **Code & Documentation:** MIT License ([`LICENSE`](LICENSE)).
- **Third-Party Media & Datasets:** Zero raw MotionBench videos are redistributed. The three natural-scene video clips hosted on the Hugging Face Explainer Space remain under their respective Creative Commons licenses (`CC BY 3.0` © 2009 Tomasz Sienicki/tsca; `CC BY-SA 4.0` Nesnad; `CC0 1.0` Voltmetro — full attributions in `assets/natural_clips/manifest.json` and `spaces/explainer/README.md`).
