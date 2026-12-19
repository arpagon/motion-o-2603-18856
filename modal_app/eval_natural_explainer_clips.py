#!/usr/bin/env python3
"""Track objects (RT-DETR + ByteTrack) and run all 3 Motion-o checkpoints (Real + Masked) on natural CC0/CC-BY clips.

Runs strictly on personal Modal profile `arpagon` (covered by free monthly credits):
  MODAL_PROFILE=arpagon modal run modal_app/eval_natural_explainer_clips.py
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path

import modal

APP_NAME = "motion-o-natural-explainer-eval"
VOLUME_NAME = "motion-o-grpo-diag-vol"

BASELINE_REPO = "marinero4972/Open-o3-Video"
BASELINE_REV = "71ca64289ee1b4ee4cfbe76ea9140af1a5f5bdac"
MCOT_REPO = "bishoygaloaa/motion-o"
MCOT_REV = "a68127758811e1f572c15cab9c611e90accd5a05"

prep_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub==0.34.4", "hf_transfer==0.1.9")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
)

det_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install("ultralytics==8.3.99", "lap>=0.5.12", "opencv-python-headless>=4.10.0")
)

# Reuse the exact cached transformers==5.1.0 image on arpagon!
eval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "transformers==5.1.0",
        "accelerate==1.4.0",
        "peft==0.14.0",
        "qwen-vl-utils==0.0.14",
        "av==14.2.0",
        "pillow>=10.4.0",
    )
    .env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

MCOT_SYSTEM_PROMPT = (
    "A conversation between user and assistant. The user provides a video and asks a question, "
    "and the Assistant solves it. The assistant MUST first think about the reasoning process in the mind "
    "and then provide the user with the answer. The reasoning process and answer are enclosed within "
    "<think> </think> and <answer> </answer> tags, respectively. All reasoning must be grounded in visual "
    "evidence from the video. When you mention any related object, person, or specific visual element "
    "in the reasoning process, you must strictly follow the following format: "
    "`<obj>object_name</obj><box>bounding_box</box>at<t>time_in_seconds</t>s`. "
    "After the last observation of each object, you MUST describe its motion trajectory using a self-closing "
    "motion tag with discrete attributes: "
    '`<motion obj="object_name" dir="DIRECTION" speed="SPEED" scale="SCALE"/>` '
    "where DIRECTION is one of {N, NE, E, SE, S, SW, W, NW, STAT}, "
    "SPEED is one of {stationary, slow, moderate, fast}, "
    "and SCALE is one of {approaching, stable, receding}. "
    "The answer part only requires a text response; tags like <obj>, <box>, <t> are not needed."
)


def _compat_dir(model_path: str) -> str:
    preproc = Path(model_path) / "preprocessor_config.json"
    if not preproc.is_file():
        return model_path
    cfg = json.loads(preproc.read_text(encoding="utf-8"))
    if cfg.get("image_processor_type") != "Qwen2_5_VLImageProcessor":
        return model_path
    cdir = Path("/tmp/compat_nat") / Path(model_path).name
    cdir.mkdir(parents=True, exist_ok=True)
    for item in Path(model_path).iterdir():
        if item.name == "preprocessor_config.json":
            continue
        dst = cdir / item.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(item)
    cfg["image_processor_type"] = "Qwen2VLImageProcessor"
    (cdir / "preprocessor_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return str(cdir)


@app.function(image=prep_image, volumes={"/vol": vol}, cpu=6, memory=16384, timeout=1800)
def ensure_all_three_checkpoints() -> dict:
    from huggingface_hub import snapshot_download

    vol.reload()
    t0 = time.time()
    base_dir = Path("/vol/models/open-o3-video")
    if not (base_dir / "config.json").is_file():
        print("[prep] Downloading marinero4972/Open-o3-Video...", flush=True)
        snapshot_download(repo_id=BASELINE_REPO, revision=BASELINE_REV, local_dir=str(base_dir))
        vol.commit()

    mcot_root = Path("/vol/models/motion-o-no-vg")
    if not (mcot_root / "open-o3-mcot" / "config.json").is_file():
        print("[prep] Downloading bishoygaloaa/motion-o (open-o3-mcot/)...", flush=True)
        snapshot_download(
            repo_id=MCOT_REPO,
            revision=MCOT_REV,
            allow_patterns=["open-o3-mcot/*"],
            local_dir=str(mcot_root),
        )
        vol.commit()

    res = {
        "open_o3_video": (base_dir / "config.json").is_file(),
        "open_o3_mcot_no_vg": (mcot_root / "open-o3-mcot-no-vg" / "config.json").is_file(),
        "open_o3_mcot": (mcot_root / "open-o3-mcot" / "config.json").is_file(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print("[prep] Ready:", res, flush=True)
    return res


@app.function(image=det_image, gpu="T4", cpu=4, memory=16384, timeout=600)
def track_natural_clips_rtdetr(clips_payload: list[dict]) -> dict:
    """Run RT-DETR-L + ByteTrack across all frames of each natural clip to produce candidate reference tracks."""
    import cv2
    from ultralytics import RTDETR

    model = RTDETR("rtdetr-l.pt")
    all_tracks = {}
    with tempfile.TemporaryDirectory() as td:
        for clip in clips_payload:
            vp = os.path.join(td, clip["video_file"])
            Path(vp).write_bytes(base64.b64decode(clip["video_b64"]))
            cap = cv2.VideoCapture(vp)
            fps = cap.get(cv2.CAP_PROP_FPS) or 16.0
            W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frames = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(fr)
            cap.release()

            # Reset tracker per clip by running track() stream on the file
            results = model.track(source=vp, tracker="bytetrack.yaml", conf=0.35, verbose=False, stream=True)
            tracks_by_id: dict[str, list[dict]] = {}
            for fidx, r in enumerate(results):
                t_sec = round(fidx / fps, 3)
                boxes = r.boxes
                if boxes is None or len(boxes) == 0:
                    continue
                xyxy = boxes.xyxy.cpu().tolist()
                cls_ids = boxes.cls.cpu().tolist()
                confs = boxes.conf.cpu().tolist()
                tids = boxes.id.cpu().tolist() if boxes.id is not None else list(range(len(xyxy)))
                for bx, ci, cf, tid in zip(xyxy, cls_ids, confs, tids):
                    cname = model.names[int(ci)]
                    key = f"{cname}#{int(tid)}"
                    tracks_by_id.setdefault(key, []).append(
                        {
                            "frame": fidx,
                            "t": t_sec,
                            "cls": cname,
                            "track_id": int(tid),
                            "conf": round(float(cf), 3),
                            "box_px": [round(v, 1) for v in bx],
                            "box_norm": [
                                round(bx[0] / W, 4),
                                round(bx[1] / H, 4),
                                round(bx[2] / W, 4),
                                round(bx[3] / H, 4),
                            ],
                        }
                    )

            # Keep top tracks sorted by frame span & area
            ranked = sorted(
                tracks_by_id.items(),
                key=lambda kv: (len(kv[1]), sum((p["box_norm"][2] - p["box_norm"][0]) * (p["box_norm"][3] - p["box_norm"][1]) for p in kv[1])),
                reverse=True,
            )[:8]
            all_tracks[clip["case_id"]] = {
                "width": W,
                "height": H,
                "fps": round(fps, 2),
                "n_frames": len(frames),
                "duration": round(len(frames) / fps, 3),
                "detector": "RT-DETR-L + ByteTrack (ultralytics==8.3.99)",
                "tracks": {k: v for k, v in ranked},
            }
            print(f"[rtdetr] {clip['case_id']}: {len(frames)} frames, top tracks={[(k, len(v)) for k, v in ranked[:5]]}", flush=True)
    return all_tracks


@app.function(image=eval_image, volumes={"/vol": vol}, gpu="H100", cpu=4, memory=32768, timeout=900)
def eval_arm_natural(arm_key: str, model_path: str, clips_payload: list[dict]) -> list[dict]:
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    vol.reload()
    t0 = time.time()
    lp = _compat_dir(model_path)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        lp, torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    processor = AutoProcessor.from_pretrained(lp)
    print(f"[eval:{arm_key}] Loaded in {time.time()-t0:.1f}s", flush=True)

    out_rows = []
    with tempfile.TemporaryDirectory() as td:
        for clip in clips_payload:
            for mode_name, b64_key in (("real", "video_b64"), ("motion_masked", "masked_b64")):
                vp = os.path.join(td, f"{clip['case_id']}_{mode_name}.mp4")
                Path(vp).write_bytes(base64.b64decode(clip[b64_key]))
                q_text = (
                    clip["question"].strip()
                    + "\nReason over object trajectories using <obj>, <box>, <t>, and <motion/> tags inside <think>, "
                    "then provide ONLY the final option letter inside <answer>."
                )
                messages = [
                    {"role": "system", "content": [{"type": "text", "text": MCOT_SYSTEM_PROMPT}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "video", "video": vp, "max_pixels": 602112, "nframes": 16},
                            {"type": "text", "text": q_text},
                        ],
                    },
                ]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
                vkw = {}
                if video_kwargs and "fps" in video_kwargs:
                    fv = video_kwargs["fps"]
                    vkw["fps"] = float(fv[0]) if isinstance(fv, (list, tuple)) else float(fv)
                inputs = processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                    **vkw,
                ).to("cuda")
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_ids = model.generate(**inputs, max_new_tokens=360, do_sample=False, repetition_penalty=1.05)
                gen = out_ids[:, inputs["input_ids"].shape[1] :]
                raw = processor.batch_decode(gen, skip_special_tokens=True)[0]
                m_ans = re.search(r"<answer>\s*([A-D])", raw, re.I)
                pred = m_ans.group(1).upper() if m_ans else ""
                out_rows.append(
                    {
                        "arm_key": arm_key,
                        "case_id": clip["case_id"],
                        "mode": mode_name,
                        "gt_answer": clip["gt_answer"],
                        "pred": pred,
                        "correct": int(pred == clip["gt_answer"]),
                        "raw_output": raw,
                    }
                )
                print(f"  [{arm_key}] {clip['case_id']} ({mode_name}): pred={pred} (gt={clip['gt_answer']}) | {raw[:140]!r}", flush=True)
    return out_rows


@app.local_entrypoint()
def main():
    exp = Path(__file__).resolve().parent.parent
    manifest = json.loads((exp / "assets" / "natural_clips" / "manifest.json").read_text(encoding="utf-8"))
    payload = []
    for c in manifest["clips"]:
        payload.append(
            {
                **c,
                "video_b64": base64.b64encode((exp / "spaces" / "explainer" / c["video_file"]).read_bytes()).decode("ascii"),
                "masked_b64": base64.b64encode((exp / "spaces" / "explainer" / c["masked_video_file"]).read_bytes()).decode("ascii"),
            }
        )

    # Run RT-DETR tracking and checkpoint preparation in parallel!
    f_prep = ensure_all_three_checkpoints.spawn()
    f_det = track_natural_clips_rtdetr.spawn(payload)
    tracks = f_det.get()
    (exp / "outputs" / "natural_clips_rtdetr_tracks.json").write_text(json.dumps(tracks, indent=2), encoding="utf-8")
    f_prep.get()

    # Now evaluate all 3 checkpoints in parallel (3x H100, ~1 min wall-clock!)
    arms = [
        ("open_o3_video", "/vol/models/open-o3-video"),
        ("open_o3_mcot_no_vg", "/vol/models/motion-o-no-vg/open-o3-mcot-no-vg"),
        ("open_o3_mcot", "/vol/models/motion-o-no-vg/open-o3-mcot"),
    ]
    futs = [eval_arm_natural.spawn(k, p, payload) for k, p in arms]
    all_evals = []
    for fut in futs:
        all_evals.extend(fut.get())

    out_eval = exp / "outputs" / "natural_clips_eval.json"
    out_eval.write_text(json.dumps({"clips": manifest["clips"], "evaluations": all_evals}, indent=2), encoding="utf-8")
    print(f"[local] Saved tracks + {len(all_evals)} real 3-checkpoint evals -> {out_eval}")
