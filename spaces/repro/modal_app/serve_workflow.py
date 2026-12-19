#!/usr/bin/env python3
"""Scale-to-zero Modal GPU inference service for the Motion-o gr.Workflow and Live HUD Spaces.

Serves on-demand trajectory-grounded MCoT inference (original video + frozen-keyframe motion-masked
counterfactual) on 1x H100 (`min_containers=0`, `scaledown_window=120` -> $0 idle cost).

Deploy (only when explicitly authorized):
  modal deploy modal_app/serve_workflow.py
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
import time
from pathlib import Path

import modal

APP_NAME = "motion-o-2603-18856-serve"
VOLUME_NAME = "motion-o-repro-vol"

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

serve_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "transformers==5.1.0",
        "accelerate==1.4.0",
        "qwen-vl-utils==0.0.14",
        "av==14.2.0",
        "pillow>=10.4.0",
        "fastapi[standard]==0.115.12",
    )
    .env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)


def _compat_dir(model_path: str) -> str:
    preproc = Path(model_path) / "preprocessor_config.json"
    if not preproc.is_file():
        return model_path
    cfg = json.loads(preproc.read_text(encoding="utf-8"))
    if cfg.get("image_processor_type") != "Qwen2_5_VLImageProcessor":
        return model_path
    cdir = Path("/tmp/compat_serve") / Path(model_path).name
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


@app.cls(
    image=serve_image,
    volumes={"/vol": vol},
    gpu="H100",
    cpu=4,
    memory=49152,
    min_containers=0,
    scaledown_window=120,
    timeout=600,
)
class MotionOService:
    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        vol.reload()
        self.models = {}
        self.processors = {}
        # Load baseline + full MCoT (+vg) side-by-side on 1x H100 80GB (~34 GB total BF16)
        specs = {
            "open_o3_video": "/vol/models/open-o3-video",
            "open_o3_mcot": "/vol/models/motion-o/open-o3-mcot",
        }
        for key, path in specs.items():
            lp = _compat_dir(path)
            self.models[key] = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                lp, torch_dtype=torch.bfloat16, device_map="cuda:0"
            ).eval()
            self.processors[key] = AutoProcessor.from_pretrained(lp)

    def _run_one(self, arm_key: str, video_path: str, question: str, nframes: int = 16, motion_mask: bool = False) -> dict:
        import torch
        from qwen_vl_utils import process_vision_info

        t0 = time.time()
        model = self.models[arm_key]
        processor = self.processors[arm_key]
        messages = [
            {"role": "system", "content": [{"type": "text", "text": MCOT_SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": video_path, "max_pixels": 602112, "nframes": nframes},
                    {"type": "text", "text": question},
                ],
            },
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
        if motion_mask and video_inputs:
            vt = video_inputs[0].clone()
            T = vt.shape[0]
            mid = T // 2
            vt[:mid] = vt[0:1].expand(mid, *vt.shape[1:])
            vt[mid:] = vt[mid : mid + 1].expand(T - mid, *vt.shape[1:])
            video_inputs = [vt]
        vkw = {}
        if video_kwargs and "fps" in video_kwargs:
            fv = video_kwargs["fps"]
            vkw["fps"] = float(fv[0]) if isinstance(fv, (list, tuple)) else float(fv)
        inputs = processor(
            text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt", **vkw
        ).to("cuda:0")
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        gen_ids = out_ids[:, inputs.input_ids.shape[1] :]
        raw = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        return {"arm": arm_key, "motion_mask": motion_mask, "raw_output": raw, "latency_s": round(time.time() - t0, 2)}

    @modal.fastapi_endpoint(method="POST")
    def analyze(self, payload: dict) -> dict:
        question = str(payload.get("question", "Describe how the main object moves in this video.")).strip()
        nframes = max(4, min(int(payload.get("nframes", 16)), 24))
        run_mask = bool(payload.get("run_motion_mask", True))
        b64 = payload.get("video_b64", "")
        if not b64:
            return {"error": "Provide video_b64 (base64-encoded mp4)"}
        raw_bytes = base64.b64decode(b64)
        if len(raw_bytes) > 15 * 1024 * 1024:
            return {"error": "Video exceeds 15 MB limit"}
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
            tf.write(raw_bytes)
            vpath = tf.name
        try:
            out = {
                "open_o3_video": self._run_one("open_o3_video", vpath, question, nframes=nframes, motion_mask=False),
                "open_o3_mcot": self._run_one("open_o3_mcot", vpath, question, nframes=nframes, motion_mask=False),
            }
            if run_mask:
                out["open_o3_mcot_masked"] = self._run_one("open_o3_mcot", vpath, question, nframes=nframes, motion_mask=True)
            return out
        finally:
            if os.path.exists(vpath):
                os.unlink(vpath)
