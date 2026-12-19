#!/usr/bin/env python3
"""Evaluate all 3 Motion-o checkpoints (real + motion-masked) on our 3 CC0 synthetic motion clips using vLLM."""

from __future__ import annotations

import base64
import json
import os
import tempfile
import time
from pathlib import Path

import modal

app = modal.App("motion-o-eval-cc0-vllm")
vol = modal.Volume.from_name("motion-o-repro-vol", create_if_missing=False)

# Reuse the exact cached eval_image definition from eval_motionbench_modal.py!
eval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "git")
    .pip_install(
        "vllm==0.35.0",
        "qwen-vl-utils==0.0.14",
        "av==19.1.0",
        "opencv-python-headless==5.1.0.95",
        "scipy==1.18.1",
        "pillow>=10.4.0",
    )
    .env(
        {
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)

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
    cdir = Path("/tmp/compat_cc0") / Path(model_path).name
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


@app.function(image=eval_image, volumes={"/vol": vol}, gpu="H100", cpu=4, memory=32768, timeout=600)
def eval_arm_on_cc0(arm_key: str, model_path: str, clips_payload: list[dict]) -> list[dict]:
    import numpy as np
    from PIL import Image
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    vol.reload()
    lp = _compat_dir(model_path)
    llm = LLM(
        model=lp,
        tensor_parallel_size=1,
        dtype="bfloat16",
        max_num_seqs=6,
        gpu_memory_utilization=0.85,
        max_model_len=16384,
        limit_mm_per_prompt={"image": 32, "video": 2},
    )
    sp = SamplingParams(temperature=0.0, repetition_penalty=1.05, max_tokens=512)
    processor = AutoProcessor.from_pretrained(lp)

    reqs = []
    meta = []
    with tempfile.TemporaryDirectory() as td:
        for clip in clips_payload:
            vp = os.path.join(td, clip["video_file"])
            with open(vp, "wb") as f:
                f.write(base64.b64decode(clip["video_b64"]))

            for masked in (False, True):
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
                prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                _, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
                vt = video_inputs[0]
                if masked:
                    vt = vt.clone()
                    T = vt.shape[0]
                    mid = T // 2
                    vt[:mid] = vt[0:1].expand(mid, *vt.shape[1:])
                    vt[mid:] = vt[mid : mid + 1].expand(T - mid, *vt.shape[1:])
                fps = float(video_kwargs["fps"][0]) if (video_kwargs and video_kwargs.get("fps")) else 4.0
                frame_prompt = ""
                for i in range(len(vt)):
                    frame_prompt += f"Frame {i + 1} at {round(i / max(fps, 1e-3), 1)} second: <|vision_start|><|image_pad|><|vision_end|>\n"
                prompt = prompt.replace("<|vision_start|><|video_pad|><|vision_end|>", frame_prompt)
                arr = vt.detach().cpu().numpy()
                if arr.ndim == 4 and arr.shape[1] == 3:
                    arr = np.transpose(arr, (0, 2, 3, 1))
                pils = [Image.fromarray(np.clip(fr, 0, 255).astype(np.uint8)) for fr in arr]
                reqs.append({"prompt": prompt, "multi_modal_data": {"image": pils}})
                meta.append((clip["id"], masked))

        t0 = time.time()
        outs = llm.generate(reqs, sampling_params=sp, use_tqdm=False)
        dt = round((time.time() - t0) / len(reqs), 2)

    results = []
    for out, (cid, masked) in zip(outs, meta):
        results.append(
            {
                "clip_id": cid,
                "arm_key": arm_key,
                "motion_mask": masked,
                "raw_output": out.outputs[0].text,
                "latency_s": dt,
            }
        )
    return results


@app.local_entrypoint()
def main():
    cdir = Path("assets/cc0_clips")
    manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    payload = []
    for item in manifest:
        b64 = base64.b64encode((cdir / item["video_file"]).read_bytes()).decode("ascii")
        payload.append({**item, "video_b64": b64})

    arms = [
        ("open_o3_video", "/vol/models/open-o3-video"),
        ("open_o3_mcot_no_vg", "/vol/models/motion-o/open-o3-mcot-no-vg"),
        ("open_o3_mcot", "/vol/models/motion-o/open-o3-mcot"),
    ]
    calls = [(k, eval_arm_on_cc0.spawn(k, p, payload)) for k, p in arms]
    all_rows = []
    for k, c in calls:
        all_rows.extend(c.get())
    out = Path("outputs/cc0_clips_eval.json")
    out.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"[local] Wrote {out} ({len(all_rows)} evaluations)")
    for r in all_rows:
        print(f"  {r['clip_id']:20s} | {r['arm_key']:18s} | mask={str(r['motion_mask']):5s} | {r['raw_output'][:140]!r}")
