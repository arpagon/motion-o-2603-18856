#!/usr/bin/env python3
"""Confounder Check: Native HuggingFace transformers==5.1.0 (NO vLLM) evaluation on 30 stratified MotionBench DEV items.

Eliminates any possibility that vLLM 0.35.0 or transformers 5.25.1 (`mrope_section` warning)
caused the near-zero accuracy gap between Open-o3-Video and Open-o3+MCoT.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import modal

app = modal.App("motion-o-native-tf51-check")
vol = modal.Volume.from_name("motion-o-repro-vol", create_if_missing=False)

tf51_image = (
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
    )
    .env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
)

MOTIONBENCH_SYSTEM_PROMPT = (
    "Carefully watch the video and pay attention to the fine-grained motion details, "
    "including the movement of objects, the actions and poses of people, and camera motion. "
    "Based on your observations, select the best option that accurately addresses the question. "
    "Answer with only the letter of your choice."
)


def extract_pred_letter(text: str, valid_letters: list[str]) -> str:
    first_line = text.strip().split("\n")[0]
    first_upper = first_line.upper()
    for letter in valid_letters:
        if f"({letter})" in first_upper:
            return letter
        if re.search(rf"\b{letter}\s*[\.\)\:]", first_line, re.IGNORECASE):
            return letter
        if re.search(rf"^{letter}\b", first_line.strip(), re.IGNORECASE):
            return letter
    return ""


def _compat_dir(model_path: str) -> str:
    preproc = Path(model_path) / "preprocessor_config.json"
    if not preproc.is_file():
        return model_path
    cfg = json.loads(preproc.read_text(encoding="utf-8"))
    if cfg.get("image_processor_type") != "Qwen2_5_VLImageProcessor":
        return model_path
    cdir = Path("/tmp/compat_tf51") / Path(model_path).name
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


@app.function(image=tf51_image, volumes={"/vol": vol}, gpu="H100", cpu=4, memory=32768, timeout=1800)
def eval_native_tf51(arm_key: str, model_path: str, uids: list[str], video_max_frames: int = 16) -> dict:
    import torch
    import transformers
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    vol.reload()
    t0 = time.time()
    load_path = _compat_dir(model_path)
    print(f"[tf51] arm={arm_key} transformers={transformers.__version__} load_path={load_path}")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        load_path, torch_dtype=torch.bfloat16, device_map="auto"
    ).eval()
    processor = AutoProcessor.from_pretrained(load_path)
    print(f"[tf51] Loaded {arm_key} in {time.time() - t0:.1f}s | rope_scaling={getattr(model.config, 'rope_scaling', None)} | rope_parameters={getattr(model.config, 'rope_parameters', None)}")

    meta_file = "/vol/datasets/motionbench/MotionBench/video_info.meta.jsonl"
    video_root = "/vol/datasets/motionbench/MotionBench"
    uid_set = set(uids)
    samples = []
    with open(meta_file, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            entry = json.loads(ln)
            vname = os.path.basename(entry.get("video_path", f"{entry.get('key','')}.mp4"))
            vp = ""
            for sub in ("", "public-dataset", "self-collected"):
                c = os.path.join(video_root, sub, vname) if sub else os.path.join(video_root, vname)
                if os.path.isfile(c):
                    vp = c
                    break
            for qa in entry.get("qa", []):
                if qa.get("uid") in uid_set:
                    opts = re.findall(r"^([A-Z])\.\s*(.*)", qa["question"], re.M)
                    samples.append(
                        {
                            "uid": qa["uid"],
                            "question_type": entry["question_type"],
                            "question_raw": qa["question"],
                            "options": opts,
                            "answer": qa["answer"].strip().upper(),
                            "video_path": vp,
                        }
                    )
    order = {u: i for i, u in enumerate(uids)}
    samples.sort(key=lambda s: order[s["uid"]])

    recs = []
    for s in samples:
        prompt = s["question_raw"].strip() + "\nAnswer with only the letter of your choice."
        messages = [
            {"role": "system", "content": MOTIONBENCH_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": s["video_path"], "max_pixels": 2097152, "max_frames": video_max_frames},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
        vkw = {}
        if video_kwargs and "fps" in video_kwargs:
            fps_val = video_kwargs["fps"]
            vkw["fps"] = float(fps_val[0]) if isinstance(fps_val, (list, tuple)) else float(fps_val)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            **vkw,
        ).to(model.device)
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        gen_ids = out_ids[:, inputs.input_ids.shape[1] :]
        raw = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        valid_letters = [o[0] for o in s["options"]] if s["options"] else ["A", "B", "C", "D"]
        pred = extract_pred_letter(raw, valid_letters)
        recs.append(
            {
                "uid": s["uid"],
                "question_type": s["question_type"],
                "gt": s["answer"],
                "pred": pred,
                "correct": int(pred == s["answer"]),
                "raw": raw[:200],
            }
        )

    c = sum(r["correct"] for r in recs)
    return {
        "arm_key": arm_key,
        "transformers_version": str(transformers.__version__),
        "n": len(recs),
        "correct": c,
        "acc": round(100.0 * c / max(1, len(recs)), 3),
        "elapsed_sec": round(time.time() - t0, 1),
        "records": recs,
    }


@app.local_entrypoint()
def main():
    # Take first 30 stratified UIDs (5 per category) from pilot120_mode_a_f16
    with open("outputs/pilot120_mode_a_f16/open_o3_video_shard0_of_1.jsonl") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["question_type"], []).append(r["uid"])
    uids = [u for c in sorted(by_cat) for u in by_cat[c][:5]]

    arms = [
        ("open_o3_video", "/vol/models/open-o3-video"),
        ("open_o3_mcot_no_vg", "/vol/models/motion-o/open-o3-mcot-no-vg"),
        ("open_o3_mcot", "/vol/models/motion-o/open-o3-mcot"),
    ]
    calls = [(k, eval_native_tf51.spawn(k, p, uids, 16)) for k, p in arms]
    res = {k: c.get() for k, c in calls}
    out = Path("outputs/native_tf51_check_30.json")
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k, d in res.items():
        print(f"NATIVE tf==5.1.0 | {k:20s}: {d['acc']:6.2f}% ({d['correct']}/{d['n']}) in {d['elapsed_sec']}s")
