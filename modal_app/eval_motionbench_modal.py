#!/usr/bin/env python3
"""Modal GPU evaluation harness for Motion-o (arXiv:2603.18856) Table 2 reproduction on MotionBench DEV.

Faithfully implements the authors' evaluation protocol from:
  ostadabbas/Motion-o @ 07cac8c5f52934db8c7fabee8082de3e9ace93d8
  - Mode A (Table 2 MCQ): scripts/eval_motionbench.py (exact prompt, greedy decoding, upstream + fallback parsers)
  - Mode B (MCoT Trajectory Traces): evaluation/inference_example.py (timestamped frame sequence + <obj>/<box>/<t>/<motion/>)
  - Motion-Masking Counterfactual (Sec. 3.3 / Appendix F.1): freezes intermediate frames to duplicate keyframes

Usage:
  # Phase 1: 12-sample 3-model smoke test (verifies v4/v5 checkpoint load & video decode)
  modal run modal_app/eval_motionbench_modal.py --run-id smoke_v1 --mode smoke --video-max-frames 16

  # Phase 2: 120-sample stratified pilot calibration (compare --video-max-frames 16 vs 64)
  modal run modal_app/eval_motionbench_modal.py --run-id pilot120_f16 --mode pilot --video-max-frames 16
  modal run modal_app/eval_motionbench_modal.py --run-id pilot120_f64 --mode pilot --video-max-frames 64

  # Phase 3: Full 4,018-sample Mode A reproduction across all 3 arms (parallel sharded on Modal H100s)
  modal run modal_app/eval_motionbench_modal.py --run-id full_mode_a_f16 --mode full --video-max-frames 16 --num-shards 2

  # Phase 3B: Mode B trajectory-grounded MCoT pass (300 stratified samples) + motion-masking audit (60 samples)
  modal run modal_app/eval_motionbench_modal.py --run-id mode_b_mcot_300 --mode mcot --max-samples 300 --video-max-frames 16
  modal run modal_app/eval_motionbench_modal.py --run-id mode_b_masked_60 --mode mcot --max-samples 60 --video-max-frames 16 --motion-mask
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import re
import time
import traceback
from collections import defaultdict
from pathlib import Path

import modal

APP_NAME = "motion-o-repro-eval"
VOLUME_NAME = "motion-o-repro-vol"

ARMS = {
    "open_o3_video": {
        "label": "Open-o3 Video (Baseline)",
        "path": "/vol/models/open-o3-video",
        "hf_id": "marinero4972/Open-o3-Video",
        "revision": "71ca64289ee1b4ee4cfbe76ea9140af1a5f5bdac",
        "paper_motionbench_dev": 45.0,
    },
    "open_o3_mcot_no_vg": {
        "label": "Open-o3 + MCoT (no r_ground)",
        "path": "/vol/models/motion-o/open-o3-mcot-no-vg",
        "hf_id": "bishoygaloaa/motion-o",
        "subfolder": "open-o3-mcot-no-vg",
        "revision": "a68127758811e1f572c15cab9c611e90accd5a05",
        "paper_motionbench_dev": 60.0,
    },
    "open_o3_mcot": {
        "label": "Open-o3 + MCoT (with r_ground)",
        "path": "/vol/models/motion-o/open-o3-mcot",
        "hf_id": "bishoygaloaa/motion-o",
        "subfolder": "open-o3-mcot",
        "revision": "a68127758811e1f572c15cab9c611e90accd5a05",
        "paper_motionbench_dev": 63.0,
    },
}

MOTIONBENCH_CATEGORIES = [
    "Action Order",
    "Camera Motion",
    "Location-related Motion",
    "Motion Recognition",
    "Motion-related Objects",
    "Repetition Count",
]

# Verbatim from ostadabbas/Motion-o@07cac8c5 scripts/eval_motionbench.py
MOTIONBENCH_SYSTEM_PROMPT = (
    "Carefully watch the video and pay attention to the fine-grained motion details, "
    "including the movement of objects, the actions and poses of people, and camera motion. "
    "Based on your observations, select the best option that accurately addresses the question. "
    "Answer with only the letter of your choice."
)

# Verbatim from ostadabbas/Motion-o@07cac8c5 evaluation/inference_example.py (Appendix F.3)
MCOT_UNIFIED_SYSTEM_PROMPT = (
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

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)


def parse_question_and_options(question_text: str):
    lines = question_text.strip().split("\n")
    question_lines = []
    options = []
    option_pattern = re.compile(r"^([A-Z])\.\s*(.*)")
    for line in lines:
        m = option_pattern.match(line.strip())
        if m:
            options.append((m.group(1), m.group(2)))
        else:
            question_lines.append(line)
    return "\n".join(question_lines).strip(), options


def load_dev_samples(meta_file: str, video_root: str) -> list[dict]:
    samples = []
    with open(meta_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            q_type = entry.get("question_type", "")
            video_type = entry.get("video_type", "")
            key = entry.get("key", "")
            vname = os.path.basename(entry.get("video_path", f"{key}.mp4"))
            # Resolve path
            vp = ""
            for sub in ("", "public-dataset", "self-collected"):
                cand = os.path.join(video_root, sub, vname) if sub else os.path.join(video_root, vname)
                if os.path.isfile(cand):
                    vp = cand
                    break
            for qa in entry.get("qa", []):
                ans = qa.get("answer", "")
                if not ans or str(ans).upper() == "NA":
                    continue
                q_text = qa.get("question", "")
                if not q_text:
                    continue
                question, options = parse_question_and_options(q_text)
                samples.append(
                    {
                        "key": key,
                        "uid": qa.get("uid", f"{key}_{len(samples)}"),
                        "question_type": q_type,
                        "video_type": video_type,
                        "question": question,
                        "question_raw": q_text,
                        "options": options,
                        "answer": ans.strip().upper(),
                        "video_filename": vname,
                        "video_path": vp,
                        "video_info": entry.get("video_info", {}),
                    }
                )
    return samples


def select_stratified(samples: list[dict], total: int, seed: int = 42) -> list[dict]:
    """Deterministic stratified selection across all 6 MotionBench categories."""
    rng = random.Random(seed)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for s in samples:
        by_cat[s["question_type"]].append(s)
    cats = sorted(by_cat.keys())
    per_cat = max(1, total // len(cats))
    selected = []
    for c in cats:
        bucket = list(by_cat[c])
        bucket.sort(key=lambda x: x["uid"])
        rng.shuffle(bucket)
        selected.extend(bucket[:per_cat])
    # Top up if needed to exact total
    if len(selected) < total:
        used = {s["uid"] for s in selected}
        rest = [s for s in samples if s["uid"] not in used]
        rest.sort(key=lambda x: x["uid"])
        rng.shuffle(rest)
        selected.extend(rest[: total - len(selected)])
    selected.sort(key=lambda x: (x["question_type"], x["uid"]))
    return selected[:total]


def extract_pred_letter_upstream(text: str, valid_letters: list[str]) -> str:
    """Exact copy of extract_pred_letter from ostadabbas/Motion-o@07cac8c5 scripts/eval_motionbench.py."""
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


def extract_pred_letter_fallback(text: str, valid_letters: list[str]) -> str:
    """Transparent fallback extractor supporting <answer>...</answer> and post-</think> answers."""
    if not text:
        return ""
    # 1. Explicit <answer>...</answer>
    m_ans = re.search(r"<answer>(.*?)</answer>", text, re.IGNORECASE | re.DOTALL)
    if m_ans:
        ans_body = m_ans.group(1).strip()
        hit = extract_pred_letter_upstream(ans_body, valid_letters)
        if hit:
            return hit
        # Also match "Option C" or standalone letter inside <answer>
        m_let = re.search(r"\b([" + "".join(valid_letters) + r"])\b", ans_body.upper())
        if m_let:
            return m_let.group(1)
    # 2. Text after </think>
    if "</think>" in text.lower():
        after = re.split(r"</think>", text, flags=re.IGNORECASE)[-1].strip()
        hit = extract_pred_letter_upstream(after, valid_letters)
        if hit:
            return hit
        m_let = re.search(r"\b([" + "".join(valid_letters) + r"])\b", after.upper())
        if m_let:
            return m_let.group(1)
    # 3. Upstream first-line check
    hit = extract_pred_letter_upstream(text, valid_letters)
    if hit:
        return hit
    # 4. Last non-empty line check
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        m_final = re.search(r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?([" + "".join(valid_letters) + r"])\)?\b", lines[-1], re.IGNORECASE)
        if m_final:
            return m_final.group(1).upper()
        hit_last = extract_pred_letter_upstream(lines[-1], valid_letters)
        if hit_last:
            return hit_last
    return ""


def _tensor_frames_to_pils(video_tensor):
    """Convert Qwen-VL (T, 3, H, W) float/uint8 tensor to list of RGB PIL Images."""
    import numpy as np
    from PIL import Image

    arr = video_tensor.detach().cpu().numpy() if hasattr(video_tensor, "detach") else video_tensor
    if arr.ndim == 4 and arr.shape[1] == 3:
        arr = np.transpose(arr, (0, 2, 3, 1))
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return [Image.fromarray(frame) for frame in arr]


def _apply_motion_mask(video_tensor, keep_keyframes: int = 2):
    """Replicate Sec. 3.3 / Appendix F.1 motion-masking: replace intermediate frames with frozen keyframes."""
    import torch

    T = video_tensor.shape[0]
    if T <= keep_keyframes:
        return video_tensor.clone()
    out = video_tensor.clone()
    # Freeze first half to frame 0 and second half to middle frame (removes temporal motion cues while preserving appearance)
    mid = T // 2
    out[:mid] = video_tensor[0:1].expand(mid, *video_tensor.shape[1:])
    out[mid:] = video_tensor[mid : mid + 1].expand(T - mid, *video_tensor.shape[1:])
    return out


def _build_mode_a_input(processor, sample: dict, video_max_pixels: int, video_max_frames: int, motion_mask: bool):
    from qwen_vl_utils import process_vision_info
    import numpy as np

    prompt = sample["question_raw"].strip() + "\nAnswer with only the letter of your choice."
    messages = [
        {"role": "system", "content": MOTIONBENCH_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": sample["video_path"],
                    "max_pixels": video_max_pixels,
                    "max_frames": video_max_frames,
                },
                {"type": "text", "text": prompt},
            ],
        },
    ]
    full_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    _, video_inputs, video_kwargs = process_vision_info(
        messages, return_video_kwargs=True, return_video_metadata=True
    )
    if not video_inputs:
        raise RuntimeError("process_vision_info returned empty video_inputs")
    first = video_inputs[0]
    if isinstance(first, tuple) and len(first) == 2:
        vt, vmeta = first
    else:
        vt = first
        fps_val = float(video_kwargs["fps"][0]) if (video_kwargs and video_kwargs.get("fps")) else 2.0
        vmeta = {
            "total_num_frames": int(len(vt)),
            "fps": fps_val,
            "frames_indices": list(range(len(vt))),
        }
    if motion_mask:
        vt = _apply_motion_mask(vt)
    arr = vt.detach().cpu().numpy() if hasattr(vt, "detach") else np.asarray(vt)
    if arr.ndim == 4 and arr.shape[1] == 3:
        arr = np.transpose(arr, (0, 2, 3, 1))
    arr = np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))
    mm_data = {"video": (arr, vmeta)}
    req = {"prompt": full_prompt, "multi_modal_data": mm_data}
    if video_kwargs:
        req["mm_processor_kwargs"] = {**video_kwargs, "do_sample_frames": False}
    return req


def _build_mode_b_input(processor, sample: dict, video_max_pixels: int, video_max_frames: int, motion_mask: bool):
    """Exact Appendix F.3 / evaluation/inference_example.py timestamped frame prompt for MCoT traces."""
    from qwen_vl_utils import process_vision_info

    q_text = (
        sample["question_raw"].strip()
        + "\nReason over object trajectories using <obj>, <box>, <t>, and <motion/> tags inside <think>, "
        "then provide ONLY the final option letter inside <answer>."
    )
    messages = [
        {"role": "system", "content": [{"type": "text", "text": MCOT_UNIFIED_SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": sample["video_path"],
                    "max_pixels": video_max_pixels,
                    "nframes": video_max_frames,
                },
                {"type": "text", "text": q_text},
            ],
        },
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    _, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
    if not video_inputs:
        raise RuntimeError("process_vision_info returned empty video_inputs")
    vt = video_inputs[0]
    if motion_mask:
        vt = _apply_motion_mask(vt)
    fps = 2.0
    if video_kwargs and "fps" in video_kwargs and video_kwargs["fps"]:
        fps = float(video_kwargs["fps"][0])
    frame_prompt = ""
    for i in range(len(vt)):
        frame_prompt += (
            f"Frame {i + 1} at {round(i / max(fps, 1e-3), 1)} second: "
            "<|vision_start|><|image_pad|><|vision_end|>\n"
        )
    prompt = prompt.replace("<|vision_start|><|video_pad|><|vision_end|>", frame_prompt)
    pils = _tensor_frames_to_pils(vt)
    return {"prompt": prompt, "multi_modal_data": {"image": pils}}


def _prepare_compat_model_dir(model_path: str) -> str:
    """Create a symlinked compat dir if a v4 checkpoint references legacy Qwen2_5_VLImageProcessor.

    Never mutates the pinned checkpoint on the Modal Volume. All numerical preprocessing params
    (mean, std, min/max_pixels, patch_size, merge_size, temporal_patch_size) stay identical.
    """
    preproc = Path(model_path) / "preprocessor_config.json"
    if not preproc.is_file():
        return model_path
    cfg = json.loads(preproc.read_text(encoding="utf-8"))
    if cfg.get("image_processor_type") != "Qwen2_5_VLImageProcessor":
        return model_path
    compat_dir = Path("/tmp/compat_model") / Path(model_path).name
    compat_dir.mkdir(parents=True, exist_ok=True)
    for item in Path(model_path).iterdir():
        dst = compat_dir / item.name
        if item.name == "preprocessor_config.json":
            continue
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(item)
    cfg["image_processor_type"] = "Qwen2VLImageProcessor"
    (compat_dir / "preprocessor_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(
        f"[eval] Applied non-mutating Transformers v5 processor compat shim: "
        f"Qwen2_5_VLImageProcessor -> Qwen2VLImageProcessor ({compat_dir})"
    )
    return str(compat_dir)


@app.function(
    image=eval_image,
    volumes={"/vol": vol},
    gpu="H100",
    cpu=8,
    memory=32768,
    timeout=7200,
)
def run_arm_shard(
    run_id: str,
    arm_key: str,
    sample_uids: list[str] | None,
    shard_idx: int,
    num_shards: int,
    prompt_mode: str = "mode_a",
    video_max_frames: int = 16,
    video_max_pixels: int = 2097152,
    batch_size: int = 16,
    max_tokens: int = 256,
    temperature: float = 0.0,
    repetition_penalty: float = 1.05,
    motion_mask: bool = False,
    max_model_len: int = 32768,
) -> dict:
    import subprocess
    import torch
    import transformers
    import vllm
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    t0 = time.time()
    vol.reload()
    arm = ARMS[arm_key]
    model_path = arm["path"]

    # Record runtime environment details
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown"
    with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as cf:
        cfg = json.load(cf)

    print("=" * 72)
    print(f"[eval] run_id={run_id} arm={arm_key} shard={shard_idx}/{num_shards} mode={prompt_mode}")
    print(f"[eval] GPU={gpu_name} torch={torch.__version__} vllm={vllm.__version__} transformers={transformers.__version__}")
    print(
        f"[eval] model_path={model_path} cfg.model_type={cfg.get('model_type')} "
        f"cfg.transformers_version={cfg.get('transformers_version')}"
    )
    print(
        f"[eval] frames={video_max_frames} max_pixels={video_max_pixels} batch={batch_size} "
        f"max_tokens={max_tokens} temp={temperature} rep_pen={repetition_penalty} motion_mask={motion_mask}"
    )
    print("=" * 72)

    # Save pip freeze once (shard 0) for exact reproducibility
    out_dir = Path("/vol/outputs") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if shard_idx == 0 and arm_key == "open_o3_video":
        freeze = subprocess.check_output(["pip", "freeze"], text=True)
        (out_dir / "container_pip_freeze.txt").write_text(freeze, encoding="utf-8")

    # Load all DEV samples and filter by sample_uids if provided
    meta_file = "/vol/datasets/motionbench/MotionBench/video_info.meta.jsonl"
    video_root = "/vol/datasets/motionbench/MotionBench"
    all_samples = load_dev_samples(meta_file, video_root)
    missing_paths = sum(1 for s in all_samples if not s["video_path"])
    if missing_paths:
        raise RuntimeError(f"Expected 0 missing DEV videos, found {missing_paths}")

    if sample_uids is not None:
        uid_set = set(sample_uids)
        selected = [s for s in all_samples if s["uid"] in uid_set]
        # Preserve exact ordering from sample_uids
        order = {u: i for i, u in enumerate(sample_uids)}
        selected.sort(key=lambda s: order[s["uid"]])
    else:
        selected = sorted(all_samples, key=lambda s: (s["question_type"], s["uid"]))

    # Deterministic shard slice
    shard_samples = [s for i, s in enumerate(selected) if i % num_shards == shard_idx]
    print(f"[eval] Total selected={len(selected)}, shard {shard_idx} samples={len(shard_samples)}")

    # Resume support if shard file already has partial outputs
    shard_file = out_dir / f"{arm_key}_shard{shard_idx}_of_{num_shards}.jsonl"
    completed_uids: set[str] = set()
    existing_records: list[dict] = []
    if shard_file.is_file():
        with open(shard_file, "r", encoding="utf-8") as ef:
            for ln in ef:
                if ln.strip():
                    rec = json.loads(ln)
                    existing_records.append(rec)
                    completed_uids.add(rec["uid"])
        print(f"[eval] Resuming shard {shard_idx}: {len(completed_uids)} already completed")

    remaining = [s for s in shard_samples if s["uid"] not in completed_uids]

    # Load vLLM + Processor
    t_load = time.time()
    load_path = _prepare_compat_model_dir(model_path)
    mm_limit = {"image": max(64, video_max_frames + 8), "video": 4}
    llm = LLM(
        model=load_path,
        tensor_parallel_size=1,
        dtype="bfloat16",
        max_num_seqs=batch_size,
        gpu_memory_utilization=0.88,
        max_model_len=max_model_len,
        limit_mm_per_prompt=mm_limit,
        trust_remote_code=False,
    )
    sampling_params = SamplingParams(
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        max_tokens=max_tokens,
    )
    processor = AutoProcessor.from_pretrained(load_path)
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
    load_sec = round(time.time() - t_load, 1)
    print(f"[eval] Model loaded in {load_sec}s")

    builder = _build_mode_b_input if prompt_mode == "mcot" else _build_mode_a_input

    def _prep_one(sample: dict):
        t_p = time.time()
        try:
            req = builder(processor, sample, video_max_pixels, video_max_frames, motion_mask)
            return sample, req, None, round((time.time() - t_p) * 1000.0, 1)
        except Exception as exc:
            return sample, None, f"{type(exc).__name__}: {exc}", round((time.time() - t_p) * 1000.0, 1)

    new_records: list[dict] = []
    t_inf = time.time()

    with open(shard_file, "a", encoding="utf-8") as out_f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            for start in range(0, len(remaining), batch_size):
                batch = remaining[start : start + batch_size]
                prepped = list(pool.map(_prep_one, batch))

                valid_reqs = []
                valid_meta = []
                batch_records = []

                for sample, req, err, prep_ms in prepped:
                    if err is not None:
                        print(f"[eval] WARN decode_error uid={sample['uid']} key={sample['key']}: {err}")
                        rec = {
                            "uid": sample["uid"],
                            "key": sample["key"],
                            "question_type": sample["question_type"],
                            "video_type": sample["video_type"],
                            "video_filename": sample["video_filename"],
                            "gt": sample["answer"],
                            "pred_upstream": "",
                            "pred_fallback": "",
                            "correct_upstream": 0,
                            "correct_fallback": 0,
                            "raw_output": "",
                            "num_output_tokens": 0,
                            "prep_ms": prep_ms,
                            "gen_ms": 0.0,
                            "decode_error": err,
                        }
                        batch_records.append(rec)
                    else:
                        valid_reqs.append(req)
                        valid_meta.append((sample, prep_ms))

                if valid_reqs:
                    t_g = time.time()
                    outputs = llm.generate(valid_reqs, sampling_params=sampling_params, use_tqdm=False)
                    gen_ms_each = round(((time.time() - t_g) * 1000.0) / len(valid_reqs), 1)

                    for out, (sample, prep_ms) in zip(outputs, valid_meta):
                        pred_text = out.outputs[0].text
                        n_toks = len(out.outputs[0].token_ids)
                        valid_letters = [o[0] for o in sample["options"]] if sample["options"] else ["A", "B", "C", "D"]
                        pred_up = extract_pred_letter_upstream(pred_text, valid_letters)
                        pred_fb = extract_pred_letter_fallback(pred_text, valid_letters)
                        rec = {
                            "uid": sample["uid"],
                            "key": sample["key"],
                            "question_type": sample["question_type"],
                            "video_type": sample["video_type"],
                            "video_filename": sample["video_filename"],
                            "gt": sample["answer"],
                            "pred_upstream": pred_up,
                            "pred_fallback": pred_fb,
                            "correct_upstream": int(pred_up == sample["answer"]),
                            "correct_fallback": int(pred_fb == sample["answer"]),
                            "raw_output": pred_text,
                            "num_output_tokens": n_toks,
                            "prep_ms": prep_ms,
                            "gen_ms": gen_ms_each,
                            "decode_error": None,
                        }
                        batch_records.append(rec)

                for rec in batch_records:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    new_records.append(rec)
                out_f.flush()

                done_total = len(existing_records) + len(new_records)
                if done_total % 160 < batch_size or done_total == len(shard_samples):
                    elapsed = time.time() - t_inf
                    rate = len(new_records) / max(elapsed, 1e-3)
                    print(
                        f"[eval] {arm_key} shard {shard_idx}: {done_total}/{len(shard_samples)} "
                        f"({100.0 * done_total / max(1, len(shard_samples)):.1f}%) | "
                        f"{rate:.2f} samples/s | elapsed={elapsed:.1f}s"
                    )
                    vol.commit()

    vol.commit()
    all_recs = existing_records + new_records
    n = len(all_recs)
    c_up = sum(r["correct_upstream"] for r in all_recs)
    c_fb = sum(r["correct_fallback"] for r in all_recs)
    n_err = sum(1 for r in all_recs if r["decode_error"])
    n_empty_up = sum(1 for r in all_recs if not r["pred_upstream"])
    n_empty_fb = sum(1 for r in all_recs if not r["pred_fallback"])
    has_think = sum(1 for r in all_recs if "<think>" in (r["raw_output"] or "").lower())
    has_motion = sum(1 for r in all_recs if "<motion" in (r["raw_output"] or "").lower())

    summary = {
        "run_id": run_id,
        "arm_key": arm_key,
        "label": arm["label"],
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "gpu": gpu_name,
        "torch_version": str(torch.__version__),
        "vllm_version": str(vllm.__version__),
        "transformers_version": str(transformers.__version__),
        "checkpoint_transformers_version": cfg.get("transformers_version"),
        "prompt_mode": prompt_mode,
        "video_max_frames": video_max_frames,
        "video_max_pixels": video_max_pixels,
        "motion_mask": motion_mask,
        "total": n,
        "correct_upstream": c_up,
        "acc_upstream": round(100.0 * c_up / max(1, n), 3),
        "correct_fallback": c_fb,
        "acc_fallback": round(100.0 * c_fb / max(1, n), 3),
        "decode_errors": n_err,
        "empty_pred_upstream": n_empty_up,
        "empty_pred_fallback": n_empty_fb,
        "responses_with_think_tag": has_think,
        "responses_with_motion_tag": has_motion,
        "load_sec": load_sec,
        "total_sec": round(time.time() - t0, 1),
        "shard_file": str(shard_file),
        "sample_outputs": [
            {
                "uid": r["uid"],
                "question_type": r["question_type"],
                "gt": r["gt"],
                "pred_upstream": r["pred_upstream"],
                "pred_fallback": r["pred_fallback"],
                "raw_output": (r["raw_output"] or "")[:300],
            }
            for r in all_recs[:5]
        ],
    }
    print(f"[eval] DONE {arm_key} shard {shard_idx}: {json.dumps({k: v for k, v in summary.items() if k != 'sample_outputs'}, indent=2)}")
    return summary


@app.function(image=eval_image, cpu=2, memory=4096, timeout=300)
def check_env() -> dict:
    import inspect as ins
    import subprocess
    import torch
    import transformers
    import vllm
    import av
    import qwen_vl_utils
    import vllm.multimodal.parse as vp

    freeze = subprocess.check_output(["pip", "freeze"], text=True)
    return {
        "torch": str(torch.__version__),
        "vllm": str(vllm.__version__),
        "transformers": str(transformers.__version__),
        "av": str(av.__version__),
        "qwen_vl_utils_sig": str(ins.signature(qwen_vl_utils.process_vision_info)),
        "vllm_parse_video_src": ins.getsource(vp.MultiModalDataParser._parse_video_data),
        "pip_freeze_lines": len(freeze.splitlines()),
        "pip_freeze": freeze,
    }


@app.function(image=eval_image, volumes={"/vol": vol}, cpu=2, memory=4096, timeout=300)
def build_stratified_uids(total: int, seed: int = 42) -> list[str]:
    vol.reload()
    meta_file = "/vol/datasets/motionbench/MotionBench/video_info.meta.jsonl"
    video_root = "/vol/datasets/motionbench/MotionBench"
    samples = load_dev_samples(meta_file, video_root)
    sel = select_stratified(samples, total=total, seed=seed)
    return [s["uid"] for s in sel]


@app.function(image=eval_image, volumes={"/vol": vol}, cpu=2, memory=4096, timeout=600)
def fetch_run_artifacts(run_id: str) -> dict:
    """Return merged per-arm JSONL contents and pip freeze for local checkpointing."""
    vol.reload()
    out_dir = Path("/vol/outputs") / run_id
    files = {}
    if out_dir.is_dir():
        for p in sorted(out_dir.glob("*")):
            if p.is_file():
                files[p.name] = p.read_text(encoding="utf-8")
    return files


@app.local_entrypoint()
def main(
    run_id: str = "smoke_v1",
    mode: str = "smoke",
    arms: str = "open_o3_video,open_o3_mcot_no_vg,open_o3_mcot",
    video_max_frames: int = 16,
    video_max_pixels: int = 2097152,
    batch_size: int = 16,
    max_tokens: int = 256,
    max_samples: int = 0,
    num_shards: int = 1,
    motion_mask: bool = False,
    seed: int = 42,
):
    if mode == "check_env":
        info = check_env.remote()
        Path("outputs").mkdir(parents=True, exist_ok=True)
        Path("outputs/container_pip_freeze.txt").write_text(info.pop("pip_freeze"), encoding="utf-8")
        print("[local] Container env verified:", json.dumps(info, indent=2))
        return

    arm_list = [a.strip() for a in arms.split(",") if a.strip()]
    for a in arm_list:
        if a not in ARMS:
            raise ValueError(f"Unknown arm: {a}. Valid: {list(ARMS.keys())}")

    prompt_mode = "mode_a"
    sample_uids: list[str] | None = None

    if mode == "smoke":
        sample_uids = build_stratified_uids.remote(total=max_samples or 12, seed=seed)
        num_shards = 1
        batch_size = min(batch_size, 6)
    elif mode == "pilot":
        sample_uids = build_stratified_uids.remote(total=max_samples or 120, seed=seed)
    elif mode == "full":
        sample_uids = None  # All 4,018 DEV QA samples
    elif mode == "mcot":
        prompt_mode = "mcot"
        sample_uids = build_stratified_uids.remote(total=max_samples or 300, seed=seed)
        if max_tokens < 1024:
            max_tokens = 1024
    else:
        raise ValueError(f"Unknown mode: {mode}. Use smoke | pilot | full | mcot")

    print(
        f"[local] Launching run_id={run_id} mode={mode} prompt_mode={prompt_mode} "
        f"arms={arm_list} shards={num_shards} frames={video_max_frames} motion_mask={motion_mask}"
    )

    # Spawn all (arm, shard) jobs in parallel on Modal!
    calls = []
    for arm_key in arm_list:
        for s_idx in range(num_shards):
            call = run_arm_shard.spawn(
                run_id=run_id,
                arm_key=arm_key,
                sample_uids=sample_uids,
                shard_idx=s_idx,
                num_shards=num_shards,
                prompt_mode=prompt_mode,
                video_max_frames=video_max_frames,
                video_max_pixels=video_max_pixels,
                batch_size=batch_size,
                max_tokens=max_tokens,
                motion_mask=motion_mask,
            )
            calls.append((arm_key, s_idx, call))

    summaries = []
    for arm_key, s_idx, call in calls:
        res = call.get()
        summaries.append(res)

    # Aggregate per arm across shards
    by_arm: dict[str, dict] = {}
    for arm_key in arm_list:
        arm_shards = [r for r in summaries if r["arm_key"] == arm_key]
        total = sum(r["total"] for r in arm_shards)
        c_up = sum(r["correct_upstream"] for r in arm_shards)
        c_fb = sum(r["correct_fallback"] for r in arm_shards)
        by_arm[arm_key] = {
            "label": ARMS[arm_key]["label"],
            "paper_reported": ARMS[arm_key]["paper_motionbench_dev"],
            "total": total,
            "correct_upstream": c_up,
            "acc_upstream": round(100.0 * c_up / max(1, total), 3),
            "correct_fallback": c_fb,
            "acc_fallback": round(100.0 * c_fb / max(1, total), 3),
            "decode_errors": sum(r["decode_errors"] for r in arm_shards),
            "empty_pred_upstream": sum(r["empty_pred_upstream"] for r in arm_shards),
            "empty_pred_fallback": sum(r["empty_pred_fallback"] for r in arm_shards),
            "responses_with_think_tag": sum(r["responses_with_think_tag"] for r in arm_shards),
            "responses_with_motion_tag": sum(r["responses_with_motion_tag"] for r in arm_shards),
            "shards": arm_shards,
        }

    local_dir = Path("outputs") / run_id
    local_dir.mkdir(parents=True, exist_ok=True)
    summary_path = local_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "run_id": run_id,
                "mode": mode,
                "prompt_mode": prompt_mode,
                "video_max_frames": video_max_frames,
                "video_max_pixels": video_max_pixels,
                "max_tokens": max_tokens,
                "motion_mask": motion_mask,
                "arms": by_arm,
            },
            f,
            indent=2,
        )

    # Pull raw per-sample JSONL + pip freeze down to local outputs/<run_id>/
    artifacts = fetch_run_artifacts.remote(run_id)
    for fname, content in artifacts.items():
        (local_dir / fname).write_text(content, encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"RUN COMPLETE: {run_id} (saved to {local_dir})")
    for arm_key, st in by_arm.items():
        print(
            f"  {arm_key:20s} | paper={st['paper_reported']:5.1f}% | "
            f"upstream={st['acc_upstream']:6.2f}% ({st['correct_upstream']}/{st['total']}) | "
            f"fallback={st['acc_fallback']:6.2f}% | empty_up={st['empty_pred_upstream']} | "
            f"think={st['responses_with_think_tag']} | motion={st['responses_with_motion_tag']}"
        )
    print("=" * 72)
