#!/usr/bin/env python3
"""Constructive Diagnostic Experiment (Nivel 2B): Controlled GRPO A/B Ablation on Modal (arpagon).

Strictly separated from our Table 2 reproduction (which evaluated unmodified released checkpoints).
Tests our two forensic hypotheses experimentally on a leakage-free split (0 video overlap):
  - Arm A (Author-Recipe Control): LoRA r=16 in pure BF16, lr=5e-7, beta=0.04, standard acc+fmt reward.
  - Arm B (Constructive Patch):    LoRA r=16 with FP32 master weights, lr=2e-5, beta=0.01,
                                   anti-STAT + anti-copied-box + geometric <box>-to-<motion/> reward.

Both arms start from the exact same pinned SFT+no-vg checkpoint (`bishoygaloaa/motion-o@a6812775`,
subfolder `open-o3-mcot-no-vg/`), train on the identical 42 disjoint MotionBench DEV videos,
and are evaluated identically on 60 unseen held-out videos (Real + 24 Frozen-Keyframe Masked).

Run strictly on personal Modal profile `arpagon`:
  MODAL_PROFILE=arpagon modal run modal_app/grpo_patch_ablation.py --prepare
  MODAL_PROFILE=arpagon modal run modal_app/grpo_patch_ablation.py --run
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path

import modal

APP_NAME = "motion-o-grpo-patch-ablation"
VOLUME_NAME = "motion-o-grpo-diag-vol"

DATASET_REPO = "zai-org/MotionBench"
DATASET_REV = "f099db892172a015c489507c9abe56b036d960ef"
MCOT_REPO = "bishoygaloaa/motion-o"
MCOT_REV = "a68127758811e1f572c15cab9c611e90accd5a05"

prep_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "huggingface_hub==0.34.4",
        "hf_transfer==0.1.9",
        "hf_xet==1.1.10",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
)

train_image = (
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

OBS_RE = re.compile(
    r"<obj>(.*?)</obj>\s*<box>\s*\[?\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]?\s*</box>\s*(?:at\s*)?<t>\s*([0-9.]+)\s*</t>",
    re.I | re.S,
)
MOT_RE = re.compile(r"<motion\s+([^>]*?)/?>", re.I)
ATTR_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')
ANS_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.I | re.S)


def extract_answer_letter(text: str, valid_letters: list[str]) -> str:
    m = ANS_RE.search(text or "")
    target = m.group(1).strip() if m else (text or "").strip().split("\n")[-1]
    upper = target.upper()
    for l in valid_letters:
        if f"({l})" in upper or re.search(rf"\b{l}\b", upper):
            return l
    return ""


def parse_mcot(text: str) -> dict:
    obs = []
    for m in OBS_RE.finditer(text or ""):
        obs.append(
            {
                "obj": m.group(1).strip().lower(),
                "box": [float(m.group(i)) for i in range(2, 6)],
                "t": float(m.group(6)),
            }
        )
    motions = []
    for m in MOT_RE.finditer(text or ""):
        attrs = dict(ATTR_RE.findall(m.group(1)))
        if attrs:
            motions.append(
                {
                    "obj": attrs.get("obj", "").strip().lower(),
                    "dir": attrs.get("dir", "").strip().upper(),
                    "speed": attrs.get("speed", "").strip().lower(),
                    "scale": attrs.get("scale", "").strip().lower(),
                }
            )
    uniq_boxes = len({tuple(round(v, 1) for v in o["box"]) for o in obs})
    copied = len(obs) >= 2 and uniq_boxes == 1

    dir_checks = 0
    dir_ok = 0
    by_obj: dict[str, list[dict]] = {}
    for o in obs:
        by_obj.setdefault(o["obj"], []).append(o)
    for mot in motions:
        seq = by_obj.get(mot["obj"]) or obs
        if len(seq) < 2:
            continue
        b0, b1 = seq[0]["box"], seq[-1]["box"]
        mx = max(max(b0), max(b1), 1.0)
        denom = 640.0 if 1.5 < mx <= 700 else (1000.0 if mx > 1.5 else 1.0)
        cx0, cy0 = (b0[0] + b0[2]) * 0.5 / denom, (b0[1] + b0[3]) * 0.5 / denom
        cx1, cy1 = (b1[0] + b1[2]) * 0.5 / denom, (b1[1] + b1[3]) * 0.5 / denom
        dx, dy = cx1 - cx0, cy1 - cy0
        dist = math.hypot(dx, dy)
        if dist < 0.03:
            gdir = "STAT"
        else:
            ang = math.degrees(math.atan2(dy, dx))
            bins = [
                (-22.5, 22.5, "E"),
                (22.5, 67.5, "SE"),
                (67.5, 112.5, "S"),
                (112.5, 157.5, "SW"),
                (-67.5, -22.5, "NE"),
                (-112.5, -67.5, "N"),
                (-157.5, -112.5, "NW"),
            ]
            gdir = "W"
            for lo, hi, lbl in bins:
                if lo <= ang < hi:
                    gdir = lbl
                    break
        dir_checks += 1
        if mot["dir"] == gdir:
            dir_ok += 1

    has_think_ans = bool(re.search(r"<think>.*?</think>\s*<answer>.*?</answer>", text or "", re.I | re.S))
    return {
        "has_think_ans": has_think_ans,
        "n_obs": len(obs),
        "unique_boxes": uniq_boxes,
        "copied": copied,
        "motions": motions,
        "n_motions": len(motions),
        "n_stat": sum(1 for m in motions if m["dir"] == "STAT"),
        "n_non_stat": sum(1 for m in motions if m["dir"] in {"N", "NE", "E", "SE", "S", "SW", "W", "NW"} and m["speed"] != "stationary"),
        "dir_checks": dir_checks,
        "dir_ok": dir_ok,
    }


def score_rollout(text: str, gt: str, valid_letters: list[str], arm_mode: str) -> tuple[float, dict]:
    p = parse_mcot(text)
    pred = extract_answer_letter(text, valid_letters)
    r_acc = 1.0 if pred == gt else 0.0
    r_fmt = 0.2 if (p["has_think_ans"] and p["n_obs"] >= 1 and p["n_motions"] >= 1) else 0.0

    if arm_mode == "author_bf16_5e7_control":
        total = r_acc + r_fmt
    else:
        # Constructive patch reward: anti-STAT + anti-copied-box + geometric box-to-motion consistency
        r_anti_stat = 0.0
        if p["n_non_stat"] >= 1:
            r_anti_stat = 0.35
        elif p["n_motions"] >= 1 and p["n_stat"] == p["n_motions"]:
            r_anti_stat = -0.40

        r_geom = 0.0
        if p["copied"]:
            r_geom = -0.35
        elif p["unique_boxes"] >= 2 and p["dir_checks"] >= 1:
            r_geom = 0.40 * (p["dir_ok"] / p["dir_checks"])
        elif p["unique_boxes"] >= 2:
            r_geom = 0.15

        total = r_acc + r_fmt + r_anti_stat + r_geom
    return total, {"pred": pred, "correct": int(pred == gt), **p}


@app.function(image=prep_image, volumes={"/vol": vol}, cpu=6, memory=16384, timeout=1800)
def prepare_diag_volume(video_filenames: list[str]) -> dict:
    import urllib.request
    from hf_xet import PyXetDownloadInfo, download_files
    from huggingface_hub import hf_hub_download, snapshot_download

    t0 = time.time()
    vol.reload()
    ds_root = Path("/vol/motionbench")
    ds_root.mkdir(parents=True, exist_ok=True)
    meta_local = ds_root / "MotionBench" / "video_info.meta.jsonl"
    if not meta_local.is_file():
        hf_hub_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            revision=DATASET_REV,
            filename="MotionBench/video_info.meta.jsonl",
            local_dir=str(ds_root),
        )

    want = set(video_filenames)
    by_basename: dict[str, dict] = {}
    for sub in ("MotionBench/public-dataset", "MotionBench/self-collected"):
        next_url = f"https://huggingface.co/api/datasets/{DATASET_REPO}/tree/{DATASET_REV}/{sub}?limit=1000"
        while next_url:
            req = urllib.request.Request(next_url, headers={"User-Agent": "motion-o-diag/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                rows = json.loads(resp.read().decode("utf-8"))
                link_hdr = resp.headers.get("Link", "")
            for item in rows:
                if item.get("type") == "file":
                    bn = os.path.basename(item["path"])
                    if bn in want:
                        by_basename[bn] = {
                            "rel": item["path"],
                            "size": int(item.get("size", 0)),
                            "xetHash": item.get("xetHash", ""),
                        }
            next_url = ""
            for part in link_hdr.split(","):
                if 'rel="next"' in part:
                    s, e = part.find("<"), part.find(">")
                    if s != -1 and e != -1:
                        next_url = part[s + 1 : e]

    to_dl = []
    for bn, info in sorted(by_basename.items()):
        dst = ds_root / info["rel"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_file() or dst.stat().st_size != info["size"]:
            to_dl.append(info)

    if to_dl:
        def _fetch_tok():
            tok_url = f"https://huggingface.co/api/datasets/{DATASET_REPO}/xet-read-token/{DATASET_REV}"
            with urllib.request.urlopen(urllib.request.Request(tok_url, headers={"User-Agent": "motion-o-diag/1.0"}), timeout=20) as resp:
                d = json.loads(resp.read().decode("utf-8"))
            return d["casUrl"], d["accessToken"], int(d["exp"])

        cas_url, acc_tok, exp = _fetch_tok()
        dl_infos = [
            PyXetDownloadInfo(
                destination_path=str((ds_root / it["rel"]).absolute()),
                hash=it["xetHash"],
                file_size=it["size"],
            )
            for it in to_dl
        ]
        download_files(
            dl_infos,
            endpoint=cas_url,
            token_info=(acc_tok, exp),
            token_refresher=lambda: _fetch_tok()[1:],
            progress_updater=[lambda _b: None for _ in dl_infos],
        )
        vol.commit()

    # Download ONLY open-o3-mcot-no-vg/ checkpoint (~16.6 GB)
    ckpt_root = Path("/vol/models/motion-o-no-vg")
    ckpt_dir = ckpt_root / "open-o3-mcot-no-vg"
    if not (ckpt_dir / "config.json").is_file():
        snapshot_download(
            repo_id=MCOT_REPO,
            revision=MCOT_REV,
            allow_patterns=["open-o3-mcot-no-vg/*"],
            local_dir=str(ckpt_root),
        )
        vol.commit()

    res = {
        "requested_videos": len(want),
        "found_videos": len(by_basename),
        "downloaded_now": len(to_dl),
        "total_video_mb": round(sum(x["size"] for x in by_basename.values()) / 1e6, 2),
        "ckpt_ready": (ckpt_dir / "config.json").is_file(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print("[prep-diag]", json.dumps(res, indent=2), flush=True)
    return res


@app.function(image=train_image, volumes={"/vol": vol}, gpu="H200", cpu=6, memory=49152, timeout=3600)
def run_grpo_ablation(split: dict, n_steps: int = 42, group_size: int = 4, n_frames: int = 8) -> dict:
    import gc
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    vol.reload()
    t_start = time.time()
    torch.manual_seed(42)
    ckpt_dir = "/vol/models/motion-o-no-vg/open-o3-mcot-no-vg"
    meta_file = "/vol/motionbench/MotionBench/video_info.meta.jsonl"
    video_root = "/vol/motionbench/MotionBench"

    # Load train + held-out metadata
    want_uids = set(split["train_uids"][:n_steps]) | set(split["eval_uids"])
    by_uid = {}
    with open(meta_file, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            entry = json.loads(ln)
            vname = os.path.basename(entry.get("video_path", f"{entry.get('key', '')}.mp4"))
            vp = ""
            for sub in ("", "public-dataset", "self-collected"):
                c = os.path.join(video_root, sub, vname) if sub else os.path.join(video_root, vname)
                if os.path.isfile(c):
                    vp = c
                    break
            for qa in entry.get("qa", []):
                u = qa.get("uid")
                if u in want_uids:
                    opts = re.findall(r"^([A-Z])\.\s*(.*)", qa["question"], re.M)
                    by_uid[u] = {
                        "uid": u,
                        "question_type": entry["question_type"],
                        "question_raw": qa["question"],
                        "valid_letters": [o[0] for o in opts] if opts else ["A", "B", "C", "D"],
                        "answer": qa["answer"].strip().upper(),
                        "video_path": vp,
                    }

    train_samples = [by_uid[u] for u in split["train_uids"][:n_steps] if u in by_uid and by_uid[u]["video_path"]]
    eval_samples = [by_uid[u] for u in split["eval_uids"] if u in by_uid and by_uid[u]["video_path"]]
    print(f"[ablation] Loaded train={len(train_samples)}, eval_heldout={len(eval_samples)}", flush=True)

    processor = AutoProcessor.from_pretrained(ckpt_dir)

    def build_inputs(sample: dict, masked: bool = False):
        prompt = (
            sample["question_raw"].strip()
            + "\nReason over object trajectories using <obj>, <box>, <t>, and <motion/> tags inside <think>, "
            "then provide ONLY the final option letter inside <answer>."
        )
        messages = [
            {"role": "system", "content": [{"type": "text", "text": MCOT_SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": sample["video_path"],
                        "max_pixels": 151200,
                        "nframes": n_frames,
                    },
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
        if masked and video_inputs:
            # Freeze intermediate motion: replace all frames with 2 static keyframes (first half = t0, second half = t_mid)
            vt = video_inputs[0]
            if isinstance(vt, torch.Tensor) and vt.shape[0] >= 2:
                T = vt.shape[0]
                half = T // 2
                f0 = vt[0:1].repeat(half, 1, 1, 1)
                f1 = vt[half : half + 1].repeat(T - half, 1, 1, 1)
                video_inputs = [torch.cat([f0, f1], dim=0)]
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
        )
        return inputs

    # Pre-decode all eval + train vision tensors once on CPU so H200 spends 99% time on GPU!
    print("[ablation] Caching decoded video tensors on CPU...", flush=True)
    t_cache = time.time()
    eval_cache_real = [build_inputs(s, masked=False) for s in eval_samples]
    # 24 stratified masked items (4 per category)
    eval_masked_idx = []
    seen_c: dict[str, int] = {}
    for idx, s in enumerate(eval_samples):
        c = s["question_type"]
        if seen_c.get(c, 0) < 4:
            seen_c[c] = seen_c.get(c, 0) + 1
            eval_masked_idx.append(idx)
    eval_cache_masked = [(idx, build_inputs(eval_samples[idx], masked=True)) for idx in eval_masked_idx]
    train_cache = [build_inputs(s, masked=False) for s in train_samples]
    print(f"[ablation] Cached {len(train_cache)} train + {len(eval_cache_real)} real + {len(eval_cache_masked)} masked in {time.time()-t_cache:.1f}s", flush=True)

    def evaluate_model(model, tag: str) -> dict:
        model.eval()
        t_ev = time.time()
        recs = []
        with torch.no_grad():
            for s, inp_cpu in zip(eval_samples, eval_cache_real):
                inp = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in inp_cpu.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model.generate(**inp, max_new_tokens=200, do_sample=False)
                gen = out[:, inp["input_ids"].shape[1] :]
                raw = processor.batch_decode(gen, skip_special_tokens=True)[0]
                p = parse_mcot(raw)
                pred = extract_answer_letter(raw, s["valid_letters"])
                recs.append(
                    {
                        "uid": s["uid"],
                        "question_type": s["question_type"],
                        "gt": s["answer"],
                        "pred": pred,
                        "correct": int(pred == s["answer"]),
                        "n_obs": p["n_obs"],
                        "unique_boxes": p["unique_boxes"],
                        "copied": p["copied"],
                        "n_motions": p["n_motions"],
                        "n_stat": p["n_stat"],
                        "n_non_stat": p["n_non_stat"],
                        "dir_checks": p["dir_checks"],
                        "dir_ok": p["dir_ok"],
                        "dirs": [m["dir"] for m in p["motions"]],
                        "raw_excerpt": raw[:320],
                    }
                )

        # Masked counterfactual subset (24 stratified items)
        masked_ans_flip = 0
        masked_dir_flip = 0
        masked_correct = 0
        with torch.no_grad():
            for idx, inp_cpu in eval_cache_masked:
                s = eval_samples[idx]
                inp = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in inp_cpu.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model.generate(**inp, max_new_tokens=200, do_sample=False)
                gen = out[:, inp["input_ids"].shape[1] :]
                raw = processor.batch_decode(gen, skip_special_tokens=True)[0]
                p = parse_mcot(raw)
                pred = extract_answer_letter(raw, s["valid_letters"])
                if pred == s["answer"]:
                    masked_correct += 1
                if pred != recs[idx]["pred"]:
                    masked_ans_flip += 1
                m_dirs = [m["dir"] for m in p["motions"]]
                if m_dirs != recs[idx]["dirs"]:
                    masked_dir_flip += 1

        n = len(recs)
        acc = 100.0 * sum(r["correct"] for r in recs) / max(1, n)
        tot_m = sum(r["n_motions"] for r in recs)
        tot_stat = sum(r["n_stat"] for r in recs)
        tot_non_stat = sum(r["n_non_stat"] for r in recs)
        multi_box = sum(1 for r in recs if r["n_obs"] >= 2)
        copied_box = sum(1 for r in recs if r["copied"])
        dc = sum(r["dir_checks"] for r in recs)
        dok = sum(r["dir_ok"] for r in recs)
        summary = {
            "tag": tag,
            "n_heldout": n,
            "accuracy_pct": round(acc, 2),
            "n_correct": sum(r["correct"] for r in recs),
            "total_motion_tags": tot_m,
            "stat_tags": tot_stat,
            "non_stat_tags": tot_non_stat,
            "stat_collapse_pct": round(100.0 * tot_stat / max(1, tot_m), 2),
            "multi_box_items": multi_box,
            "copied_box_items": copied_box,
            "copied_box_pct": round(100.0 * copied_box / max(1, multi_box), 2),
            "geom_dir_checks": dc,
            "geom_dir_ok": dok,
            "geom_dir_exact_pct": round(100.0 * dok / max(1, dc), 2),
            "masked_n": len(eval_cache_masked),
            "masked_accuracy_pct": round(100.0 * masked_correct / max(1, len(eval_cache_masked)), 2),
            "masked_answer_flip_pct": round(100.0 * masked_ans_flip / max(1, len(eval_cache_masked)), 2),
            "masked_motion_dir_flip_pct": round(100.0 * masked_dir_flip / max(1, len(eval_cache_masked)), 2),
            "eval_sec": round(time.time() - t_ev, 1),
            "sample_records": recs[:12],
        }
        print(
            f"[eval:{tag}] acc={summary['accuracy_pct']}% | STAT={summary['stat_collapse_pct']}% ({tot_stat}/{tot_m}) | "
            f"copied_box={summary['copied_box_pct']}% | geom_dir={summary['geom_dir_exact_pct']}% | "
            f"mask_dir_flip={summary['masked_motion_dir_flip_pct']}% ({summary['eval_sec']}s)",
            flush=True,
        )
        return summary

    def compute_merged_lora_delta(peft_model) -> dict:
        """Exact delta across all 112 attention LoRA matrices (both continuous FP32 & post-BF16-save)."""
        sq_fp32 = 0.0
        sq_bf16 = 0.0
        sq_base = 0.0
        max_fp32 = 0.0
        max_bf16 = 0.0
        n_mats = 0
        for name, mod in peft_model.named_modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A:
                A = mod.lora_A["default"].weight.detach().float()
                B = mod.lora_B["default"].weight.detach().float()
                scaling = float(mod.scaling["default"])
                dW = scaling * (B @ A)
                base_W = mod.base_layer.weight.detach().float()
                # Exact post-BF16-save delta (simulates merging into BF16 safetensors!)
                merged_bf16 = (base_W + dW).to(torch.bfloat16).float()
                dW_bf16 = merged_bf16 - base_W

                sq_fp32 += float((dW * dW).sum().item())
                sq_bf16 += float((dW_bf16 * dW_bf16).sum().item())
                sq_base += float((base_W * base_W).sum().item())
                max_fp32 = max(max_fp32, float(dW.abs().max().item()))
                max_bf16 = max(max_bf16, float(dW_bf16.abs().max().item()))
                n_mats += 1
        l2_fp32 = math.sqrt(sq_fp32)
        l2_bf16 = math.sqrt(sq_bf16)
        l2_base = math.sqrt(max(sq_base, 1e-12))
        return {
            "n_lora_matrices": n_mats,
            "fp32_l2_diff": round(l2_fp32, 6),
            "fp32_rel_l2": round(l2_fp32 / l2_base, 8),
            "fp32_max_abs": round(max_fp32, 7),
            "post_bf16_save_l2_diff": round(l2_bf16, 6),
            "post_bf16_save_rel_l2": round(l2_bf16 / l2_base, 8),
            "post_bf16_save_max_abs": round(max_bf16, 7),
            "approx_bf16_ulps_at_1e2": round(max_bf16 / (2.0**-14), 2),
        }

    def seq_logps(model, full_ids, prompt_len, pixel_values_videos, video_grid_thw, second_per_grid_ts):
        attn = torch.ones_like(full_ids)
        kw = {
            "input_ids": full_ids,
            "attention_mask": attn,
            "pixel_values_videos": pixel_values_videos,
            "video_grid_thw": video_grid_thw,
            "use_cache": False,
        }
        if second_per_grid_ts is not None:
            kw["second_per_grid_ts"] = second_per_grid_ts
        logits = model(**kw).logits  # [1, L, V]
        # Shift: logits at t predict token at t+1
        comp_logits = logits[:, prompt_len - 1 : -1, :]
        comp_targets = full_ids[:, prompt_len:]
        lps = F.log_softmax(comp_logits.float(), dim=-1)
        tok_lps = lps.gather(-1, comp_targets.unsqueeze(-1)).squeeze(-1)
        return tok_lps  # [1, comp_len]

    # 1. Load base model once & run Pre-GRPO Held-Out Evaluation
    print("[ablation] Loading open-o3-mcot-no-vg base model on H200...", flush=True)
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        ckpt_dir, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    pre_eval = evaluate_model(base_model, "pre_grpo_sft_no_vg")

    # Free base_model cleanly before building each fresh arm
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    arms_cfg = [
        {
            "name": "author_bf16_5e7_control",
            "label": "Arm A: Author-Recipe Control (pure BF16 LoRA, lr=5e-7, beta=0.04)",
            "param_dtype": torch.bfloat16,
            "lr": 5e-7,
            "beta": 0.04,
        },
        {
            "name": "patched_fp32_anti_stat",
            "label": "Arm B: Constructive Patch (FP32 master LoRA, lr=2e-5, beta=0.01, anti-STAT + geom reward)",
            "param_dtype": torch.float32,
            "lr": 2e-5,
            "beta": 0.01,
        },
    ]

    arm_results = {}
    for cfg in arms_cfg:
        t_arm = time.time()
        print(f"\n=== STARTING {cfg['label']} ===", flush=True)
        torch.manual_seed(42)
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            ckpt_dir, torch_dtype=torch.bfloat16, device_map="cuda"
        )
        base.config.use_cache = True
        lcfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lcfg)
        trainable = []
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.to(cfg["param_dtype"])
                trainable.append(p)
        optimizer = torch.optim.AdamW(trainable, lr=cfg["lr"], betas=(0.9, 0.999), eps=1e-8)

        step_logs = []
        effective_steps = 0
        for step_idx, (sample, inp_cpu) in enumerate(zip(train_samples, train_cache)):
            inp = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in inp_cpu.items()}
            prompt_len = inp["input_ids"].shape[1]

            # 1. Sample G=4 rollouts in parallel on H200
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen_out = model.generate(
                    **inp,
                    max_new_tokens=190,
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.95,
                    num_return_sequences=group_size,
                    pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
                )

            comp_seqs = []
            rewards = []
            roll_stats = []
            eos_id = processor.tokenizer.eos_token_id
            pad_id = processor.tokenizer.pad_token_id
            for g in range(group_size):
                cids = gen_out[g, prompt_len:]
                # Trim trailing padding after first EOS
                if pad_id is not None:
                    nz = (cids != pad_id).nonzero(as_tuple=False)
                    if nz.numel() > 0:
                        cids = cids[: nz[-1].item() + 1]
                if cids.numel() == 0:
                    cids = torch.tensor([eos_id], device=model.device, dtype=gen_out.dtype)
                txt = processor.tokenizer.decode(cids, skip_special_tokens=True)
                rew, st = score_rollout(txt, sample["answer"], sample["valid_letters"], cfg["name"])
                comp_seqs.append(cids.unsqueeze(0))
                rewards.append(rew)
                roll_stats.append(st)

            r_mean = sum(rewards) / len(rewards)
            r_std = math.sqrt(sum((r - r_mean) ** 2 for r in rewards) / len(rewards))
            advs = [(r - r_mean) / (r_std + 1e-6) if r_std > 1e-6 else 0.0 for r in rewards]

            # 2. GRPO policy gradient update (1-by-1 rollout accumulation -> tiny VRAM!)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            grad_norm_val = 0.0
            mean_kl_val = 0.0
            if any(abs(a) > 1e-6 for a in advs):
                effective_steps += 1
                pv = inp["pixel_values_videos"]
                vg = inp["video_grid_thw"]
                spg = inp.get("second_per_grid_ts")
                prompt_ids = inp["input_ids"]
                for g in range(group_size):
                    full_ids = torch.cat([prompt_ids, comp_seqs[g]], dim=1)
                    with torch.no_grad(), model.disable_adapter(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        ref_lp = seq_logps(model, full_ids, prompt_len, pv, vg, spg)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pol_lp = seq_logps(model, full_ids, prompt_len, pv, vg, spg)
                    diff = (ref_lp - pol_lp).clamp(-10.0, 10.0)
                    kl = (torch.exp(diff) - diff - 1.0).mean()
                    pg_loss = -(advs[g] * pol_lp.mean()) + cfg["beta"] * kl
                    (pg_loss / group_size).backward()
                    mean_kl_val += float(kl.item()) / group_size
                grad_norm_val = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                optimizer.step()

            if (step_idx + 1) in (1, 10, 20, 30, len(train_samples)):
                wdelta = compute_merged_lora_delta(model)
                step_logs.append(
                    {
                        "step": step_idx + 1,
                        "reward_mean": round(r_mean, 4),
                        "reward_std": round(r_std, 4),
                        "grad_norm": round(grad_norm_val, 5),
                        "mean_kl": round(mean_kl_val, 6),
                        "rollout_non_stat": sum(s["n_non_stat"] for s in roll_stats),
                        "rollout_stat": sum(s["n_stat"] for s in roll_stats),
                        "fp32_max_abs": wdelta["fp32_max_abs"],
                        "post_bf16_save_l2_diff": wdelta["post_bf16_save_l2_diff"],
                        "post_bf16_save_max_abs": wdelta["post_bf16_save_max_abs"],
                    }
                )
                print(
                    f"[{cfg['name']} step {step_idx+1:2d}/{len(train_samples)}] "
                    f"rew={r_mean:+.3f}±{r_std:.3f} grad={grad_norm_val:.4f} "
                    f"bf16_L2={wdelta['post_bf16_save_l2_diff']:.5f} bf16_max={wdelta['post_bf16_save_max_abs']:.6f}",
                    flush=True,
                )

        final_delta = compute_merged_lora_delta(model)
        post_eval = evaluate_model(model, cfg["name"])
        arm_results[cfg["name"]] = {
            "label": cfg["label"],
            "hyperparams": {
                "param_dtype": str(cfg["param_dtype"]),
                "lr": cfg["lr"],
                "beta": cfg["beta"],
                "lora_r": 16,
                "lora_alpha": 32,
                "steps": len(train_samples),
                "group_size": group_size,
                "effective_update_steps": effective_steps,
            },
            "weight_delta": final_delta,
            "step_checkpoints": step_logs,
            "heldout_eval": post_eval,
            "arm_elapsed_sec": round(time.time() - t_arm, 1),
        }

        del model, base, optimizer
        gc.collect()
        torch.cuda.empty_cache()

    report = {
        "experiment": "Constructive Diagnostic GRPO A/B Ablation (Nivel 2B)",
        "modal_profile": "arpagon",
        "base_checkpoint": f"{MCOT_REPO}@{MCOT_REV}/open-o3-mcot-no-vg",
        "split": {
            "n_train": len(train_samples),
            "n_eval_heldout": len(eval_samples),
            "video_overlap": 0,
            "n_frames": n_frames,
            "group_size": group_size,
        },
        "pre_grpo_eval": pre_eval,
        "arms": arm_results,
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }
    out_vol = Path("/vol/grpo_patch_ablation.json")
    out_vol.write_text(json.dumps(report, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[ablation] COMPLETE in {report['total_elapsed_sec']}s", flush=True)
    return report


@app.local_entrypoint()
def main(prepare: bool = False, run: bool = False, steps: int = 42):
    exp = Path(__file__).resolve().parent.parent
    split = json.loads((exp / "outputs" / "grpo_diag_split.json").read_text(encoding="utf-8"))
    if prepare or not run:
        prepare_diag_volume.remote(split["video_filenames"])
    if run:
        res = run_grpo_ablation.remote(split, n_steps=steps)
        out_path = exp / "outputs" / "grpo_patch_ablation.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[local] Saved {out_path}")
