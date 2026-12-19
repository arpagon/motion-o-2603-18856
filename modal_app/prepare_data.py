#!/usr/bin/env python3
"""Populate Modal Volume `motion-o-repro-vol` with pinned MotionBench DEV videos and Motion-o checkpoints.

Pinned Provenance:
  - Dataset: zai-org/MotionBench @ f099db892172a015c489507c9abe56b036d960ef (2,706 DEV videos / 4,018 QAs)
  - Baseline: marinero4972/Open-o3-Video @ 71ca64289ee1b4ee4cfbe76ea9140af1a5f5bdac
  - MCoT checkpoints: bishoygaloaa/motion-o @ a68127758811e1f572c15cab9c611e90accd5a05
      - open-o3-mcot-no-vg/ (Open-o3 + MCoT without r_ground)
      - open-o3-mcot/       (Open-o3 + MCoT with r_ground)

Usage:
  modal run modal_app/prepare_data.py
  modal run modal_app/prepare_data.py --only-videos
  modal run modal_app/prepare_data.py --only-models
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path

import modal

APP_NAME = "motion-o-repro-prepare"
VOLUME_NAME = "motion-o-repro-vol"

DATASET_REPO = "zai-org/MotionBench"
DATASET_REV = "f099db892172a015c489507c9abe56b036d960ef"

BASELINE_REPO = "marinero4972/Open-o3-Video"
BASELINE_REV = "71ca64289ee1b4ee4cfbe76ea9140af1a5f5bdac"

MCOT_REPO = "bishoygaloaa/motion-o"
MCOT_REV = "a68127758811e1f572c15cab9c611e90accd5a05"

prep_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "huggingface_hub==0.34.4",
        "hf_transfer==0.1.9",
        "hf_xet==1.1.10",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    )
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@app.function(
    image=prep_image,
    volumes={"/vol": vol},
    cpu=8,
    memory=16384,
    timeout=3600,
)
def prepare_motionbench_dev() -> dict:
    import urllib.request
    from hf_xet import PyXetDownloadInfo, download_files
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    ds_root = Path("/vol/datasets/motionbench")
    ds_root.mkdir(parents=True, exist_ok=True)
    vol.reload()

    meta_local = ds_root / "MotionBench" / "video_info.meta.jsonl"
    if not meta_local.is_file() or meta_local.stat().st_size == 0:
        hf_hub_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            revision=DATASET_REV,
            filename="MotionBench/video_info.meta.jsonl",
            local_dir=str(ds_root),
        )
    print(f"[prepare] Metadata ready: {meta_local}")

    # Paginate HF tree API for MotionBench/public-dataset and MotionBench/self-collected (~10 HTTP calls total!)
    by_basename: dict[str, dict] = {}
    for sub in ("MotionBench/public-dataset", "MotionBench/self-collected"):
        next_url = f"https://huggingface.co/api/datasets/{DATASET_REPO}/tree/{DATASET_REV}/{sub}?limit=1000"
        pages = 0
        while next_url:
            req = urllib.request.Request(next_url, headers={"User-Agent": "motion-o-repro/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                rows = json.loads(resp.read().decode("utf-8"))
                link_hdr = resp.headers.get("Link", "")
            pages += 1
            for item in rows:
                if item.get("type") != "file":
                    continue
                rel = item["path"]
                by_basename[os.path.basename(rel)] = {
                    "rel": rel,
                    "size": int(item.get("size", 0)),
                    "xetHash": item.get("xetHash", ""),
                }
            # Parse RFC5988 Link header for rel="next"
            next_url = ""
            for part in link_hdr.split(","):
                if 'rel="next"' in part:
                    start = part.find("<")
                    end = part.find(">")
                    if start != -1 and end != -1:
                        next_url = part[start + 1 : end]
        print(f"[prepare] Indexed {sub} in {pages} tree API pages (running total={len(by_basename)})")

    dev_videos: dict[str, dict] = {}
    dev_qa_count = 0
    cat_counts: dict[str, int] = {}
    missing_in_repo: list[str] = []

    with open(meta_local, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            vname = os.path.basename(row.get("video_path", f"{row.get('key', '')}.mp4"))
            qtype = row.get("question_type", "unknown")
            has_dev_qa = False
            for qa in row.get("qa", []):
                ans = qa.get("answer", "")
                if not ans or str(ans).upper() == "NA":
                    continue
                has_dev_qa = True
                dev_qa_count += 1
                cat_counts[qtype] = cat_counts.get(qtype, 0) + 1
            if has_dev_qa:
                if vname in by_basename:
                    dev_videos[vname] = by_basename[vname]
                else:
                    missing_in_repo.append(vname)

    print(
        f"[prepare] DEV QA count={dev_qa_count}, unique DEV videos={len(dev_videos)}, "
        f"missing_in_repo={len(missing_in_repo)}"
    )
    if missing_in_repo:
        raise RuntimeError(f"Missing {len(missing_in_repo)} DEV videos in HF repo: {missing_in_repo[:10]}")

    # Filter files not yet downloaded with exact size
    to_download: list[dict] = []
    for info in sorted(dev_videos.values(), key=lambda x: x["rel"]):
        target = ds_root / info["rel"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or target.stat().st_size != info["size"]:
            to_download.append(info)

    print(f"[prepare] Need to download {len(to_download)}/{len(dev_videos)} DEV videos via bulk Xet CAS...")

    def _fetch_xet_token() -> tuple[str, str, int]:
        tok_url = f"https://huggingface.co/api/datasets/{DATASET_REPO}/xet-read-token/{DATASET_REV}"
        req = urllib.request.Request(tok_url, headers={"User-Agent": "motion-o-repro/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        return d["casUrl"], d["accessToken"], int(d["exp"])

    if to_download:
        cas_url, access_token, exp = _fetch_xet_token()

        def _refresh() -> tuple[str, int]:
            _, tok, ex = _fetch_xet_token()
            return tok, ex

        chunk_size = 500
        for i in range(0, len(to_download), chunk_size):
            chunk = to_download[i : i + chunk_size]
            dl_infos = [
                PyXetDownloadInfo(
                    destination_path=str((ds_root / item["rel"]).absolute()),
                    hash=item["xetHash"],
                    file_size=item["size"],
                )
                for item in chunk
            ]
            t_c = time.time()
            download_files(
                dl_infos,
                endpoint=cas_url,
                token_info=(access_token, exp),
                token_refresher=_refresh,
                progress_updater=[lambda _b: None for _ in dl_infos],
            )
            vol.commit()
            done = min(i + chunk_size, len(to_download))
            chunk_mb = sum(x["size"] for x in chunk) / 1e6
            print(
                f"[prepare] Xet chunk {done}/{len(to_download)} committed "
                f"({chunk_mb:.1f} MB in {time.time() - t_c:.1f}s, total elapsed={time.time() - t0:.1f}s)"
            )

    # Verify all 2,706 DEV videos exist with exact byte size
    manifest_entries = {}
    verified_bytes = 0
    for vname, info in sorted(dev_videos.items()):
        p = ds_root / info["rel"]
        if not p.is_file() or p.stat().st_size != info["size"]:
            raise RuntimeError(
                f"Post-download verification failed for {p}: got {p.stat().st_size if p.is_file() else -1}, expected {info['size']}"
            )
        verified_bytes += info["size"]
        manifest_entries[vname] = {"relpath": info["rel"], "bytes": info["size"], "xetHash": info["xetHash"]}

    summary = {
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REV,
        "dev_qa_count": dev_qa_count,
        "dev_video_count": len(manifest_entries),
        "missing_video_count": 0,
        "total_video_bytes": verified_bytes,
        "total_video_gb": round(verified_bytes / 1e9, 3),
        "category_counts": cat_counts,
        "meta_sha256": _sha256_file(Path(meta_local)),
        "elapsed_sec": round(time.time() - t0, 1),
    }

    manifest_path = ds_root / "manifest_dev.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "videos": manifest_entries}, f, indent=2)

    vol.commit()
    print(f"[prepare] Committed MotionBench DEV volume: {json.dumps(summary, indent=2)}")
    return summary


@app.function(
    image=prep_image,
    volumes={"/vol": vol},
    cpu=8,
    memory=16384,
    timeout=3600,
)
def prepare_models(include_qwen_motion_o: bool = False) -> dict:
    from huggingface_hub import snapshot_download

    t0 = time.time()
    models_root = Path("/vol/models")
    models_root.mkdir(parents=True, exist_ok=True)

    # 1. Baseline: marinero4972/Open-o3-Video
    baseline_dir = models_root / "open-o3-video"
    print(f"[prepare] Downloading baseline {BASELINE_REPO}@{BASELINE_REV} -> {baseline_dir}")
    snapshot_download(
        repo_id=BASELINE_REPO,
        revision=BASELINE_REV,
        local_dir=str(baseline_dir),
    )
    vol.commit()
    print(f"[prepare] Baseline committed ({time.time() - t0:.1f}s)")

    # 2. Motion-o subfolders: open-o3-mcot + open-o3-mcot-no-vg (+ optional motion-o)
    mcot_dir = models_root / "motion-o"
    patterns = [
        "README.md",
        "open-o3-mcot/*",
        "open-o3-mcot-no-vg/*",
    ]
    if include_qwen_motion_o:
        patterns.append("motion-o/*")

    print(f"[prepare] Downloading MCoT checkpoints {MCOT_REPO}@{MCOT_REV} ({patterns}) -> {mcot_dir}")
    snapshot_download(
        repo_id=MCOT_REPO,
        revision=MCOT_REV,
        allow_patterns=patterns,
        local_dir=str(mcot_dir),
    )
    vol.commit()

    def _dir_size_gb(path: Path) -> float:
        total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
        return round(total / 1e9, 3)

    summary = {
        "baseline": {
            "repo": BASELINE_REPO,
            "revision": BASELINE_REV,
            "path": str(baseline_dir),
            "size_gb": _dir_size_gb(baseline_dir),
            "has_config": (baseline_dir / "config.json").is_file(),
        },
        "open_o3_mcot_no_vg": {
            "repo": MCOT_REPO,
            "revision": MCOT_REV,
            "subfolder": "open-o3-mcot-no-vg",
            "path": str(mcot_dir / "open-o3-mcot-no-vg"),
            "size_gb": _dir_size_gb(mcot_dir / "open-o3-mcot-no-vg"),
            "has_config": (mcot_dir / "open-o3-mcot-no-vg" / "config.json").is_file(),
        },
        "open_o3_mcot": {
            "repo": MCOT_REPO,
            "revision": MCOT_REV,
            "subfolder": "open-o3-mcot",
            "path": str(mcot_dir / "open-o3-mcot"),
            "size_gb": _dir_size_gb(mcot_dir / "open-o3-mcot"),
            "has_config": (mcot_dir / "open-o3-mcot" / "config.json").is_file(),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }

    with open(models_root / "manifest_models.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    vol.commit()
    print(f"[prepare] Committed models manifest: {json.dumps(summary, indent=2)}")
    return summary


@app.local_entrypoint()
def main(only_videos: bool = False, only_models: bool = False, include_qwen_motion_o: bool = False):
    out = {}
    if not only_models and not only_videos:
        # Run video & model downloads in parallel on Modal!
        v_call = prepare_motionbench_dev.spawn()
        m_call = prepare_models.spawn(include_qwen_motion_o=include_qwen_motion_o)
        out["videos"] = v_call.get()
        out["models"] = m_call.get()
    elif only_videos:
        out["videos"] = prepare_motionbench_dev.remote()
    elif only_models:
        out["models"] = prepare_models.remote(include_qwen_motion_o=include_qwen_motion_o)

    local_out = Path("outputs/volume_manifest.json")
    local_out.parent.mkdir(parents=True, exist_ok=True)
    with open(local_out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[local] Wrote {local_out}")
