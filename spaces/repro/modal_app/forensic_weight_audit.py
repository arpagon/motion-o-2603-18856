#!/usr/bin/env python3
"""Forensic safetensors weight comparison between Open-o3-Video, Open-o3+MCoT (no-vg), and Open-o3+MCoT (+vg).

Computes exact per-tensor L2 and max-abs differences across all layers without loading into GPU.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import modal

app = modal.App("motion-o-forensic-weight-audit")
vol = modal.Volume.from_name("motion-o-repro-vol", create_if_missing=False)

audit_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "safetensors==0.5.3",
    "torch==2.6.0",
    "numpy==2.2.3",
)


def _open_model_tensors(model_dir: Path):
    from safetensors import safe_open

    single = model_dir / "model.safetensors"
    if single.is_file():
        f = safe_open(str(single), framework="pt", device="cpu")
        return {k: (f, k) for k in f.keys()}, [f]
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        wm = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        handles = {}
        mapping = {}
        for k, shard in wm.items():
            if shard not in handles:
                handles[shard] = safe_open(str(model_dir / shard), framework="pt", device="cpu")
            mapping[k] = (handles[shard], k)
        return mapping, list(handles.values())
    raise FileNotFoundError(f"No safetensors found in {model_dir}")


def _canonical_key(k: str) -> str:
    # Handle transformers v4 vs v5 key prefix differences (e.g. model.language_model.layers vs model.layers, model.visual vs visual)
    k = k.replace("model.language_model.", "model.")
    k = k.replace("model.visual.", "visual.")
    return k


@app.function(image=audit_image, volumes={"/vol": vol}, cpu=8, memory=49152, timeout=900)
def compare_checkpoints() -> dict:
    import torch

    vol.reload()
    paths = {
        "open_o3_video": Path("/vol/models/open-o3-video"),
        "open_o3_mcot_no_vg": Path("/vol/models/motion-o/open-o3-mcot-no-vg"),
        "open_o3_mcot": Path("/vol/models/motion-o/open-o3-mcot"),
    }

    maps = {}
    for name, p in paths.items():
        raw_map, _ = _open_model_tensors(p)
        maps[name] = {_canonical_key(k): (h, orig_k) for k, (h, orig_k) in raw_map.items()}
        print(f"[audit] {name}: {len(raw_map)} tensors (sample keys: {list(raw_map.keys())[:4]})")

    pairs = [
        ("open_o3_video", "open_o3_mcot_no_vg"),
        ("open_o3_video", "open_o3_mcot"),
        ("open_o3_mcot_no_vg", "open_o3_mcot"),
    ]

    results = {}
    for a, b in pairs:
        keys_a = set(maps[a].keys())
        keys_b = set(maps[b].keys())
        common = sorted(keys_a & keys_b)
        only_a = sorted(keys_a - keys_b)
        only_b = sorted(keys_b - keys_a)

        n_identical = 0
        n_changed = 0
        total_diff_sq = 0.0
        total_base_sq = 0.0
        max_abs_overall = 0.0
        top_changes = []
        changed_by_group = defaultdict(int)
        total_by_group = defaultdict(int)

        for ck in common:
            ha, ka = maps[a][ck]
            hb, kb = maps[b][ck]
            ta = ha.get_tensor(ka).float()
            tb = hb.get_tensor(kb).float()
            grp = ck.split(".")[0] + "." + (ck.split(".")[1] if "." in ck else "")
            if ".self_attn." in ck:
                grp = "attn." + ck.split(".self_attn.")[-1].split(".")[0]
            elif ".mlp." in ck:
                grp = "mlp." + ck.split(".mlp.")[-1].split(".")[0]
            elif ck.startswith("visual."):
                grp = "visual"
            total_by_group[grp] += 1

            if ta.shape != tb.shape:
                top_changes.append({"key": ck, "shape_mismatch": [list(ta.shape), list(tb.shape)]})
                n_changed += 1
                continue

            diff = (tb - ta).abs()
            max_d = float(diff.max().item())
            l2_d = float(torch.linalg.vector_norm(diff).item())
            l2_a = float(torch.linalg.vector_norm(ta).item())
            total_diff_sq += l2_d * l2_d
            total_base_sq += l2_a * l2_a
            if max_d > max_abs_overall:
                max_abs_overall = max_d
            if max_d == 0.0:
                n_identical += 1
            else:
                n_changed += 1
                changed_by_group[grp] += 1
                rel = l2_d / max(l2_a, 1e-12)
                top_changes.append({"key": ck, "max_abs": round(max_d, 6), "l2_diff": round(l2_d, 6), "rel_l2": round(rel, 6)})

        top_changes.sort(key=lambda x: x.get("rel_l2", 0.0), reverse=True)
        rel_global = (total_diff_sq ** 0.5) / max(total_base_sq ** 0.5, 1e-12)
        results[f"{a}__vs__{b}"] = {
            "common_keys": len(common),
            "only_a": only_a[:10],
            "only_b": only_b[:10],
            "n_identical": n_identical,
            "n_changed": n_changed,
            "global_l2_diff": round(total_diff_sq ** 0.5, 6),
            "global_rel_l2_diff": round(rel_global, 8),
            "max_abs_diff": round(max_abs_overall, 6),
            "changed_by_group": dict(changed_by_group),
            "total_by_group": dict(total_by_group),
            "top_15_changes": top_changes[:15],
        }
        print(
            f"[audit] {a} vs {b}: common={len(common)} identical={n_identical} changed={n_changed} "
            f"global_rel_l2={rel_global:.6e} max_abs={max_abs_overall:.6f}"
        )

    return results


@app.local_entrypoint()
def main():
    res = compare_checkpoints.remote()
    out = Path("outputs/forensic_weight_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[local] Wrote {out}")
