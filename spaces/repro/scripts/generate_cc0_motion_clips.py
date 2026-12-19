#!/usr/bin/env python3
"""Generate 3 lightweight, 100% original CC0 synthetic motion benchmark clips with exact ground-truth trajectories.

Used in the Best Explainer, Best gr.Workflow Space, and Demo Video so all shipped visual media is
100% CC0 open-licensed (never redistributing copyrighted MotionBench raw videos).
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("assets/cc0_clips")
W, H = 640, 360
FPS = 16
DURATION = 3.0
N_FRAMES = int(FPS * DURATION)


def _draw_grid(draw: ImageDraw.ImageDraw):
    for x in range(0, W, 64):
        draw.line([(x, 0), (x, H)], fill=(30, 36, 48), width=1)
    for y in range(0, H, 64):
        draw.line([(0, y), (W, y)], fill=(30, 36, 48), width=1)
    draw.line([(0, H - 48), (W, H - 48)], fill=(58, 68, 86), width=2)


def _encode_mp4(frames_dir: Path, out_mp4: Path):
    cmd = [
        "ffmpeg", "-y", "-framerate", str(FPS),
        "-i", str(frames_dir / "frame_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def make_clip(name: str, question: str, options: list[str], gt_answer: str, gt_motion: dict, render_fn):
    fdir = OUT_DIR / f"_tmp_{name}"
    fdir.mkdir(parents=True, exist_ok=True)
    gt_boxes = []
    for i in range(N_FRAMES):
        t = i / FPS
        img = Image.new("RGB", (W, H), (16, 20, 28))
        draw = ImageDraw.Draw(img)
        _draw_grid(draw)
        box = render_fn(draw, i, t)
        # Timestamp badge top-left
        draw.rectangle([10, 10, 118, 34], fill=(15, 23, 42), outline=(71, 85, 105))
        draw.text((18, 16), f"t = {t:0.2f}s", fill=(226, 232, 240))
        img.save(fdir / f"frame_{i:04d}.png")
        gt_boxes.append({"t": round(t, 2), "box_norm": [round(v, 4) for v in box]})
    mp4 = OUT_DIR / f"{name}.mp4"
    _encode_mp4(fdir, mp4)
    # Clean temporary pngs
    for p in fdir.glob("*.png"):
        p.unlink()
    fdir.rmdir()
    return {
        "id": name,
        "video_file": f"{name}.mp4",
        "question": question,
        "options": options,
        "gt_answer": gt_answer,
        "gt_motion": gt_motion,
        "width": W,
        "height": H,
        "fps": FPS,
        "duration_s": DURATION,
        "gt_track_sample": gt_boxes[::4],
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = []

    # 1. Translating orange sphere West -> East
    def _east(draw, i, t):
        frac = i / (N_FRAMES - 1)
        cx = 70 + frac * (W - 140)
        cy = H * 0.48
        r = 34
        # subtle motion trail
        for k in range(1, 5):
            px = max(70, cx - k * 14)
            draw.ellipse([px - r * 0.7, cy - r * 0.7, px + r * 0.7, cy + r * 0.7], outline=(120, 72, 24), width=2)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(249, 115, 22), outline=(255, 237, 213), width=3)
        return [(cx - r) / W, (cy - r) / H, (cx + r) / W, (cy + r) / H]

    specs.append(
        make_clip(
            "cc0_east_ball",
            "In which direction does the orange ball move across the frame?\nA. Leftward (West)\nB. Rightward (East)\nC. Upward (North)\nD. It stays stationary",
            ["A", "B", "C", "D"],
            "B",
            {"obj": "orange ball", "dir": "E", "speed": "moderate", "scale": "stable"},
            _east,
        )
    )

    # 2. Approaching cyan vehicle/box (3x scale growth)
    def _approach(draw, i, t):
        frac = i / (N_FRAMES - 1)
        cx, cy = W * 0.5, H * 0.52
        hw = 26 + frac * 94
        hh = 18 + frac * 66
        draw.rounded_rectangle([cx - hw, cy - hh, cx + hw, cy + hh], radius=10, fill=(14, 165, 233), outline=(224, 242, 254), width=3)
        draw.ellipse([cx - hw * 0.55, cy - hh * 0.2, cx - hw * 0.25, cy + hh * 0.2], fill=(254, 240, 138))
        draw.ellipse([cx + hw * 0.25, cy - hh * 0.2, cx + hw * 0.55, cy + hh * 0.2], fill=(254, 240, 138))
        return [(cx - hw) / W, (cy - hh) / H, (cx + hw) / W, (cy + hh) / H]

    specs.append(
        make_clip(
            "cc0_approaching_box",
            "How does the blue object move relative to the camera?\nA. Moving away (receding)\nB. Moving toward the camera (approaching)\nC. Moving left to right at constant depth\nD. Completely frozen",
            ["A", "B", "C", "D"],
            "B",
            {"obj": "blue object", "dir": "STAT", "speed": "stationary", "scale": "approaching"},
            _approach,
        )
    )

    # 3. Vertical 3-bounce repetition count
    def _bounce(draw, i, t):
        frac = i / (N_FRAMES - 1)
        cx = W * 0.5
        # 3 complete vertical bounces
        bounce_h = abs(math.sin(frac * 3.0 * math.pi))
        cy = (H - 76) - bounce_h * 190
        r = 28
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(34, 197, 94), outline=(220, 252, 231), width=3)
        return [(cx - r) / W, (cy - r) / H, (cx + r) / W, (cy + r) / H]

    specs.append(
        make_clip(
            "cc0_bounce_3x",
            "How many times does the green ball jump up and return to the ground line?\nA. 1 time\nB. 2 times\nC. 3 times\nD. 5 times",
            ["A", "B", "C", "D"],
            "C",
            {"obj": "green ball", "dir": "N", "speed": "fast", "scale": "stable"},
            _bounce,
        )
    )

    (OUT_DIR / "manifest.json").write_text(json.dumps(specs, indent=2), encoding="utf-8")
    print(f"[cc0] Generated {len(specs)} CC0 test clips in {OUT_DIR}:")
    for s in specs:
        p = OUT_DIR / s["video_file"]
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB) | gt={s['gt_answer']} | motion={s['gt_motion']}")


if __name__ == "__main__":
    main()
