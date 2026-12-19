#!/usr/bin/env python3
"""Build a Halo-grade ~105s narrated 1080p demo walkthrough from REAL live Playwright captures."""

from __future__ import annotations

import asyncio
import html
import http.server
import json
import os
import shutil
import socketserver
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
BUILD = EXP / "assets" / "demo_build"
BUILD.mkdir(parents=True, exist_ok=True)
VOICE = "en-US-AndrewNeural"

SCENES = [
    (
        "s1_claim",
        "Motion-o claims trajectory-grounded reasoning raises Open-o3 Video on MotionBench dev from forty-five to sixty-three percent—an eighteen-point gain. On Modal serverless H100 and H200 GPUs, we ran a complete, zero-missing audit across all four thousand eighteen questions.",
    ),
    (
        "s2_benchmark",
        "Under the authors' own evaluation script, the Open-o3 Video baseline already scores fifty-eight point three one percent, ahead of both released Motion-o checkpoints at fifty-eight point zero six and fifty-eight point two one percent—a minus zero point one zero point gap. Sixty-four frames, full motion-tag prompting, and native transformers five-point-one-zero without vLLM all confirm thirty out of thirty identical predictions.",
    ),
    (
        "s3_forensics",
        "Why do both Motion-o checkpoints match on ninety-eight point nine percent of questions? Auditing all seven hundred twenty-nine safetensors weights shows only the one hundred twelve attention LoRA projections changed. Supervised fine-tuning shifted weights by L2 three point seven six, while GRPO at learning rate five times ten to the minus seven in bfloat16 moved weights by just six point one times ten to the minus five—one to two bfloat16 rounding steps.",
    ),
    (
        "s4_explainer",
        "Our single-screen explainer lets you scrub real predicted bounding boxes and motion compass vectors on original CC0 clips, then toggle frozen-keyframe motion masking. Across one hundred twenty stratified clips, ninety point two percent of motion tags collapse to stationary, and freezing intermediate frames does not lower accuracy—it rises from fifty to fifty-four point two percent.",
    ),
    (
        "s5_workflow_close",
        "We also packaged the three-arm geometric verifier into a composable Gradio Workflow app, paired with a public twelve-thousand-evaluation dataset and a one-command Modal pipeline. Motion-o's perturbation reward idea remains genuinely promising; our forensic audit pinpoints the exact training and evaluation fixes needed to realize it.",
    ),
]


async def synth_voiceover() -> list[dict]:
    import hashlib
    import edge_tts

    meta = []
    for sid, text in SCENES:
        mp3 = BUILD / f"{sid}.mp3"
        sig_file = BUILD / f"{sid}.sha"
        sig = hashlib.sha256(f"{VOICE}|+11%|{text}".encode()).hexdigest()[:16]
        if not (mp3.is_file() and mp3.stat().st_size > 2000 and sig_file.is_file() and sig_file.read_text().strip() == sig):
            last_err = None
            for attempt in range(1, 6):
                try:
                    comm = edge_tts.Communicate(text, VOICE, rate="+11%")
                    await comm.save(str(mp3))
                    sig_file.write_text(sig, encoding="utf-8")
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    print(f"[tts] {sid} retry {attempt}/5 after error: {exc}", flush=True)
                    await asyncio.sleep(2.5 * attempt)
            if last_err is not None:
                raise last_err
            await asyncio.sleep(1.5)
        dur = float(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(mp3),
                ],
                text=True,
            ).strip()
        )
        meta.append({"id": sid, "mp3": str(mp3), "duration": round(dur, 3), "text": text})
        print(f"[tts] {sid}: {dur:.2f}s", flush=True)
    (BUILD / "voiceover_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[tts] Total voiceover: {sum(x['duration'] for x in meta):.2f}s", flush=True)
    return meta


def build_terminal_and_closing_html(out_dir: Path) -> tuple[Path, Path]:
    """Generate clean, real-output HTML cards for the falsify_claim.py terminal & constructive closing slide."""
    falsify_out = subprocess.check_output(
        [
            "python3",
            str(EXP / "scripts" / "falsify_claim.py"),
            "--results",
            str(EXP / "results.json"),
            "--weight-audit",
            str(EXP / "outputs" / "forensic_weight_audit.json"),
        ],
        cwd=str(EXP),
        text=True,
    )
    term_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box}} body{{margin:0;background:#070b14;color:#f8fafc;font-family:-apple-system,BlinkMacSystemFont,'Inter',sans-serif;width:1600px;height:900px;padding:36px 46px;display:flex;flex-direction:column;gap:22px}}
.hdr{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:16px}}
.pill{{background:rgba(248,113,113,.16);color:#f87171;font-weight:800;font-size:13px;padding:6px 14px;border-radius:999px;letter-spacing:.06em;text-transform:uppercase}}
h1{{margin:0;font-size:30px;letter-spacing:-.02em}}
.grid{{display:grid;grid-template-columns:1fr 1.15fr;gap:26px;flex:1;min-height:0}}
.card{{background:#0f172a;border:1px solid #1e293b;border-radius:16px;padding:24px 26px;display:flex;flex-direction:column;gap:16px}}
.ctitle{{font-size:16px;font-weight:750;color:#e2e8f0;display:flex;justify-content:space-between;align-items:center}}
.bar-row{{display:flex;flex-direction:column;gap:6px}}
.bar-lbl{{display:flex;justify-content:space-between;font-size:14px;color:#cbd5e1}}
.track{{height:16px;background:#1e293b;border-radius:999px;overflow:hidden}}
.fill{{height:100%;border-radius:999px}}
.kpi-row{{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:4px}}
.kpi{{background:#0b1120;border:1px solid #1e293b;border-radius:12px;padding:14px 16px}}
.kpi .l{{font-size:12px;color:#94a3b8;text-transform:uppercase;font-weight:700}}
.kpi .v{{font-size:24px;font-weight:800;margin-top:4px;color:#38bdf8}}
.term{{background:#050810;border:1px solid #1f2937;border-radius:14px;overflow:hidden;display:flex;flex-direction:column;flex:1}}
.tbar{{background:#111827;padding:10px 16px;display:flex;align-items:center;gap:8px;border-bottom:1px solid #1f2937;font-size:13px;color:#94a3b8;font-family:ui-monospace,monospace}}
.dot{{width:11px;height:11px;border-radius:50%}}
pre{{margin:0;padding:18px 20px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:14px;line-height:1.5;color:#e2e8f0;white-space:pre-wrap;overflow:hidden}}
.hi{{color:#f87171;font-weight:700}} .ok{{color:#4ade80;font-weight:700}} .cmd{{color:#38bdf8}}
</style></head><body>
<div class="hdr">
  <div><h1>Root-Cause Forensics: 729-Tensor Safetensors Weight Audit</h1></div>
  <span class="pill">Standalone Proof · scripts/falsify_claim.py</span>
</div>
<div class="grid">
  <div class="card">
    <div class="ctitle"><span>Weight Movement Across All 729 Tensors</span><span style="color:#fbbf24;font-size:13px">112 LoRA Attn Changed · 617 Bit-Identical</span></div>
    <div class="bar-row">
      <div class="bar-lbl"><b>SFT + GRPO (Base → +MCoT no-vg)</b><span>L2 = 3.7580 · max |Δw| = 0.004272</span></div>
      <div class="track"><div class="fill" style="width:100%;background:#f59e0b"></div></div>
    </div>
    <div class="bar-row">
      <div class="bar-lbl"><b>SFT + GRPO (Base → +MCoT +vg)</b><span>L2 = 3.7580 · max |Δw| = 0.004272</span></div>
      <div class="track"><div class="fill" style="width:100%;background:#38bdf8"></div></div>
    </div>
    <div class="bar-row">
      <div class="bar-lbl"><b style="color:#f87171">GRPO r_ground Delta (no-vg → +vg)</b><span style="color:#f87171"><b>L2 = 0.0586 · max |Δw| = 0.000061</b></span></div>
      <div class="track"><div class="fill" style="width:1.8%;background:#f87171"></div></div>
    </div>
    <div class="kpi-row">
      <div class="kpi"><div class="l">GRPO Weight Delta Scale</div><div class="v" style="color:#f87171">~1–2 BF16 ULPs</div><div style="font-size:12.5px;color:#94a3b8;margin-top:4px">64× smaller than SFT (rel_L2 = 2.72e-5)</div></div>
      <div class="kpi"><div class="l">Author Launch Hyperparams</div><div class="v">lr = 5e-7</div><div style="font-size:12.5px;color:#94a3b8;margin-top:4px">LoRA r=16 · beta=0.04 · BF16 · 600–1k steps</div></div>
      <div class="kpi"><div class="l">+vg vs no-vg Agreement</div><div class="v">98.90%</div><div style="font-size:12.5px;color:#94a3b8;margin-top:4px">3,974 / 4,018 identical preds (p = 0.405)</div></div>
      <div class="kpi"><div class="l">Native transformers==5.1.0</div><div class="v" style="color:#4ade80">30 / 30 Match</div><div style="font-size:12.5px;color:#94a3b8;margin-top:4px">Zero vLLM; mrope_section=[16,24,24] active</div></div>
    </div>
  </div>
  <div class="term">
    <div class="tbar"><span class="dot" style="background:#ef4444"></span><span class="dot" style="background:#f59e0b"></span><span class="dot" style="background:#22c55e"></span><span style="margin-left:8px">modal-repro · python3 scripts/falsify_claim.py</span></div>
    <pre><span class="cmd">$ python3 scripts/falsify_claim.py --results results.json --weight-audit outputs/forensic_weight_audit.json</span>

{html.escape(falsify_out.strip()).replace("FALSIFIED", '<span class="hi">FALSIFIED</span>').replace("TRIGGERED", '<span class="hi">TRIGGERED</span>')}</pre>
  </div>
</div>
</body></html>"""
    term_path = out_dir / "scene3_forensics_term.html"
    term_path.write_text(term_html, encoding="utf-8")

    close_html = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
*{box-sizing:border-box} body{margin:0;background:radial-gradient(circle at 20% 20%,#111c34,#060912 72%);color:#f8fafc;font-family:-apple-system,BlinkMacSystemFont,'Inter',sans-serif;width:1600px;height:900px;padding:54px 68px;display:flex;flex-direction:column;justify-content:space-between}
.top{display:flex;justify-content:space-between;align-items:center}
.badge{background:rgba(56,189,248,.14);color:#38bdf8;border:1px solid rgba(56,189,248,.35);padding:7px 16px;border-radius:999px;font-weight:750;font-size:13px;letter-spacing:.05em;text-transform:uppercase}
h1{margin:16px 0 10px;font-size:44px;letter-spacing:-.03em;line-height:1.12;max-width:1180px}
.sub{font-size:20px;color:#94a3b8;max-width:1100px;line-height:1.5;margin:0}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:28px;margin-top:24px}
.panel{background:rgba(15,23,42,.82);border:1px solid #1e293b;border-radius:18px;padding:26px 28px}
.panel h2{margin:0 0 14px;font-size:18px;text-transform:uppercase;letter-spacing:.05em;color:#38bdf8}
.item{display:flex;gap:14px;align-items:flex-start;margin:13px 0;font-size:17px;line-height:1.45;color:#e2e8f0}
.tag{font-family:ui-monospace,monospace;font-size:13px;font-weight:700;padding:4px 10px;border-radius:7px;background:#1e293b;color:#4ade80;white-space:nowrap}
.fix{background:rgba(251,191,36,.15);color:#fbbf24}
.foot{display:flex;justify-content:space-between;align-items:center;border-top:1px solid #1e293b;padding-top:18px;font-size:15px;color:#94a3b8}
</style></head><body>
<div>
  <div class="top">
    <span class="badge">NeurIPS 2026 ML Intern Reproductions · Modal Serverless Audit</span>
    <span style="font-family:ui-monospace,monospace;color:#94a3b8;font-size:15px">arXiv:2603.18856v2 · Motion-o</span>
  </div>
  <h1>Rigorous Falsification, Constructive Path Forward</h1>
  <p class="sub">All code, pinned Modal containers, 12,054 paired MotionBench DEV evaluations, and 729-tensor weight forensics are open and one-command reproducible.</p>
  <div class="cols">
    <div class="panel">
      <h2>Public Hugging Face Artifacts</h2>
      <div class="item"><span class="tag">REPRO</span><span><b>Modal Reproduction Space</b> — <code>./run.sh --full</code>, <code>falsify_claim.py</code>, <code>results.json</code>, full raw logs</span></div>
      <div class="item"><span class="tag">EXPLAINER</span><span><b>Single-Screen Interactive Explainer</b> — CC0 probes, motion-masking toggle, 729-tensor audit</span></div>
      <div class="item"><span class="tag">WORKFLOW</span><span><b>Gradio 6.33 <code>gr.Workflow</code> App</b> — 7-node 3-arm geometric trajectory &amp; grounding verifier</span></div>
      <div class="item"><span class="tag">DATASET</span><span><b>Open Artifact Dataset</b> — 12,054 paired DEV predictions + 720 MCoT/masked traces + raw agent log</span></div>
    </div>
    <div class="panel">
      <h2 style="color:#fbbf24">Actionable Engineering Fixes for Future MCoT Runs</h2>
      <div class="item"><span class="tag fix">FIX 1</span><span><b>Escaping BF16 GRPO Stagnation</b> — Use FP32 master weights or 10×–20× higher LoRA LR (<code>5e-6</code>–<code>1e-5</code>) with lower KL <code>beta</code></span></div>
      <div class="item"><span class="tag fix">FIX 2</span><span><b>Preventing STAT Collapse</b> — Balance non-<code>STAT</code> motion supervision and penalize copied static bounding boxes</span></div>
      <div class="item"><span class="tag fix">FIX 3</span><span><b>Matched-Harness Evaluation</b> — Report baseline &amp; fine-tuned checkpoints under identical frame budget &amp; parser</span></div>
    </div>
  </div>
</div>
<div class="foot">
  <span>Reproduced on Modal 6× H100/H200 (20.6 min wall-clock · 0 missing videos · 0 decode errors)</span>
  <span>Thank you to Bishoy Galoaa, Shayda Moezzi, Xiangyu Bai &amp; Sarah Ostadabbas for releasing open checkpoints.</span>
</div>
</body></html>"""
    close_path = out_dir / "scene5_closing.html"
    close_path.write_text(close_html, encoding="utf-8")
    return term_path, close_path


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def start_static(directory: Path, port: int):
    handler = lambda *a, **kw: QuietHandler(*a, directory=str(directory), **kw)
    httpd = socketserver.TCPServer(("127.0.0.1", port), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def record_all_scenes(vo_meta: list[dict]) -> list[tuple[str, Path, float]]:
    from playwright.sync_api import sync_playwright

    durs = {x["id"]: x["duration"] + 0.7 for x in vo_meta}
    term_html, close_html = build_terminal_and_closing_html(BUILD)

    repro_srv = start_static(EXP / "spaces" / "repro", 18801)
    expl_srv = start_static(EXP / "spaces" / "explainer", 18802)
    build_srv = start_static(BUILD, 18804)

    # Start Gradio 6.33 workflow
    env = os.environ.copy()
    env["GRADIO_SERVER_PORT"] = "18803"
    env["GRADIO_SERVER_NAME"] = "127.0.0.1"
    wf_proc = subprocess.Popen(
        ["uv", "run", "--with", "gradio==6.33.0", "--with", "pillow", "python3", "app.py"],
        cwd=str(EXP / "spaces" / "workflow"),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    for _ in range(50):
        try:
            with urllib.request.urlopen("http://127.0.0.1:18803/", timeout=1.0) as r:
                if r.status == 200:
                    break
        except Exception:
            pass
        time.sleep(0.4)

    vids: list[tuple[str, Path, float]] = []
    VP = {"width": 1600, "height": 900}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path="/usr/bin/google-chrome")

        def make_ctx(name: str):
            vdir = BUILD / f"raw_{name}"
            if vdir.exists():
                shutil.rmtree(vdir)
            vdir.mkdir(parents=True)
            ctx = browser.new_context(
                viewport=VP,
                color_scheme="dark",
                record_video_dir=str(vdir),
                record_video_size=VP,
            )
            return ctx, vdir

        def finish_ctx(ctx, page, name: str, target_dur: float):
            vpath = Path(page.video.path())
            ctx.close()
            dst = BUILD / f"{name}_raw.webm"
            shutil.copy2(vpath, dst)
            vids.append((name, dst, target_dur))
            print(f"[rec] {name} -> {dst.name} (target {target_dur:.2f}s)", flush=True)

        def has_raw(name: str) -> Path | None:
            p = BUILD / f"{name}_raw.webm"
            return p if (p.is_file() and p.stat().st_size > 20_000) else None

        # SCENE 1: Repro Space hero + KPI + Table 2 smooth scroll
        if (p1 := has_raw("s1_claim")) is not None:
            vids.append(("s1_claim", p1, durs["s1_claim"]))
        else:
            ctx, _ = make_ctx("s1_claim")
            pg = ctx.new_page()
            pg.goto("http://127.0.0.1:18801/index.html", wait_until="networkidle")
            pg.wait_for_timeout(4500)
            for y in range(0, 560, 14):
                pg.evaluate(f"window.scrollTo(0, {y})")
                pg.wait_for_timeout(65)
            remain = max(2000, int((durs["s1_claim"] - 7.5) * 1000))
            pg.wait_for_timeout(remain)
            finish_ctx(ctx, pg, "s1_claim", durs["s1_claim"])

        # SCENE 2: Explainer Tab 2 (Full 4,018 Benchmark + 4-Protocol Confounders, Dark -> brief Light -> Dark)
        if (p2 := has_raw("s2_benchmark")) is not None:
            vids.append(("s2_benchmark", p2, durs["s2_benchmark"]))
        else:
            ctx, _ = make_ctx("s2_benchmark")
            pg = ctx.new_page()
            pg.goto("http://127.0.0.1:18802/index.html", wait_until="networkidle")
            pg.locator("button", has_text="4,018").first.click()
            pg.wait_for_timeout(12000)
            pg.emulate_media(color_scheme="light")
            pg.wait_for_timeout(4500)
            pg.emulate_media(color_scheme="dark")
            remain = max(2000, int((durs["s2_benchmark"] - 16.8) * 1000))
            pg.wait_for_timeout(remain)
            finish_ctx(ctx, pg, "s2_benchmark", durs["s2_benchmark"])

        # SCENE 3: Root-Cause Forensics (729-tensor bar visual + real falsify_claim.py terminal)
        if (p3 := has_raw("s3_forensics")) is not None:
            vids.append(("s3_forensics", p3, durs["s3_forensics"]))
        else:
            ctx, _ = make_ctx("s3_forensics")
            pg = ctx.new_page()
            pg.goto("http://127.0.0.1:18804/scene3_forensics_term.html", wait_until="networkidle")
            pg.wait_for_timeout(int((durs["s3_forensics"] + 1.0) * 1000))
            finish_ctx(ctx, pg, "s3_forensics", durs["s3_forensics"])

        # SCENE 4: LIVE Interactive Explainer (Play East Ball -> Motion-Masked -> Approach Box -> Action Order STAT)
        if (p4 := has_raw("s4_explainer")) is not None:
            vids.append(("s4_explainer", p4, durs["s4_explainer"]))
        else:
            ctx, _ = make_ctx("s4_explainer")
            pg = ctx.new_page()
            pg.goto("http://127.0.0.1:18802/index.html", wait_until="networkidle")
            pg.wait_for_timeout(1200)
            pg.locator("#play-btn").click()
            pg.wait_for_timeout(5200)
            pg.locator("button", has_text="Motion-Masked").first.click()
            pg.wait_for_timeout(4800)
            pg.locator("button", has_text="Real Video").first.click()
            pg.wait_for_timeout(400)
            pg.locator("button", has_text="Approach Box").first.click()
            pg.wait_for_timeout(600)
            pg.locator("#play-btn").click()
            pg.wait_for_timeout(4500)
            pg.locator("button", has_text="Action Order").first.click()
            pg.wait_for_timeout(4000)
            pg.locator("button", has_text="Camera Motion").first.click()
            remain = max(2500, int((durs["s4_explainer"] - 20.5) * 1000))
            pg.wait_for_timeout(remain)
            finish_ctx(ctx, pg, "s4_explainer", durs["s4_explainer"])

        # SCENE 5: LIVE Gradio 6.33 gr.Workflow (DAG canvas -> App Run -> Constructive Closing Slide)
        ctx, _ = make_ctx("s5_workflow_close")
        pg = ctx.new_page()
        pg.goto("http://127.0.0.1:18803/", wait_until="networkidle")
        pg.wait_for_timeout(900)
        # Switch to Workflow DAG first!
        pg.locator("button:visible", has_text="Workflow").first.click()
        pg.wait_for_timeout(4800)
        # Switch to App and click the visible Run button!
        pg.locator("button:visible", has_text="App").first.click()
        pg.wait_for_timeout(700)
        pg.locator("button:visible", has_text="Run").first.click()
        pg.wait_for_timeout(4200)
        pg.evaluate("window.scrollTo(0, 260)")
        pg.wait_for_timeout(2400)
        pg.goto("http://127.0.0.1:18804/scene5_closing.html", wait_until="networkidle")
        remain = max(6200, int((durs["s5_workflow_close"] - 13.0) * 1000))
        pg.wait_for_timeout(remain)
        finish_ctx(ctx, pg, "s5_workflow_close", durs["s5_workflow_close"])

        browser.close()

    repro_srv.shutdown()
    expl_srv.shutdown()
    build_srv.shutdown()
    wf_proc.terminate()
    try:
        wf_proc.wait(timeout=5)
    except Exception:
        wf_proc.kill()
    return vids


def master_video(vo_meta: list[dict], vids: list[tuple[str, Path, float]]) -> Path:
    """Normalize each scene to exact duration at 1920x1080@30fps, mix voiceover + subtle ambient pad, master MP4."""
    norm_clips = []
    chap_labels = [
        "01 · THE CLAIM & 4,018-QUESTION MODAL AUDIT",
        "02 · BENCHMARK RESULTS & CONFOUNDER ELIMINATION",
        "03 · 729-TENSOR WEIGHT FORENSICS & FALSIFICATION",
        "04 · INTERACTIVE EXPLAINER & STAT TAG COLLAPSE",
        "05 · GRADIO WORKFLOW & CONSTRUCTIVE FIXES",
    ]
    for idx, (vo, (name, raw_webm, target_dur)) in enumerate(zip(vo_meta, vids)):
        seg_mp4 = BUILD / f"{name}_norm.mp4"
        # Trim the initial 0.5s navigation flash if present, hold last frame cleanly if short, scale to 1920x1080@30
        raw_dur = float(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(raw_webm),
                ],
                text=True,
            ).strip()
        )
        start_ss = 0.6 if raw_dur > target_dur + 0.8 else 0.0
        # Pad end if needed with tpad clone
        vf = (
            "scale=1920:1080:flags=lanczos,fps=30,"
            "tpad=stop_mode=clone:stop_duration=4,"
            "format=yuv420p"
        )
        # Pad audio with 0.35s leading + 0.35s trailing silence to match target_dur
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{start_ss:.2f}",
                "-i",
                str(raw_webm),
                "-i",
                str(vo["mp3"]),
                "-filter_complex",
                f"[0:v]{vf}[v];[1:a]adelay=300|300,apad,atrim=0:{target_dur:.3f},afade=t=in:st=0:d=0.05,afade=t=out:st={target_dur-0.08:.3f}:d=0.08[a]",
                "-map",
                "[v]",
                "-map",
                "[a]",
                "-t",
                f"{target_dur:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(seg_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        norm_clips.append((seg_mp4, target_dur))
        print(f"[norm] {name} -> {target_dur:.2f}s ({chap_labels[idx]})", flush=True)

    # Concatenate with smooth 0.4s video xfade & audio acrossfade
    xf = 0.40
    cmd = ["ffmpeg", "-y"]
    for p, _ in norm_clips:
        cmd += ["-i", str(p)]

    n = len(norm_clips)
    v_filters = []
    a_filters = []
    cur_v = "[0:v]"
    cur_a = "[0:a]"
    offset = norm_clips[0][1] - xf
    for i in range(1, n):
        nxt_v = f"[{i}:v]"
        nxt_a = f"[{i}:a]"
        out_v = f"[v{i}]" if i < n - 1 else "[vcat]"
        out_a = f"[a{i}]" if i < n - 1 else "[acat]"
        v_filters.append(f"{cur_v}{nxt_v}xfade=transition=fade:duration={xf:.2f}:offset={offset:.3f}{out_v}")
        a_filters.append(f"{cur_a}{nxt_a}acrossfade=d={xf:.2f}:c1=tri:c2=tri{out_a}")
        cur_v, cur_a = out_v, out_a
        offset += norm_clips[i][1] - xf

    total_dur = sum(d for _, d in norm_clips) - xf * (n - 1)

    # Generate subtle, warm, copyright-free ambient synth pad (Cmaj9 gentle drone, low-passed at 420Hz, -27dB)
    pad_expr = (
        "0.24*sin(2*PI*130.81*t)+0.20*sin(2*PI*196.00*t)+"
        "0.18*sin(2*PI*246.94*t)+0.16*sin(2*PI*293.66*t)+"
        "0.12*sin(2*PI*329.63*t)*(0.6+0.4*sin(2*PI*0.08*t))"
    )
    pad_filter = (
        f"aevalsrc='{pad_expr}|{pad_expr}':s=48000:d={total_dur:.3f},"
        f"lowpass=f=420,volume=-27dB,"
        f"afade=t=in:st=0:d=2.0,afade=t=out:st={total_dur-2.5:.3f}:d=2.5[bgm]"
    )
    mix_filter = (
        f"[acat]loudnorm=I=-16:TP=-1.5:LRA=11[vo];"
        f"[vo][bgm]amix=inputs=2:duration=first:dropout_transition=2,alimiter=limit=0.95[aout];"
        f"[vcat]fade=t=in:st=0:d=0.45,fade=t=out:st={total_dur-0.7:.3f}:d=0.7[vout]"
    )

    fc = ";".join(v_filters + a_filters + [pad_filter, mix_filter])
    out_mp4 = EXP / "assets" / "motion_o_repro_demo.mp4"
    cmd += [
        "-filter_complex",
        fc,
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    # Also copy into spaces/repro/demo_walkthrough.mp4 so index.html auto-embeds it!
    shutil.copy2(out_mp4, EXP / "spaces" / "repro" / "demo_walkthrough.mp4")
    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[master] Wrote {out_mp4} ({mb:.2f} MB, {total_dur:.1f}s)", flush=True)
    return out_mp4


def main():
    vo_meta = asyncio.run(synth_voiceover())
    vids = record_all_scenes(vo_meta)
    out = master_video(vo_meta, vids)
    # Extract 3 keyframe thumbnails from the mastered MP4 so we can visually verify zero glitches!
    for sec in (3, 48, 82, 105):
        thumb = BUILD / f"verify_frame_{sec}s.png"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", str(sec), "-i", str(out), "-frames:v", "1", str(thumb)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


if __name__ == "__main__":
    main()
