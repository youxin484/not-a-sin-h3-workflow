#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""End-to-end ComfyUI MiniMax-H3 Ref2VA 2-Pass + Dual-Guide Closed-Loop Runner (RTX 3060 12GB verified).

Pipeline per character:
  1. Upload <Picture 1> (hard-edge cel 3-view sheet), <Picture 2> (solid color card), <Video 1> (640x352 Seg A/B).
  2. Pass 1 Seg A (864x480, 107f, 4-step Turbo, denoise=1.0, LoRA=1.0) -> extract 8-frame QA sheet + A_tail5 + A_frame0.
  3. Pass 1 Seg B (864x480, 124f, dual MiniMaxH3AddGuide: A[102..106]@0 & A[0]@-1) -> 8-frame QA sheet + seam/loop PSNR.
  4. Pass 2 Seg A (VAEEncodeTiled -> MiniMaxH3LatentUpscaleWithModel 1280x704 -> 3-step, denoise=0.38, LoRA=0.85).
  5. Pass 2 Seg B (same 1280x704 2-pass using HD A_pass2 anchors for dual MiniMaxH3AddGuide) -> seam/loop PSNR report.
  6. Call POST /free (unload_models=True, free_memory=True) after every pass to keep 12GB VRAM clean.
  7. Stitch A_hd[0:102] + B_hd[0:120] -> exact 222 unique frames lossless/CRF-12 intermediate MP4.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
FFMPEG = shutil.which("ffmpeg") or os.environ.get("FFMPEG_PATH", "ffmpeg")


def http_json(url, payload=None, method=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method=method or ("POST" if data else "GET"),
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def free_vram(server):
    try:
        http_json(f"{server}/free", {"unload_models": True, "free_memory": True})
        print("[VRAM] POST /free OK")
    except Exception as e:
        print(f"[VRAM] /free warning: {e}")


def upload_to_comfy(server, filepath, overwrite=True):
    """Upload an image or video into ComfyUI's input/ directory via /upload/image."""
    boundary = "----NotASinH3Boundary"
    fname = os.path.basename(filepath)
    raw = open(filepath, "rb").read()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{fname}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8") + raw + (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\n'
        f"{'true' if overwrite else 'false'}\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{server}/upload/image", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return res["name"]


def submit_and_wait(server, graph, poll_sec=5):
    res = http_json(f"{server}/prompt", {"prompt": graph})
    pid = res["prompt_id"]
    print(f"[ComfyUI] Queued prompt_id={pid}")
    t0 = time.time()
    while True:
        time.sleep(poll_sec)
        hist = http_json(f"{server}/history/{pid}")
        if pid in hist:
            entry = hist[pid]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI node error on {pid}: {status}")
            print(f"[ComfyUI] Done {pid} in {time.time() - t0:.1f}s")
            return entry


def download_output_video(server, hist_entry, dst_path):
    outputs = hist_entry.get("outputs", {})
    for _, node_out in outputs.items():
        for key in ("gifs", "videos"):
            items = node_out.get(key) or []
            if items:
                it = items[0]
                qs = urllib.parse.urlencode({
                    "filename": it["filename"],
                    "subfolder": it.get("subfolder", ""),
                    "type": it.get("type", "output"),
                })
                os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
                urllib.request.urlretrieve(f"{server}/view?{qs}", dst_path)
                return dst_path
    raise RuntimeError(f"No video output found in history: {outputs.keys()}")


def read_frames(mp4_path):
    cap = cv2.VideoCapture(mp4_path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames


def write_frames_mp4(frames, out_path, fps=24, crf=12):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    h, w = frames[0].shape[:2]
    cmd = [
        FFMPEG, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p", "-r", str(fps),
        out_path
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames:
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {out_path}")


def save_8frame_qa(frames, out_jpg):
    idxs = np.linspace(0, len(frames) - 1, 8).round().astype(int)
    tiles = [Image.fromarray(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)).resize((480, 270), Image.LANCZOS) for i in idxs]
    sheet = Image.new("RGB", (480 * 4, 270 * 2))
    for k, im in enumerate(tiles):
        sheet.paste(im, ((k % 4) * 480, (k // 4) * 270))
    sheet.save(out_jpg, quality=90)


def psnr(a_bgr, b_bgr):
    mse = float(np.mean((a_bgr.astype(np.float32) - b_bgr.astype(np.float32)) ** 2))
    return 99.0 if mse < 1e-6 else 10.0 * math.log10((255.0 ** 2) / mse)


def extract_a_guides(a_frames, work_dir, tag):
    tail5_mp4 = os.path.join(work_dir, f"guide_A_tail5_{tag}.mp4")
    frame0_png = os.path.join(work_dir, f"guide_A_frame0_{tag}.png")
    write_frames_mp4(a_frames[102:107], tail5_mp4, fps=24, crf=10)
    Image.fromarray(cv2.cvtColor(a_frames[0], cv2.COLOR_BGR2RGB)).save(frame0_png)
    return tail5_mp4, frame0_png


def main():
    ap = argparse.ArgumentParser(description="Run 2-pass MiniMax-H3 Ref2VA closed-loop dance generation.")
    ap.add_argument("--server", default="http://127.0.0.1:8188", help="ComfyUI server URL.")
    ap.add_argument("--char-name", required=True, help="Character ID for output filenames.")
    ap.add_argument("--char-sheet", required=True, help="<Picture 1> Hard-edge cel 3-view character sheet PNG.")
    ap.add_argument("--color-card", required=True, help="<Picture 2> High-saturation solid color card PNG.")
    ap.add_argument("--ref-a", required=True, help="ref_segA_640x352_107f.mp4")
    ap.add_argument("--ref-b", required=True, help="ref_segB_640x352_124f.mp4")
    ap.add_argument("--seed-a", type=int, default=42)
    ap.add_argument("--seed-b", type=int, default=42)
    ap.add_argument("--pass1-only", action="store_true", help="Stop after Pass 1 + 8-frame QA sheet for seed review.")
    ap.add_argument("--out-dir", default="work/runs")
    args = ap.parse_args()

    run_dir = os.path.join(args.out_dir, args.char_name)
    os.makedirs(run_dir, exist_ok=True)

    # Upload shared inputs
    up_char = upload_to_comfy(args.server, args.char_sheet)
    up_card = upload_to_comfy(args.server, args.color_card)
    up_ref_a = upload_to_comfy(args.server, args.ref_a)
    up_ref_b = upload_to_comfy(args.server, args.ref_b)

    # ---- PASS 1 SEG A (864x480, 107f) ----
    g1a = json.load(open(REPO / "workflows" / "pass1_segA_864x480_api.json", encoding="utf-8"))
    g1a["10"]["inputs"]["image"] = up_char
    g1a["11"]["inputs"]["image"] = up_card
    g1a["12"]["inputs"]["video"] = up_ref_a
    g1a["30"]["inputs"]["noise_seed"] = args.seed_a
    g1a["37"]["inputs"]["filename_prefix"] = f"{args.char_name}_p1_segA"
    p1_a_mp4 = download_output_video(args.server, submit_and_wait(args.server, g1a), os.path.join(run_dir, "p1_segA.mp4"))
    free_vram(args.server)
    p1_a_frames = read_frames(p1_a_mp4)
    save_8frame_qa(p1_a_frames, os.path.join(run_dir, "p1_segA_qa8.jpg"))

    # ---- PASS 1 SEG B (864x480, 124f, dual guide) ----
    t5_p1, f0_p1 = extract_a_guides(p1_a_frames, run_dir, "864x480")
    g1b = json.load(open(REPO / "workflows" / "pass1_segB_dual_guide_api.json", encoding="utf-8"))
    g1b["10"]["inputs"]["image"] = up_char
    g1b["11"]["inputs"]["image"] = up_card
    g1b["12"]["inputs"]["video"] = up_ref_b
    g1b["13"]["inputs"]["video"] = upload_to_comfy(args.server, t5_p1)
    g1b["14"]["inputs"]["image"] = upload_to_comfy(args.server, f0_p1)
    g1b["30"]["inputs"]["noise_seed"] = args.seed_b
    g1b["37"]["inputs"]["filename_prefix"] = f"{args.char_name}_p1_segB"
    p1_b_mp4 = download_output_video(args.server, submit_and_wait(args.server, g1b), os.path.join(run_dir, "p1_segB.mp4"))
    free_vram(args.server)
    p1_b_frames = read_frames(p1_b_mp4)
    save_8frame_qa(p1_b_frames, os.path.join(run_dir, "p1_segB_qa8.jpg"))

    print(f"[Pass 1 QA] seam PSNR={psnr(p1_a_frames[102], p1_b_frames[0]):.2f} dB | loop PSNR={psnr(p1_a_frames[0], p1_b_frames[120]):.2f} dB")
    if args.pass1_only:
        print(f"Pass 1 complete. Inspect {run_dir}/p1_seg*_qa8.jpg before running Pass 2.")
        return

    # ---- PASS 2 SEG A (1280x704, 3-step, denoise=0.38) ----
    g2a = json.load(open(REPO / "workflows" / "pass2_segA_upscale_1280x704_api.json", encoding="utf-8"))
    g2a["10"]["inputs"]["image"] = up_char
    g2a["11"]["inputs"]["image"] = up_card
    g2a["12"]["inputs"]["video"] = up_ref_a
    g2a["15"]["inputs"]["video"] = upload_to_comfy(args.server, p1_a_mp4)
    g2a["30"]["inputs"]["noise_seed"] = args.seed_a
    g2a["37"]["inputs"]["filename_prefix"] = f"{args.char_name}_p2_segA"
    p2_a_mp4 = download_output_video(args.server, submit_and_wait(args.server, g2a), os.path.join(run_dir, "p2_segA_1280x704.mp4"))
    free_vram(args.server)
    p2_a_frames = read_frames(p2_a_mp4)

    # ---- PASS 2 SEG B (1280x704, HD A anchors dual guide) ----
    t5_p2, f0_p2 = extract_a_guides(p2_a_frames, run_dir, "1280x704")
    g2b = json.load(open(REPO / "workflows" / "pass2_segB_upscale_1280x704_api.json", encoding="utf-8"))
    g2b["10"]["inputs"]["image"] = up_char
    g2b["11"]["inputs"]["image"] = up_card
    g2b["12"]["inputs"]["video"] = up_ref_b
    g2b["15"]["inputs"]["video"] = upload_to_comfy(args.server, p1_b_mp4)
    g2b["13"]["inputs"]["video"] = upload_to_comfy(args.server, t5_p2)
    g2b["14"]["inputs"]["image"] = upload_to_comfy(args.server, f0_p2)
    g2b["30"]["inputs"]["noise_seed"] = args.seed_b
    g2b["37"]["inputs"]["filename_prefix"] = f"{args.char_name}_p2_segB"
    p2_b_mp4 = download_output_video(args.server, submit_and_wait(args.server, g2b), os.path.join(run_dir, "p2_segB_1280x704.mp4"))
    free_vram(args.server)
    p2_b_frames = read_frames(p2_b_mp4)

    seam_db = psnr(p2_a_frames[102], p2_b_frames[0])
    loop_db = psnr(p2_a_frames[0], p2_b_frames[120])
    print(f"[Pass 2 HD QA] seam PSNR={seam_db:.2f} dB | loop PSNR={loop_db:.2f} dB")

    # Exact 222-frame closed-loop splice: A[0:102] + B[0:120]
    unique_222 = p2_a_frames[0:102] + p2_b_frames[0:120]
    assert len(unique_222) == 222
    out_222 = os.path.join(run_dir, f"{args.char_name}_222f_1280x704.mp4")
    write_frames_mp4(unique_222, out_222, fps=24, crf=12)
    print(f"DONE: {out_222} (222 unique frames, ready for upscale_realesrgan_1080p.py)")


if __name__ == "__main__":
    main()
