#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Prepare watermark-free 640x352@24fps reference clips A (107f) and B (124f) for Not-a-Sin MiniMax-H3 Ref2VA.

Core rules implemented:
1. Downscale reference choreography to 640x352 @ 24fps (saves ~72% reference tokens, ~2.8x faster).
2. Remove top-right station logo by fitting a straight line along the black top-bar edge and filling PURE BLACK (0,0,0)
   (NEVER Gaussian-blur into a gray smudge, which causes H3 to hallucinate extra faces in the corner!).
3. Split exact 222-frame (9.250s @ 24fps, 128.00 BPM) loop into:
   - Segment A: frames [0..106]   -> 107 frames (17*6 + 5)
   - Segment B: frames [102..221] + [0..3] -> 124 frames (17*7 + 5, 5-frame head overlap + 4-frame loop wrap)
   Final stitch takes A[0:102] + B[0:120] = 222 unique frames.
"""
import argparse
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

FFMPEG = shutil.which("ffmpeg") or os.environ.get("FFMPEG_PATH", "ffmpeg")


def scrub_corner_logo_pure_black(frame_bgr, logo_rect=(470, 0, 640, 82)):
    """Fit the top-border edge across the clean left region and fill pure black (0,0,0) over the top-right logo."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    x0, y0, x1, y1 = logo_rect
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)

    # Detect dark top letterbox bar boundary along clean columns x in [40 .. x0-20]
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    xs, ys = [], []
    for cx in range(40, max(60, x0 - 20), 6):
        col = gray[:min(120, h), cx]
        bright = np.where(col > 28)[0]
        if len(bright) > 0 and bright[0] > 4:
            xs.append(cx)
            ys.append(int(bright[0]))

    if len(xs) >= 8:
        # Linear fit y = a*x + b for angled or flat black bars
        a, b = np.polyfit(np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64), 1)
        for cx in range(x0, x1):
            y_edge = int(np.clip(round(a * cx + b), y0, y1))
            if y_edge > y0:
                out[y0:y_edge, cx] = (0, 0, 0)
    else:
        # Fallback: fill strictly dark-masked top strip in the corner ROI with pure black
        out[y0:y1, x0:x1] = (0, 0, 0)
    return out


def encode_frames_mp4(frames_bgr, out_path, fps=24):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    cmd = [
        FFMPEG, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p", "-r", str(fps),
        "-movflags", "+faststart", out_path
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames_bgr:
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Prepare 640x352@24fps Seg A (107f) & Seg B (124f) reference clips.")
    ap.add_argument("--input", required=True, help="Source reference dance clip (>= 222 frames).")
    ap.add_argument("--start-sec", type=float, default=0.0, help="Start timestamp of the 222-frame dance loop.")
    ap.add_argument("--out-dir", default="work/ref_clips", help="Output directory for ref_segA and ref_segB MP4s.")
    ap.add_argument("--scrub-logo", action="store_true", help="Erase top-right logo with straight-line pure black fill.")
    ap.add_argument("--logo-rect", default="470,0,640,82", help="x0,y0,x1,y1 in 640x352 coordinates.")
    args = ap.parse_args()

    logo_rect = tuple(int(v) for v in args.logo_rect.split(","))
    with tempfile.TemporaryDirectory() as td:
        norm_mp4 = os.path.join(td, "norm_640x352.mp4")
        subprocess.run([
            FFMPEG, "-y", "-v", "error",
            "-ss", f"{args.start_sec:.4f}", "-i", args.input,
            "-vf", "fps=24,scale=640:352:flags=lanczos",
            "-frames:v", "222", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
            norm_mp4
        ], check=True)

        cap = cv2.VideoCapture(norm_mp4)
        frames = []
        while len(frames) < 222:
            ok, fr = cap.read()
            if not ok:
                break
            if args.scrub_logo:
                fr = scrub_corner_logo_pure_black(fr, logo_rect)
            frames.append(fr)
        cap.release()

    if len(frames) < 222:
        raise RuntimeError(f"Expected 222 frames, got {len(frames)}. Check --start-sec and source duration.")

    seg_a = frames[0:107]                       # 107 frames = 17*6 + 5
    seg_b = frames[102:222] + frames[0:4]       # 124 frames = 17*7 + 5 (5f overlap + 4f loop wrap)
    assert len(seg_a) == 107 and len(seg_b) == 124

    out_a = os.path.join(args.out_dir, "ref_segA_640x352_107f.mp4")
    out_b = os.path.join(args.out_dir, "ref_segB_640x352_124f.mp4")
    encode_frames_mp4(seg_a, out_a, fps=24)
    encode_frames_mp4(seg_b, out_b, fps=24)
    print(f"OK: {out_a} (107f) & {out_b} (124f) ready.")


if __name__ == "__main__":
    main()
