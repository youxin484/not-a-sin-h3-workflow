#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Post-process 222 unique frames to true crisp 1920x1080 cel-shaded anime master:

  1280x704 -> pre-scale 960x528 -> RealESRGAN_x4plus_anime_6B (4x -> 3840x2112)
           -> Lanczos downscale 1920x1056
           -> Crisp cel grade: (arr - 5) * 255 / 248, contrast=1.06, color=1.05, sharpness=1.18
           -> Pad top/bottom 12px pure black (0,0,0) -> true 1920x1080 @ 24fps!

Supports either PyTorch `spandrel`/`realesrgan` (`RealESRGAN_x4plus_anime_6B.pth`) or `--realesrgan-exe` (ncnn-vulkan)
or `--lanczos-fallback` for CPU-only testing.
"""
import argparse
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageEnhance

FFMPEG = shutil.which("ffmpeg") or os.environ.get("FFMPEG_PATH", "ffmpeg")


def crisp_cel_grade_and_pad(pil_rgb):
    """Apply verified crisp cel-grade and pad 12px top/bottom pure black to true 1920x1080."""
    if pil_rgb.size != (1920, 1056):
        pil_rgb = pil_rgb.resize((1920, 1056), Image.LANCZOS)
    arr = np.asarray(pil_rgb, dtype=np.float32)
    arr = np.clip((arr - 5.0) * 255.0 / 248.0, 0.0, 255.0).astype(np.uint8)
    im = Image.fromarray(arr, "RGB")
    im = ImageEnhance.Contrast(im).enhance(1.06)
    im = ImageEnhance.Color(im).enhance(1.05)
    im = ImageEnhance.Sharpness(im).enhance(1.18)
    canvas = Image.new("RGB", (1920, 1080), (0, 0, 0))
    canvas.paste(im, (0, 12))
    return canvas


def run_spandrel_upscale(frames_960, model_path, device="cuda"):
    import torch
    import spandrel

    model = spandrel.ModelLoader(device=device).load_from_file(model_path)
    model.eval()
    if device == "cuda":
        model = model.half()
    out_pils = []
    with torch.no_grad():
        for idx, rgb in enumerate(frames_960):
            t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(device)
            if device == "cuda":
                t = t.half()
            sr = model(t).float().clamp(0.0, 1.0)[0].permute(1, 2, 0).mul(255.0).byte().cpu().numpy()
            out_pils.append(crisp_cel_grade_and_pad(Image.fromarray(sr, "RGB")))
            if (idx + 1) % 50 == 0 or idx + 1 == len(frames_960):
                print(f"  [RealESRGAN] {idx + 1}/{len(frames_960)}", flush=True)
    return out_pils


def run_ncnn_upscale(frames_960, exe_path, model_name="realesrgan-x4plus-anime"):
    with tempfile.TemporaryDirectory() as td:
        in_dir = os.path.join(td, "in")
        out_dir = os.path.join(td, "out")
        os.makedirs(in_dir); os.makedirs(out_dir)
        for i, rgb in enumerate(frames_960):
            Image.fromarray(rgb, "RGB").save(os.path.join(in_dir, f"{i:04d}.png"))
        subprocess.run([exe_path, "-i", in_dir, "-o", out_dir, "-n", model_name, "-s", "4", "-f", "png"], check=True)
        out_pils = []
        for i in range(len(frames_960)):
            im = Image.open(os.path.join(out_dir, f"{i:04d}.png")).convert("RGB")
            out_pils.append(crisp_cel_grade_and_pad(im))
        return out_pils


def main():
    ap = argparse.ArgumentParser(description="Upscale 222-frame 1280x704 clip to crisp 1920x1080 anime master.")
    ap.add_argument("--input", required=True, help="222-frame Pass 2 MP4 (1280x704).")
    ap.add_argument("--output", required=True, help="Output 1920x1080@24fps MP4.")
    ap.add_argument("--model-pth", default="", help="Path to RealESRGAN_x4plus_anime_6B.pth (spandrel/PyTorch).")
    ap.add_argument("--realesrgan-exe", default="", help="Path to realesrgan-ncnn-vulkan.exe (optional alternative).")
    ap.add_argument("--lanczos-fallback", action="store_true", help="Skip neural SR and only apply grade+1080p pad.")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.input)
    frames_960 = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (960, 528), interpolation=cv2.INTER_AREA)
        frames_960.append(rgb)
    cap.release()
    print(f"Loaded {len(frames_960)} frames -> pre-scaled 960x528")

    if args.model_pth:
        out_pils = run_spandrel_upscale(frames_960, args.model_pth)
    elif args.realesrgan_exe:
        out_pils = run_ncnn_upscale(frames_960, args.realesrgan_exe)
    elif args.lanczos_fallback:
        out_pils = [crisp_cel_grade_and_pad(Image.fromarray(r, "RGB")) for r in frames_960]
    else:
        raise SystemExit("Specify --model-pth RealESRGAN_x4plus_anime_6B.pth, --realesrgan-exe, or --lanczos-fallback.")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    cmd = [
        FFMPEG, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", "24", "-i", "-",
        "-c:v", "libx264", "-crf", "15", "-preset", "medium", "-pix_fmt", "yuv420p", "-r", "24",
        "-movflags", "+faststart", args.output
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for im in out_pils:
        p.stdin.write(im.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg encoding failed")
    print(f"DONE 1080p master -> {args.output} ({len(out_pils)} frames)")


if __name__ == "__main__":
    main()
