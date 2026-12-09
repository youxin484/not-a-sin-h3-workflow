#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Concatenate multiple 222-frame character 1080p clips (alternating warm/cool high-contrast order)
and mux with a single continuous 48kHz AAC BGM track (0-frame drift, seamless beat loop).
"""
import argparse
import os
import shutil
import subprocess
import tempfile

FFMPEG = shutil.which("ffmpeg") or os.environ.get("FFMPEG_PATH", "ffmpeg")
FFPROBE = shutil.which("ffprobe") or os.environ.get("FFPROBE_PATH", "ffprobe")


def main():
    ap = argparse.ArgumentParser(description="Stitch multi-character 222f clips and mux continuous BGM.")
    ap.add_argument("--clips", nargs="+", required=True, help="Ordered list of 222-frame 1080p MP4 clips (warm/cool alternating).")
    ap.add_argument("--bgm", required=True, help="Continuous BGM audio file (48kHz WAV/FLAC/MP3).")
    ap.add_argument("--output", required=True, help="Final multi-character 1080p MP4.")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        list_txt = os.path.join(td, "concat.txt")
        with open(list_txt, "w", encoding="utf-8") as f:
            for c in args.clips:
                ap_c = os.path.abspath(c).replace("\\", "/").replace("'", "'\\''")
                f.write(f"file '{ap_c}'\n")

        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        subprocess.run([
            FFMPEG, "-y", "-v", "error",
            "-f", "concat", "-safe", "0", "-i", list_txt,
            "-i", args.bgm,
            "-map", "0:v:0", "-map", "1:a:0", "-dn", "-map_metadata", "-1",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", "-shortest", args.output
        ], check=True)

    info = subprocess.check_output([
        FFPROBE, "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
        "-of", "default=nw=1", args.output
    ], text=True)
    print(f"STITCHED OK -> {args.output}\n{info.strip()}")


if __name__ == "__main__":
    main()
