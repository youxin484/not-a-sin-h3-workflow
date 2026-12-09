#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate high-saturation solid color cards (<Picture 2>) with anti-washout luminance/saturation checks.

Rule: NEVER use near-white / pale pastel color cards (MiniMax-H3 drifts back to the original blue-gray stage!).
Battle-tested presets:
  - Warm Apricot : #DC9668
  - Dusty Rose   : #C97872
  - Rich Mint    : #7BC8A4
  - Sky Azure    : #74B4E0
"""
import argparse
import colorsys
import os
from PIL import Image


def parse_hex(s):
    s = s.strip().lstrip("#")
    if len(s) != 6:
        raise ValueError(f"Invalid hex color: {s}")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def main():
    ap = argparse.ArgumentParser(description="Generate solid color card PNG for MiniMax-H3 <Picture 2>.")
    ap.add_argument("--hex", required=True, help="Hex color, e.g. #DC9668")
    ap.add_argument("--out", required=True, help="Output PNG path")
    ap.add_argument("--size", type=int, default=1024, help="Square pixel size (default 1024)")
    ap.add_argument("--allow-pale", action="store_true", help="Bypass pale/washed-out color safety warning.")
    args = ap.parse_args()

    r, g, b = parse_hex(args.hex)
    _, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    if not args.allow_pale and (s < 0.25 or v > 0.94):
        raise SystemExit(
            f"[GATE BLOCKED] Color #{args.hex.lstrip('#')} is too pale/washed-out (S={s:.2f}, V={v:.2f}). "
            f"Use medium-high saturation (S>=0.25, V<=0.94) such as #DC9668 / #C97872 / #7BC8A4 / #74B4E0, "
            f"or pass --allow-pale to override."
        )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    Image.new("RGB", (args.size, args.size), (r, g, b)).save(args.out)
    print(f"Color card saved: {args.out} (#{r:02X}{g:02X}{b:02X}, S={s:.2f}, V={v:.2f})")


if __name__ == "__main__":
    main()
