from __future__ import annotations

import argparse

import cv2
import numpy as np

from .common import load_bgr, parse_common, save_image, target_dir


def main():
    parser = argparse.ArgumentParser(description="Activity 2: Gaussian smoothing, Sobel and Canny")
    parse_common(parser)
    parser.add_argument("--low", type=int, default=100)
    parser.add_argument("--high", type=int, default=200)
    args = parser.parse_args()
    if not 0 <= args.low < args.high <= 255:
        parser.error("Thresholds must satisfy 0 <= low < high <= 255")
    bgr, _ = load_bgr(args.image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    sx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.convertScaleAbs(cv2.magnitude(sx, sy))
    canny = cv2.Canny(blurred, args.low, args.high)
    out = target_dir(2, args)
    for name, result in (("original.png", gray), ("sobel.png", magnitude), ("canny.png", canny)):
        save_image(out / name, result)
    print(f"Activity 2 complete. Canny thresholds=({args.low}, {args.high}); outputs: {out}")


if __name__ == "__main__":
    main()
