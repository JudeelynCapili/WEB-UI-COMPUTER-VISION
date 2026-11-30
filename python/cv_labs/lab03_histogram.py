from __future__ import annotations

import argparse

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import load_bgr, parse_common, save_image, target_dir


def main():
    parser = argparse.ArgumentParser(description="Activity 3: equalization, CLAHE and contrast stretching")
    parse_common(parser)
    args = parser.parse_args()
    bgr, _ = load_bgr(args.image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    equalized = cv2.equalizeHist(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    p2, p98 = np.percentile(gray, (2, 98))
    stretched = np.clip((gray.astype(np.float32) - p2) * (255.0 / max(float(p98 - p2), 1.0)), 0, 255).astype(np.uint8)
    out = target_dir(3, args)
    for name, result in (("original.png", gray), ("equalized.png", equalized),
                         ("clahe.png", clahe), ("contrast_stretch.png", stretched)):
        save_image(out / name, result)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, title, image in zip(axes.flat, ("Original", "Global equalization", "CLAHE", "Contrast stretch"),
                                (gray, equalized, clahe, stretched)):
        ax.hist(image.ravel(), bins=256, range=(0, 256), color="#9c619e", alpha=.85)
        ax.set_title(title)
        ax.set_xlim(0, 255)
    fig.tight_layout()
    fig.savefig(out / "histograms.png", dpi=150)
    plt.close(fig)
    print(f"Activity 3 complete. Original intensity range={int(gray.min())}–{int(gray.max())}; outputs: {out}")


if __name__ == "__main__":
    main()
