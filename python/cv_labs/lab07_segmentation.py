from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from .common import load_bgr, parse_common, save_image, target_dir


def region_grow(gray, sx, sy, tolerance):
    h, w = gray.shape
    seed = int(gray[sy, sx])
    mask = np.zeros((h, w), np.uint8)
    stack = [(sx, sy)]
    mask[sy, sx] = 1
    while stack:
        x, y = stack.pop()
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= nx < w and 0 <= ny < h and not mask[ny, nx] and abs(int(gray[ny, nx]) - seed) <= tolerance:
                mask[ny, nx] = 1
                stack.append((nx, ny))
    return mask * 255


def watershed_result(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, foreground = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    distance = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(distance, .35 * distance.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    count, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(bgr.copy(), markers)
    result = bgr.copy()
    result[markers == -1] = (205, 105, 177)
    return result, int(count - 1)


def semantic_result(bgr, out):
    try:
        import torch
        from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large, DeepLabV3_MobileNet_V3_Large_Weights
    except Exception as exc:
        raise RuntimeError("Semantic segmentation needs a working PyTorch + torchvision install. Install the matching versions from https://pytorch.org/get-started/locally/ .") from exc
    weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
    model = deeplabv3_mobilenet_v3_large(weights=weights).eval()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    from PIL import Image
    tensor = weights.transforms()(Image.fromarray(rgb)).unsqueeze(0)
    with torch.inference_mode():
        logits = model(tensor)["out"][0]
    labels = logits.argmax(0).byte().cpu().numpy()
    labels = cv2.resize(labels, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    categories = weights.meta["categories"]
    # Torchvision's current weights metadata exposes categories but may omit a palette.
    palette = cv2.applyColorMap(np.linspace(0, 255, len(categories), dtype=np.uint8).reshape(-1, 1),
                                cv2.COLORMAP_TURBO)[:, 0, ::-1]
    color = palette[labels]
    color_bgr = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(bgr, .48, color_bgr, .52, 0)
    save_image(out / "semantic_mask.png", color_bgr)
    save_image(out / "semantic_overlay.jpg", overlay)
    unique, counts = np.unique(labels, return_counts=True)
    return {str(categories[int(k)]): int(v) for k, v in zip(unique, counts)}


def main():
    parser = argparse.ArgumentParser(description="Activity 7: threshold, region, edge, watershed and semantic segmentation")
    parse_common(parser)
    parser.add_argument("--seed-x", type=int, help="Region-growing seed x coordinate; defaults to image center")
    parser.add_argument("--seed-y", type=int, help="Region-growing seed y coordinate; defaults to image center")
    parser.add_argument("--tolerance", type=int, default=18)
    parser.add_argument("--semantic", action="store_true", help="Run pretrained DeepLabV3 MobileNet semantic segmentation")
    args = parser.parse_args()
    bgr, _ = load_bgr(args.image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    out = target_dir(7, args)
    otsu_threshold, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 21, 5)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 80, 160)
    sx = args.seed_x if args.seed_x is not None else w // 2
    sy = args.seed_y if args.seed_y is not None else h // 2
    if not (0 <= sx < w and 0 <= sy < h):
        parser.error(f"Seed must lie within image dimensions {w}×{h}")
    grown = region_grow(gray, sx, sy, args.tolerance)
    watershed, watershed_regions = watershed_result(bgr)
    for name, image in (("original.jpg", bgr), ("otsu.png", otsu), ("adaptive.png", adaptive),
                        ("edges.png", edges), ("region_grow.png", grown), ("watershed.jpg", watershed)):
        save_image(out / name, image)
    summary = {"width": w, "height": h, "otsu_threshold": float(otsu_threshold),
               "region_seed_xy": [sx, sy], "region_seed_intensity": int(gray[sy, sx]),
               "region_tolerance": args.tolerance, "region_grown_pixels": int(np.count_nonzero(grown)),
               "watershed_connected_foreground_regions": watershed_regions}
    if args.semantic:
        summary["semantic_pixel_counts_by_class"] = semantic_result(bgr, out)
    (out / "segmentation_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Activity 7 complete. Outputs: {out}")


if __name__ == "__main__":
    main()
