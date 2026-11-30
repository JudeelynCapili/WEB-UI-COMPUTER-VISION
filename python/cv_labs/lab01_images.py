from __future__ import annotations

import argparse

import cv2

from .common import load_bgr, parse_common, save_image, save_json, target_dir


def main():
    parser = argparse.ArgumentParser(description="Activity 1: inspect and manipulate a digital image")
    parse_common(parser)
    args = parser.parse_args()
    image, source = load_bgr(args.image)
    h, w, channels = image.shape
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    crop = image[h // 4:3 * h // 4, w // 4:3 * w // 4]
    resized = cv2.resize(image, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    edited_pixel = image.copy()
    edited_pixel[h // 2, w // 2] = (0, 0, 255)  # Set one center pixel to red in OpenCV's BGR order.
    out = target_dir(1, args)
    for name, result in (("original.jpg", image), ("grayscale.png", gray), ("crop.jpg", crop),
                         ("resized.jpg", resized), ("rotated.jpg", rotated),
                         ("edited_center_pixel.jpg", edited_pixel)):
        save_image(out / name, result)
    point = [int(image[h // 2, w // 2, i]) for i in (2, 1, 0)]
    save_json(out / "analysis.json", {"source": source.name, "width": w, "height": h,
                                        "channels": channels, "opencv_order": "BGR",
                                        "center_coordinate_xy": [w // 2, h // 2],
                                        "center_pixel_rgb": point,
                                        "crop_shape": list(crop.shape),
                                        "resize_shape": list(resized.shape),
                                        "rotation_shape": list(rotated.shape)})
    print(f"Activity 1 complete. Image: {w}×{h}, {channels} channels; center RGB={point}; outputs: {out}")


if __name__ == "__main__":
    main()
