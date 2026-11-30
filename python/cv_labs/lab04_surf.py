from __future__ import annotations

import argparse

import cv2

from .common import load_bgr, parse_common, save_image, save_json, target_dir


def make_surf(threshold: float):
    feature_api = getattr(cv2, "xfeatures2d", None)
    factory = getattr(feature_api, "SURF_create", None)
    if factory is None:
        raise RuntimeError("This OpenCV build has no xfeatures2d.SURF_create. Install an OpenCV-contrib build with nonfree SURF enabled, or use the ORB/SIFT comparisons saved by this activity.")
    try:
        return factory(hessianThreshold=threshold)
    except cv2.error as exc:
        raise RuntimeError("SURF is present but disabled in this OpenCV build (OPENCV_ENABLE_NONFREE is off). The ORB/SIFT comparison outputs are still useful.") from exc


def main():
    parser = argparse.ArgumentParser(description="Activity 4: SURF keypoints with ORB/SIFT comparisons")
    parse_common(parser)
    parser.add_argument("--second-image", help="Optional second image for descriptor matching")
    parser.add_argument("--hessian", type=float, default=400)
    parser.add_argument("--upright", action="store_true", help="Use U-SURF mode when SURF is available")
    args = parser.parse_args()
    bgr, _ = load_bgr(args.image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    out = target_dir(4, args)
    summary = {"opencv_version": cv2.__version__, "hessian_threshold": args.hessian,
               "upright_mode_requested": args.upright, "comparisons": {}}
    detectors = {}
    try:
        detectors["SURF"] = make_surf(args.hessian)
        if args.upright:
            detectors["SURF"].setUpright(True)
    except RuntimeError as exc:
        summary["SURF_status"] = str(exc)
        print(f"SURF unavailable: {exc}")
    detectors["SIFT"] = cv2.SIFT_create()
    detectors["ORB"] = cv2.ORB_create(nfeatures=1000)
    second_gray = None
    if args.second_image:
        second_bgr, _ = load_bgr(args.second_image)
        second_gray = cv2.cvtColor(second_bgr, cv2.COLOR_BGR2GRAY)
    for name, detector in detectors.items():
        kp, desc = detector.detectAndCompute(gray, None)
        drawn = cv2.drawKeypoints(bgr, kp, None, color=(240, 120, 205),
                                  flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        save_image(out / f"{name.lower()}_keypoints.jpg", drawn)
        item = {"keypoints": len(kp), "descriptor_shape": list(desc.shape) if desc is not None else None}
        if second_gray is not None and desc is not None:
            kp2, desc2 = detector.detectAndCompute(second_gray, None)
            if desc2 is not None:
                norm = cv2.NORM_HAMMING if name == "ORB" else cv2.NORM_L2
                matches = cv2.BFMatcher(norm).knnMatch(desc, desc2, k=2)
                good = [m for m, n in matches if m.distance < .72 * n.distance]
                matched = cv2.drawMatches(bgr, kp, second_bgr, kp2, good[:80], None,
                                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
                save_image(out / f"{name.lower()}_matches.jpg", matched)
                item.update({"second_image_keypoints": len(kp2), "ratio_test_matches": len(good)})
        summary["comparisons"][name] = item
    save_json(out / "features.json", summary)
    print(f"Activity 4 complete. Outputs: {out}")


if __name__ == "__main__":
    main()
