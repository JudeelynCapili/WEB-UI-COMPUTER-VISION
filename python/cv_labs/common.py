from __future__ import annotations

import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE = ROOT / "assets" / "bus.jpg"
RESULTS = ROOT / "sample_results"


def image_path(value: str | None) -> Path:
    path = Path(value).expanduser().resolve() if value else DEFAULT_IMAGE
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}. Run python scripts/download_sample.py first.")
    return path


def load_bgr(value: str | None):
    path = image_path(value)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not decode {path}")
    return image, path


def output_dir(activity: int, name: str = "sample") -> Path:
    path = RESULTS / f"Activity_{activity:02d}" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_image(path: Path, image) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")


def save_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def parse_common(parser):
    parser.add_argument("--image", help="Input image; defaults to the bundled demonstration image")
    parser.add_argument("--out", help="Output directory; defaults to sample_results/Activity_N/sample")


def target_dir(activity: int, args, name: str = "sample") -> Path:
    if args.out:
        path = Path(args.out).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path
    return output_dir(activity, name)
