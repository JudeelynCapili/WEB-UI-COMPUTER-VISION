from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .common import DEFAULT_IMAGE, RESULTS, save_image


def yolo():
    try:
        from ultralytics import YOLO
        return YOLO
    except ImportError as exc:
        raise SystemExit("Install the optional YOLO dependency with: pip install ultralytics") from exc


def predict(args):
    YOLO = yolo()
    model = YOLO(args.model)
    source = args.source or str(DEFAULT_IMAGE)
    out = Path(args.out).expanduser().resolve() if args.out else RESULTS / "Activity_06" / "sample"
    out.mkdir(parents=True, exist_ok=True)
    results = model.predict(source=source, conf=args.conf, imgsz=args.imgsz, device=args.device,
                            stream=True, verbose=False)
    rows = []
    for frame_index, result in enumerate(results):
        annotated = result.plot()
        source_name = Path(str(getattr(result, "path", source))).stem
        output_image = out / f"{source_name}_{frame_index:05d}.jpg"
        save_image(output_image, annotated)
        boxes = []
        if result.boxes is not None:
            for box in result.boxes:
                cls = int(box.cls[0])
                xyxy = [float(v) for v in box.xyxy[0].tolist()]
                boxes.append({"class_id": cls, "class_name": result.names.get(cls, str(cls)),
                              "confidence": float(box.conf[0]), "xyxy": xyxy})
        rows.append({"frame": frame_index, "source": str(getattr(result, "path", source)),
                     "width": int(result.orig_shape[1]), "height": int(result.orig_shape[0]),
                     "detections": boxes, "annotated_image": str(output_image)})
    (out / "detections.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps({"model": args.model, "source": source, "frames_processed": len(rows), "output": str(out)}, indent=2))


def train(args):
    YOLO = yolo()
    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz,
                project=str(RESULTS / "Activity_06"), name="custom_training",
                device=args.device, patience=args.patience)
    print(f"Training complete. Best weights and logs are under: {model.trainer.save_dir}")


def validate(args):
    YOLO = yolo()
    model = YOLO(args.model)
    metrics = model.val(data=args.data, imgsz=args.imgsz, device=args.device,
                        project=str(RESULTS / "Activity_06"), name="validation")
    summary = {"box_map50": float(metrics.box.map50), "box_map50_95": float(metrics.box.map),
               "precision": float(metrics.box.mp), "recall": float(metrics.box.mr)}
    out = Path(args.out).resolve() if args.out else RESULTS / "Activity_06" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Activity 6: YOLOv11 detection, training and validation")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict", help="Predict on an image, video, directory or camera source")
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--source", help="Path, video, directory or camera index; defaults to sample image")
    p.add_argument("--conf", type=float, default=.25)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None)
    p.add_argument("--out")
    p.set_defaults(func=predict)
    t = sub.add_parser("train", help="Train on an Ultralytics dataset YAML")
    t.add_argument("--model", default="yolo11n.pt")
    t.add_argument("--data", required=True)
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--device", default=None)
    t.add_argument("--patience", type=int, default=20)
    t.set_defaults(func=train)
    v = sub.add_parser("val", help="Validate a trained checkpoint against dataset YAML")
    v.add_argument("--model", required=True)
    v.add_argument("--data", required=True)
    v.add_argument("--imgsz", type=int, default=640)
    v.add_argument("--device", default=None)
    v.add_argument("--out")
    v.set_defaults(func=validate)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
