"""Fetch a starter model so a fresh clone can run immediately.

Exports a COCO-pretrained YOLO to ONNX. This is the only place Ultralytics is
needed — the service itself runs on ONNX Runtime alone, which keeps the AGPL
dependency out of anything you deploy.

    pip install ultralytics
    python scripts/get_model.py

To use your own detector instead, drop any ONNX export into `models/` and point
MODEL_PATH at it. The service reads class names from the model's metadata, so
nothing else needs changing.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

MODELS_DIR = Path(__file__).parent.parent / "models"


def main() -> int:
    ap = argparse.ArgumentParser(description="Export a starter YOLO model to ONNX")
    ap.add_argument("--weights", default="yolov8n.pt",
                    help="Ultralytics checkpoint to export (default: yolov8n.pt)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--name", default="starter.onnx",
                    help="filename written into models/")
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "ultralytics is not installed.\n"
            "  pip install ultralytics\n"
            "It is needed only for this export step, not to run the service.",
            file=sys.stderr,
        )
        return 1

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"loading {args.weights} (downloads on first run)…")
    model = YOLO(args.weights)

    print(f"exporting to ONNX at {args.imgsz}px…")
    exported = Path(model.export(format="onnx", imgsz=args.imgsz, opset=17))

    target = MODELS_DIR / args.name
    shutil.move(str(exported), target)

    print(f"\nwritten: {target}")
    print(f"run the service against it:\n  MODEL_PATH={target} uvicorn app.main:app --reload")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
