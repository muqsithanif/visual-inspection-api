"""HTTP surface: JSON detections, an annotated image, and a drag-and-drop page."""

from __future__ import annotations

import io
import os
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, Response

from app.detector import Detector
from app.render import draw

MODEL_PATH = os.environ.get("MODEL_PATH", "models/visdrone5.onnx")
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", 12 * 1024 * 1024))
PAGE = Path(__file__).parent.parent / "web" / "index.html"

app = FastAPI(
    title="Visual Inspection API",
    description="Runs an ONNX object detector over uploaded images and returns "
                "detections as JSON or as an annotated image.",
    version="1.0.0",
)

_detector: Detector | None = None


def get_detector() -> Detector:
    global _detector
    if _detector is None:
        _detector = Detector(MODEL_PATH)
    return _detector


async def read_image(upload: UploadFile) -> np.ndarray:
    payload = await upload.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Empty upload")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
        )

    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        # Reached when the bytes are not a decodable image — a PDF renamed to
        # .jpg, or a truncated upload.
        raise HTTPException(status_code=400, detail="File is not a readable image")
    return image


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return PAGE.read_text(encoding="utf-8")


@app.get("/api/model", tags=["meta"])
def model_info() -> dict:
    return get_detector().info


@app.get("/api/health", tags=["meta"])
def health() -> dict:
    try:
        get_detector()
        return {"status": "ok", "model_loaded": True}
    except FileNotFoundError as exc:
        return {"status": "degraded", "model_loaded": False, "detail": str(exc)}


@app.post("/api/detect", tags=["inference"])
async def detect(
    file: UploadFile = File(...),
    confidence: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.45, ge=0.0, le=1.0),
) -> dict:
    image = await read_image(file)
    result = get_detector().detect(image, confidence, iou)

    counts: dict[str, int] = {}
    for det in result.detections:
        counts[det.label] = counts.get(det.label, 0) + 1

    return {
        "filename": file.filename,
        "image": {"width": result.image_width, "height": result.image_height},
        "settings": {"confidence": confidence, "iou": iou},
        "timing_ms": {"inference": result.inference_ms, "total": result.total_ms},
        "count": len(result.detections),
        "counts_by_class": dict(sorted(counts.items())),
        "detections": [d.as_dict() for d in result.detections],
    }


@app.post("/api/detect/image", tags=["inference"])
async def detect_image(
    file: UploadFile = File(...),
    confidence: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.45, ge=0.0, le=1.0),
    labels: bool = Query(True),
) -> Response:
    image = await read_image(file)
    result = get_detector().detect(image, confidence, iou)
    annotated = draw(image, result.detections, show_confidence=labels)

    ok, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode result")

    return Response(
        content=io.BytesIO(buffer.tobytes()).getvalue(),
        media_type="image/jpeg",
        headers={"X-Detection-Count": str(len(result.detections)),
                 "X-Inference-Ms": str(result.inference_ms)},
    )
