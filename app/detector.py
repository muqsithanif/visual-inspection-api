"""ONNX Runtime inference.

Deliberately depends on `onnxruntime`, `numpy`, and `opencv` only — not on the
training framework. Two reasons, and both matter in a deployment:

* the serving image stays small, because nothing pulls in a training stack;
* Ultralytics is AGPL-3.0, and keeping it out of the runtime keeps that licence
  off the deployed service. It is needed only by the optional export script.

Class names are read from the model's own metadata rather than a parallel config
file, so a model and its labels cannot drift apart.
"""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from app.letterbox import LetterboxInfo, letterbox, scale_boxes, to_input_tensor
from app.postprocess import decode_classic, decode_end2end, is_end2end


@dataclass(frozen=True)
class Detection:
    label: str
    class_id: int
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 on the original image

    def as_dict(self) -> dict:
        x1, y1, x2, y2 = self.box
        return {
            "label": self.label,
            "class_id": self.class_id,
            "confidence": round(self.confidence, 4),
            "box": {"x1": round(x1, 1), "y1": round(y1, 1),
                    "x2": round(x2, 1), "y2": round(y2, 1),
                    "width": round(x2 - x1, 1), "height": round(y2 - y1, 1)},
        }


@dataclass(frozen=True)
class InferenceResult:
    detections: list[Detection]
    inference_ms: float
    total_ms: float
    image_width: int
    image_height: int


class Detector:
    def __init__(self, model_path: str | Path, providers: list[str] | None = None):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"model not found: {self.model_path}. "
                "Run `python scripts/get_model.py` to fetch a starter model."
            )

        self.session = ort.InferenceSession(
            str(self.model_path), providers=providers or ["CPUExecutionProvider"]
        )

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        # A dynamic axis reports as a string; fall back to the usual 640.
        self.input_size = inp.shape[2] if isinstance(inp.shape[2], int) else 640

        out = self.session.get_outputs()[0]
        self.output_shape = tuple(out.shape)
        self.end2end = is_end2end(self.output_shape)
        self.class_names = self._read_class_names()

    def _read_class_names(self) -> dict[int, str]:
        meta = self.session.get_modelmeta().custom_metadata_map
        raw = meta.get("names")
        if raw:
            try:
                # Ultralytics stores a Python dict repr; literal_eval keeps this
                # safe where eval would not be.
                return {int(k): str(v) for k, v in ast.literal_eval(raw).items()}
            except (ValueError, SyntaxError):
                pass
        return {}

    def label_for(self, class_id: int) -> str:
        return self.class_names.get(class_id, f"class_{class_id}")

    @property
    def info(self) -> dict:
        return {
            "model": self.model_path.name,
            "input_size": self.input_size,
            "output_shape": list(self.output_shape),
            "layout": "end2end" if self.end2end else "classic",
            "classes": [self.class_names[k] for k in sorted(self.class_names)]
                       or ["(not declared in model metadata)"],
            "providers": self.session.get_providers(),
        }

    def detect(
        self, image: np.ndarray, conf_threshold: float = 0.25, iou_threshold: float = 0.45
    ) -> InferenceResult:
        started = time.perf_counter()

        canvas, info = letterbox(image, self.input_size)
        tensor = to_input_tensor(canvas)

        infer_started = time.perf_counter()
        output = self.session.run(None, {self.input_name: tensor})[0]
        inference_ms = (time.perf_counter() - infer_started) * 1000

        rows = (
            decode_end2end(output, conf_threshold)
            if self.end2end
            else decode_classic(output, conf_threshold, iou_threshold)
        )

        boxes = scale_boxes(rows[:, :4], info) if len(rows) else rows[:, :4]
        detections = [
            Detection(
                label=self.label_for(int(row[5])),
                class_id=int(row[5]),
                confidence=float(row[4]),
                box=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
            )
            for row, b in zip(rows, boxes)
        ]

        return InferenceResult(
            detections=detections,
            inference_ms=round(inference_ms, 2),
            total_ms=round((time.perf_counter() - started) * 1000, 2),
            image_width=info.original_width,
            image_height=info.original_height,
        )
