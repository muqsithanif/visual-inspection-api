"""Draw detections onto an image.

Small details that decide whether the output is readable: one stable colour per
class so the eye can group them, a label that never leaves the frame, and a
filled strip behind the text so it stays legible over a bright background.
"""

from __future__ import annotations

import cv2
import numpy as np

from app.detector import Detection

# Distinct at a glance and still distinguishable in greyscale print.
PALETTE = [
    (66, 135, 245), (46, 204, 113), (231, 76, 60), (241, 196, 15),
    (155, 89, 182), (26, 188, 156), (230, 126, 34), (52, 73, 94),
]


def colour_for(class_id: int) -> tuple[int, int, int]:
    return PALETTE[class_id % len(PALETTE)]


def draw(image: np.ndarray, detections: list[Detection], show_confidence: bool = True) -> np.ndarray:
    out = image.copy()
    height, width = out.shape[:2]

    # Scale line and text with image size, so a 4000px photo does not get
    # hairline boxes and a 400px thumbnail does not get a wall of text.
    thickness = max(1, round(min(width, height) / 400))
    font_scale = max(0.4, min(width, height) / 1400)

    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.box)
        colour = colour_for(det.class_id)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thickness)

        text = f"{det.label} {det.confidence:.2f}" if show_confidence else det.label
        (tw, th), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )

        # Prefer the label above the box; drop it inside when there is no room
        # at the top of the frame.
        strip_top = y1 - th - baseline - 2
        if strip_top < 0:
            strip_top = y1 + 2
        strip_bottom = strip_top + th + baseline + 2
        strip_right = min(x1 + tw + 6, width)

        cv2.rectangle(out, (x1, strip_top), (strip_right, strip_bottom), colour, -1)
        cv2.putText(
            out, text, (x1 + 3, strip_bottom - baseline),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA,
        )

    return out
