"""Aspect-preserving resize, and the inverse mapping that undoes it.

A detector wants a fixed square input; photographs are not square. Stretching
them distorts objects and costs accuracy, so the image is scaled by one factor
and padded to fill the rest.

The half that goes wrong in practice is the inverse. Boxes come back in the
padded 640x640 frame, and unless the padding is subtracted before dividing by
the scale, every box lands slightly off — enough to look almost right, which is
the worst kind of wrong. `scale_boxes` is tested against that directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class LetterboxInfo:
    scale: float
    pad_x: float
    pad_y: float
    original_width: int
    original_height: int


def letterbox(
    image: np.ndarray, size: int = 640, colour: int = 114
) -> tuple[np.ndarray, LetterboxInfo]:
    """Resize preserving aspect ratio, pad to a square, return the mapping."""
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = round(w * scale), round(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Pad evenly so the image sits centred; halves may differ by a pixel.
    pad_x = (size - new_w) / 2
    pad_y = (size - new_h) / 2
    top, bottom = round(pad_y - 0.1), round(pad_y + 0.1)
    left, right = round(pad_x - 0.1), round(pad_x + 0.1)

    canvas = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT,
        value=(colour, colour, colour),
    )
    return canvas, LetterboxInfo(scale, pad_x, pad_y, w, h)


def to_input_tensor(canvas: np.ndarray) -> np.ndarray:
    """BGR uint8 HWC -> RGB float32 NCHW in 0..1, the layout the export expects."""
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    chw = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(chw, 0)


def scale_boxes(boxes: np.ndarray, info: LetterboxInfo) -> np.ndarray:
    """Map xyxy boxes from the padded square back onto the original image."""
    if boxes.size == 0:
        return boxes

    out = boxes.astype(np.float32).copy()
    out[:, [0, 2]] -= info.pad_x      # undo padding before undoing scale
    out[:, [1, 3]] -= info.pad_y
    out /= info.scale

    # Detections can extend past the frame; clip so downstream consumers never
    # get negative coordinates or boxes wider than the image.
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, info.original_width)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, info.original_height)
    return out
