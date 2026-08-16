"""Turn raw model output into boxes.

Two export layouts exist in the wild and they need different handling. Which
one you have is visible from the output shape, so the service detects it rather
than making the operator declare it:

* **End-to-end** — `(1, N, 6)`. NMS ran inside the graph; each row is already
  `x1 y1 x2 y2 score class`. Nothing to do but filter by confidence.
* **Classic** — `(1, 4+nc, A)`. Raw anchor predictions in `cx cy w h` plus a
  score per class, with no suppression. These need transposing, converting to
  corner form, and de-duplicating with NMS.

The classic path is the one worth reading. Every anchor that overlaps an object
fires, so a single car produces a cluster of nearly identical boxes; NMS keeps
the most confident and discards the rest.
"""

from __future__ import annotations

import numpy as np


def iou_against(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Intersection over union of one xyxy box against many."""
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])

    overlap = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])

    union = area + areas - overlap
    # Zero-area boxes would divide by zero; they cannot overlap anything anyway.
    return np.where(union > 0, overlap / np.maximum(union, 1e-9), 0.0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy non-maximum suppression. Returns indices to keep, best first."""
    order = scores.argsort()[::-1]
    keep: list[int] = []

    while order.size > 0:
        best = order[0]
        keep.append(int(best))
        if order.size == 1:
            break
        overlaps = iou_against(boxes[best], boxes[order[1:]])
        order = order[1:][overlaps <= iou_threshold]

    return keep


def decode_end2end(output: np.ndarray, conf_threshold: float) -> np.ndarray:
    """`(1, N, 6)` -> rows of `x1 y1 x2 y2 score class`, already suppressed."""
    rows = output[0]
    return rows[rows[:, 4] >= conf_threshold]


def decode_classic(
    output: np.ndarray, conf_threshold: float, iou_threshold: float
) -> np.ndarray:
    """`(1, 4+nc, A)` -> rows of `x1 y1 x2 y2 score class`, after NMS."""
    predictions = output[0].T                    # (A, 4+nc)
    class_scores = predictions[:, 4:]
    scores = class_scores.max(axis=1)

    # Drop the overwhelming majority of anchors before the expensive part.
    mask = scores >= conf_threshold
    if not mask.any():
        return np.zeros((0, 6), dtype=np.float32)

    predictions = predictions[mask]
    scores = scores[mask]
    classes = class_scores[mask].argmax(axis=1)

    cx, cy, w, h = predictions[:, 0], predictions[:, 1], predictions[:, 2], predictions[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)

    # Suppress per class. Run jointly and a car sitting inside a bus would
    # delete the bus, which is a real object and not a duplicate detection.
    keep: list[int] = []
    for cls in np.unique(classes):
        idx = np.flatnonzero(classes == cls)
        kept = nms(boxes[idx], scores[idx], iou_threshold)
        keep.extend(idx[k] for k in kept)

    keep_arr = np.array(keep, dtype=int)
    order = scores[keep_arr].argsort()[::-1]
    keep_arr = keep_arr[order]

    return np.concatenate(
        [boxes[keep_arr], scores[keep_arr, None], classes[keep_arr, None].astype(np.float32)],
        axis=1,
    ).astype(np.float32)


def is_end2end(shape: tuple[int, ...]) -> bool:
    """End-to-end exports end in 6 columns; classic ones have 4+nc rows."""
    return len(shape) == 3 and shape[2] == 6
