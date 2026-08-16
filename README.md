# Visual Inspection API

Serves an ONNX object detector over HTTP. Upload an image, get detections as JSON or as an annotated picture, with confidence and IoU adjustable per request.

Works with **any** YOLO-style ONNX export — it detects the output layout, and reads class names from the model's own metadata.

![Detections on aerial imagery](samples/demo.jpg)

*Aerial frame at confidence 0.45 — 40 vehicles, 315 ms on CPU. Source photo by Situus55, [CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:Wolapark_dron.jpg).*

---

## The runtime has no training framework in it

Dependencies are `onnxruntime`, `numpy`, and `opencv` — nothing else. That is a deliberate choice with two payoffs:

- **A small serving image.** Nothing drags in a multi-gigabyte training stack.
- **A clean licence.** Ultralytics is AGPL-3.0. It is needed only by the optional `scripts/get_model.py`, so it never reaches anything you deploy.

The cost is that box decoding and NMS are implemented here rather than imported. That code is in `app/postprocess.py` and is the most interesting part of the repo.

---

## Two export layouts, detected automatically

| Layout | Output shape | What it means |
|---|---|---|
| **End-to-end** | `(1, N, 6)` | NMS ran inside the graph. Each row is already `x1 y1 x2 y2 score class` |
| **Classic** | `(1, 4+nc, A)` | Raw anchors in `cx cy w h` plus per-class scores, no suppression |

The classic path is where the work is. Every anchor overlapping an object fires, so one car produces a cluster of nearly identical boxes; NMS keeps the most confident and drops the rest.

**Suppression runs per class, not across all boxes.** Run it jointly and a car parked inside a bus deletes the bus — a real object thrown away as a duplicate.

---

## Letterboxing, and the bug it invites

Detectors want a fixed square input; photographs are not square. Stretching them distorts objects, so the image is scaled by one factor and padded to fill the rest.

The half that goes wrong is the inverse. Boxes come back in the padded 640×640 frame, and unless the padding is subtracted **before** dividing by the scale, every box lands slightly off — enough to look almost right, which is the worst kind of wrong.

`tests/test_letterbox.py` covers this directly, including a test that fails if someone "simplifies" the padding step away.

---

## Running it

```bash
python -m venv .venv
.venv/Scripts/activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# fetch a starter model (only this step needs ultralytics)
pip install ultralytics
python scripts/get_model.py

MODEL_PATH=models/starter.onnx uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000> and drop in an image.

To serve your own detector, put any ONNX export in `models/` and point `MODEL_PATH` at it. Class names come from the model metadata, so nothing else changes.

---

## API

| Method | Path | Returns |
|---|---|---|
| `GET` | `/` | Drag-and-drop page |
| `POST` | `/api/detect` | JSON: detections, per-class counts, timings |
| `POST` | `/api/detect/image` | The annotated image as JPEG |
| `GET` | `/api/model` | Input size, output layout, class list, providers |
| `GET` | `/api/health` | Reports `degraded` rather than crashing when no model is present |

Both detection endpoints accept `?confidence=` and `?iou=`.

```bash
curl -X POST "localhost:8000/api/detect?confidence=0.4" \
     -F "file=@samples/aerial.jpg" | jq '.count, .counts_by_class'
```

---

## Tests

```bash
pytest -q
```

34 tests. The ones worth reading target the failure modes rather than the getters:

- **Letterbox** — boxes map back onto the original frame; skipping the padding step is caught explicitly; detections past the edge are clipped rather than returned negative
- **NMS** — a cluster of overlapping anchors collapses to one; genuinely separate objects both survive; suppression is per class so an object inside another object is not deleted; zero-area boxes do not divide by zero
- **Decoding** — centre-form `cx cy w h` converts to corners correctly; nothing below threshold survives
- **API** — a non-image upload is rejected rather than crashing the decoder; raising confidence never *adds* detections; the annotated image comes back the same size as the input

API tests skip themselves when no model is present, so a fresh clone reports honestly instead of failing for the wrong reason.

---

## Known limits

**Detection count is capped by the export.** An end-to-end model carries its `max_det` inside the graph — 300 for the model in the demo above. On a dense scene at a low threshold it saturates, and the true count is higher than the number returned. Raising the ceiling means re-exporting, not changing this service.

**Timing is per request on CPU** with no batching and no warm-up amortisation. It is a usable figure for a single-image workflow, not a throughput benchmark.

**No authentication and no rate limiting.** Anything public-facing needs both, plus a size limit tighter than the 12 MB default.

---

Built by [Muqsit Muhammad Hanif](https://github.com/muqsithanif) · muqsithanif29@gmail.com
