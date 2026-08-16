# Visual Inspection API

Serves an ONNX object detector over HTTP. Upload an image and receive detections as JSON or as an annotated picture, with confidence and IoU thresholds adjustable per request.

The service accepts any YOLO-style ONNX export. It identifies the output layout at load time and reads class names from the model's own metadata.

![Detections on aerial imagery](samples/demo.jpg)

*Aerial frame at confidence 0.45: 40 vehicles, 315 ms on CPU. Source photo by Situus55, [CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:Wolapark_dron.jpg).*

---

## The runtime carries no training framework

Runtime dependencies are `onnxruntime`, `numpy`, and `opencv`. That choice pays off twice:

- **A small serving image.** No multi-gigabyte training stack is pulled in.
- **A clean licence.** Ultralytics is AGPL-3.0. Only the optional `scripts/get_model.py` imports it, so it stays out of anything you deploy.

The cost is that box decoding and non-maximum suppression are implemented here rather than imported. That code sits in `app/postprocess.py` and is the most substantial part of the repository.

---

## Two export layouts, identified at load time

| Layout | Output shape | Meaning |
|---|---|---|
| **End-to-end** | `(1, N, 6)` | NMS ran inside the graph. Each row is already `x1 y1 x2 y2 score class` |
| **Classic** | `(1, 4+nc, A)` | Raw anchors in `cx cy w h` plus per-class scores, without suppression |

The classic path requires the postprocessing work. Every anchor overlapping an object fires, so a single car produces a cluster of near-identical boxes. NMS keeps the most confident box and drops the remainder.

Suppression runs per class rather than across all boxes. Applied jointly, a car parked inside a bus deletes the bus, discarding a real object as a duplicate.

---

## Letterboxing, and the bug it invites

Detectors expect a fixed square input and photographs are rarely square. Stretching distorts objects, so the image is scaled by a single factor and padded to fill the remaining area.

The inverse transform is where implementations go wrong. Boxes return in the padded 640×640 frame, and the padding must be subtracted before dividing by the scale factor. Reversing that order shifts every box by a small amount, producing output that looks close to correct.

`tests/test_letterbox.py` covers this case, including a test that fails if a later reader removes the padding step as redundant.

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

To serve a different detector, place any ONNX export in `models/` and point `MODEL_PATH` at it. Class names come from the model metadata, so no other change is needed.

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

34 tests, targeting failure modes rather than accessors:

- **Letterbox.** Boxes map back onto the original frame; omitting the padding step is caught explicitly; detections past the edge are clipped rather than returned as negative coordinates
- **NMS.** A cluster of overlapping anchors collapses to one box; two separate objects both survive; suppression runs per class so an object inside another object is preserved; zero-area boxes do not divide by zero
- **Decoding.** Centre-form `cx cy w h` converts to corners correctly; nothing below threshold survives
- **API.** A non-image upload is rejected rather than crashing the decoder; raising the confidence threshold cannot add detections; the annotated image returns at the input dimensions

API tests skip themselves when no model is present, so a fresh clone reports the true reason rather than failing on a missing file.

---

## Known limits

**Detection count is capped by the export.** An end-to-end model carries `max_det` inside the graph, set to 300 for the model in the demo above. On a dense scene at a low threshold the output saturates and the true object count exceeds the number returned. Raising that ceiling requires re-exporting the model rather than changing this service.

**Timing is measured per request on CPU,** without batching and without amortising warm-up. The figure describes a single-image workflow and does not represent throughput.

**No authentication and no rate limiting.** A public-facing deployment needs both, together with a size limit tighter than the 12 MB default.

---

Built by [Muqsit Muhammad Hanif](https://github.com/muqsithanif) · muqsithanif29@gmail.com
