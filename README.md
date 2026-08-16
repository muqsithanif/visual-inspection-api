# Visual Inspection API

Serves a trained object detector over HTTP. Upload an image, get back either a list of what was found or the same picture with boxes drawn on it, with the sensitivity adjustable per request.

It accepts any YOLO-style model exported to ONNX. **ONNX** is a portable format that lets a model trained in one framework run in another, which is what makes it possible to serve a detector without installing the library that trained it.

![Detections on aerial imagery](samples/demo.jpg)

*Aerial frame at confidence 0.45: 40 vehicles found in 315 ms on a CPU. Source photo by Situus55, [CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:Wolapark_dron.jpg).*

---

## The runtime carries no training framework

The deployed service depends on three packages: an ONNX runtime, a numerical library, and an image library. Nothing else.

That was a deliberate constraint, and it pays off twice.

The first payoff is size. A training framework brings gigabytes of code for building and optimising models, none of which a serving process ever executes. Leaving it out keeps the deployable image small enough to move around easily.

The second is licensing, and it matters more. Ultralytics, the library most commonly used to train YOLO models, is licensed under AGPL-3.0. That licence extends to software that merely serves over a network, which is exactly what this is. Here it is imported only by an optional script that downloads a starter model, so it never reaches anything you deploy.

The cost of that constraint is that the work the training library would normally do has to be written by hand. That code lives in `app/postprocess.py` and is the most substantial part of the repository.

---

## What a detector actually returns

A detector does not return a tidy list of objects. It divides the image into a grid of candidate positions, called anchors, and reports a box and a confidence score for every single one of them. A typical model produces several thousand.

Most of those scores are near zero and are discarded by a threshold. The problem is the ones that are not. Every anchor overlapping a real object fires, so a single car produces a cluster of a dozen nearly identical boxes stacked on top of each other.

Reducing that cluster to one box is called **non-maximum suppression**. It keeps the most confident box, discards every other box that overlaps it heavily, and repeats until nothing is left to compare.

### Suppression has to run per class

Overlap alone is not enough reason to delete a box, and this is the detail that is easy to get wrong.

Run suppression across all boxes at once and a car parked inside a bus gets deleted, because its box overlaps the bus heavily and scores lower. Two real objects, one thrown away as a duplicate. Running suppression separately within each class avoids that: a car can only suppress another car.

---

## Two export layouts, identified at load time

Depending on how a model was exported, it arrives in one of two shapes, and the service works out which at startup.

| Layout | Output shape | What it means |
|---|---|---|
| **End-to-end** | `(1, N, 6)` | Suppression already ran inside the model. Each row is a finished detection |
| **Classic** | `(1, 4+classes, anchors)` | Raw anchors with per-class scores, no suppression |

The classic path is where the postprocessing above is needed. The end-to-end path skips it, at the cost of a fixed detection limit baked into the model, which is covered under limits below.

---

## Letterboxing, and the bug it invites

Detectors expect a fixed square input. Photographs are rarely square. Stretching one to fit distorts every object in it, which the model was not trained to handle.

The standard answer is **letterboxing**: scale the image by a single factor so it fits inside the square, then pad the leftover area with a neutral colour. Aspect ratio is preserved and nothing is distorted.

Reversing that transform is where implementations go wrong. The model returns boxes in the coordinates of the padded square, and getting back to the original image means subtracting the padding first and then dividing by the scale factor. Doing it in the other order shifts every box slightly.

The reason this bug survives is that the output looks almost right. Boxes land near their objects, close enough to pass a glance, and wrong enough to matter. `tests/test_letterbox.py` covers the correct order explicitly, including a test that fails if a later reader removes the padding step as redundant.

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

To serve a different detector, put any ONNX export in `models/` and point `MODEL_PATH` at it. Class names are read from metadata stored inside the model file, so nothing else needs changing.

---

## API

| Method | Path | Returns |
|---|---|---|
| `GET` | `/` | Drag-and-drop page |
| `POST` | `/api/detect` | JSON: detections, per-class counts, timings |
| `POST` | `/api/detect/image` | The annotated image as JPEG |
| `GET` | `/api/model` | Input size, output layout, class list, execution providers |
| `GET` | `/api/health` | Reports `degraded` rather than crashing when no model is loaded |

Both detection endpoints accept `?confidence=` and `?iou=`, which control how sure the model must be before reporting something and how much overlap counts as a duplicate.

```bash
curl -X POST "localhost:8000/api/detect?confidence=0.4" \
     -F "file=@samples/aerial.jpg" | jq '.count, .counts_by_class'
```

---

## Tests

```bash
pytest -q
```

Thirty-four tests, aimed at failure modes rather than accessors.

**Letterbox.** Boxes map back onto the original frame correctly. Omitting the padding step is caught explicitly. Detections that fall past the image edge are clipped rather than returned as negative coordinates.

**Suppression.** A cluster of overlapping anchors collapses to a single box. Two genuinely separate objects both survive. Suppression runs per class, so an object inside another object is preserved. A zero-area box does not cause a division by zero.

**Decoding.** Boxes given as centre plus width and height convert to corner coordinates correctly. Nothing below the confidence threshold survives.

**API.** A file that is not an image is rejected before it reaches the decoder rather than crashing it. Raising the confidence threshold can never add detections, only remove them. The annotated image comes back at the same dimensions as the input.

The API tests skip themselves when no model file is present, so a fresh clone reports the true reason instead of a confusing failure about a missing file.

---

## Known limits

**Detection count is capped by the model, not by this service.** An end-to-end export carries a maximum-detections value inside it, set to 300 for the demo model. On a crowded scene at a low threshold the output saturates at that number and the true object count is higher than what comes back. Raising the ceiling requires re-exporting the model.

**Timing is measured one request at a time on a CPU,** with no batching and without amortising the first-call warm-up. It describes a single-image workflow and should not be read as a throughput figure.

**No authentication and no rate limiting.** Anything exposed publicly needs both, along with an upload size limit tighter than the 12 MB default.

---

Built by [Muqsit Muhammad Hanif](https://github.com/muqsithanif) · muqsithanif29@gmail.com
