import numpy as np
import pytest

from app.letterbox import letterbox, scale_boxes, to_input_tensor


def image(w, h):
    return np.full((h, w, 3), 200, dtype=np.uint8)


def test_output_is_square_at_requested_size():
    canvas, _ = letterbox(image(1920, 1080), 640)
    assert canvas.shape[:2] == (640, 640)


def test_aspect_ratio_is_preserved():
    canvas, info = letterbox(image(1920, 1080), 640)
    # 1920x1080 scaled by 640/1920 gives 640x360, padded 140 top and bottom.
    assert info.scale == pytest.approx(640 / 1920)
    assert info.pad_x == pytest.approx(0.0)
    assert info.pad_y == pytest.approx(140.0)


def test_portrait_pads_on_the_sides_instead():
    _, info = letterbox(image(1080, 1920), 640)
    assert info.pad_y == pytest.approx(0.0)
    assert info.pad_x == pytest.approx(140.0)


def test_square_input_needs_no_padding():
    _, info = letterbox(image(800, 800), 640)
    assert (info.pad_x, info.pad_y) == (0.0, 0.0)


def test_tensor_layout_and_range():
    canvas, _ = letterbox(image(640, 480), 640)
    tensor = to_input_tensor(canvas)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert 0.0 <= tensor.min() and tensor.max() <= 1.0


def test_boxes_map_back_onto_the_original_frame():
    # This is the bug that makes every box look almost right: dividing by the
    # scale without first removing the padding.
    _, info = letterbox(image(1920, 1080), 640)

    # A box hugging the letterboxed content area must map to the full image.
    boxes = np.array([[0.0, 140.0, 640.0, 500.0]])
    scaled = scale_boxes(boxes, info)

    assert scaled[0][0] == pytest.approx(0.0, abs=1.0)
    assert scaled[0][1] == pytest.approx(0.0, abs=1.0)
    assert scaled[0][2] == pytest.approx(1920.0, abs=1.0)
    assert scaled[0][3] == pytest.approx(1080.0, abs=1.0)


def test_ignoring_padding_would_give_the_wrong_answer():
    # Guards the intent, not just the arithmetic: if someone "simplifies"
    # scale_boxes by dropping the padding step, this fails loudly.
    _, info = letterbox(image(1920, 1080), 640)
    boxes = np.array([[0.0, 140.0, 640.0, 500.0]])

    correct = scale_boxes(boxes, info)[0][1]
    naive = 140.0 / info.scale          # what you get without removing padding
    assert abs(correct - naive) > 100


def test_boxes_are_clipped_to_the_image():
    _, info = letterbox(image(800, 600), 640)
    boxes = np.array([[-50.0, -50.0, 5000.0, 5000.0]])
    x1, y1, x2, y2 = scale_boxes(boxes, info)[0]
    assert (x1, y1) == (0.0, 0.0)
    assert (x2, y2) == (800.0, 600.0)


def test_empty_boxes_pass_through():
    _, info = letterbox(image(640, 480), 640)
    assert scale_boxes(np.zeros((0, 4)), info).size == 0
