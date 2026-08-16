import numpy as np
import pytest

from app.postprocess import decode_classic, decode_end2end, iou_against, is_end2end, nms


def test_identical_boxes_have_iou_one():
    box = np.array([0.0, 0.0, 10.0, 10.0])
    assert iou_against(box, np.array([[0.0, 0.0, 10.0, 10.0]]))[0] == pytest.approx(1.0)


def test_disjoint_boxes_have_iou_zero():
    box = np.array([0.0, 0.0, 10.0, 10.0])
    assert iou_against(box, np.array([[50.0, 50.0, 60.0, 60.0]]))[0] == 0.0


def test_half_overlap():
    box = np.array([0.0, 0.0, 10.0, 10.0])
    other = np.array([[5.0, 0.0, 15.0, 10.0]])   # 50 overlap, 150 union
    assert iou_against(box, other)[0] == pytest.approx(50 / 150)


def test_zero_area_box_does_not_divide_by_zero():
    box = np.array([5.0, 5.0, 5.0, 5.0])
    assert iou_against(box, np.array([[0.0, 0.0, 10.0, 10.0]]))[0] == 0.0


def test_nms_collapses_a_cluster_to_one():
    # A single object fires several overlapping anchors; only the best survives.
    boxes = np.array([
        [10.0, 10.0, 50.0, 50.0],
        [11.0, 11.0, 51.0, 51.0],
        [12.0, 9.0, 49.0, 52.0],
    ])
    scores = np.array([0.90, 0.85, 0.80])
    assert nms(boxes, scores, 0.45) == [0]


def test_nms_keeps_genuinely_separate_objects():
    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [100.0, 100.0, 110.0, 110.0]])
    assert sorted(nms(boxes, np.array([0.9, 0.8]), 0.45)) == [0, 1]


def test_nms_returns_highest_confidence_first():
    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [100.0, 100.0, 110.0, 110.0]])
    assert nms(boxes, np.array([0.3, 0.95]), 0.45)[0] == 1


def test_nms_on_empty_input():
    assert nms(np.zeros((0, 4)), np.zeros(0), 0.45) == []


def test_end2end_only_filters_by_confidence():
    output = np.array([[
        [10, 10, 50, 50, 0.90, 1],
        [60, 60, 90, 90, 0.10, 2],
    ]], dtype=np.float32)
    rows = decode_end2end(output, 0.25)
    assert len(rows) == 1
    assert rows[0][5] == 1


def test_classic_decodes_centre_form_to_corners():
    # One anchor, class 1, centred at (50,50) sized 20x20 -> 40,40..60,60
    output = np.zeros((1, 4 + 3, 1), dtype=np.float32)
    output[0, :4, 0] = [50, 50, 20, 20]
    output[0, 4 + 1, 0] = 0.9
    rows = decode_classic(output, 0.25, 0.45)

    assert len(rows) == 1
    assert rows[0][:4] == pytest.approx([40, 40, 60, 60])
    assert rows[0][5] == 1


def test_classic_suppresses_duplicates_of_one_object():
    output = np.zeros((1, 4 + 2, 3), dtype=np.float32)
    for i, (cx, score) in enumerate([(50, 0.9), (51, 0.85), (49, 0.8)]):
        output[0, :4, i] = [cx, 50, 20, 20]
        output[0, 4, i] = score
    assert len(decode_classic(output, 0.25, 0.45)) == 1


def test_classic_suppresses_per_class_not_across_classes():
    # A car sitting inside a bus must not delete the bus. Run NMS jointly and
    # the smaller, more confident box would remove a real object.
    output = np.zeros((1, 4 + 2, 2), dtype=np.float32)
    output[0, :4, 0] = [50, 50, 20, 20]
    output[0, 4, 0] = 0.95                      # class 0
    output[0, :4, 1] = [50, 50, 22, 22]
    output[0, 5, 1] = 0.90                      # class 1, heavily overlapping
    assert len(decode_classic(output, 0.25, 0.45)) == 2


def test_classic_returns_nothing_below_threshold():
    output = np.zeros((1, 4 + 2, 1), dtype=np.float32)
    output[0, :4, 0] = [50, 50, 20, 20]
    output[0, 4, 0] = 0.05
    assert decode_classic(output, 0.25, 0.45).shape == (0, 6)


def test_layout_detection():
    assert is_end2end((1, 300, 6)) is True
    assert is_end2end((1, 9, 8400)) is False
